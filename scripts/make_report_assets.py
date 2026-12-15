"""Generate every result table and figure of the report from stored artifacts (CLAUDE.md Rule 4).

Reads only files under results/ (no simulation, no environment run, no LLM call) and writes into --out:
tables/<id>.csv|.md|.tex (T1a to T7b), figures/<id>.pdf|.png (F1 to F5), captions.md and manifest.json
(UTC timestamp, git commit, dirty flag, sha256 of every source and every output file).
Nothing is typed by hand: to change a number, change the artifact. Checks run before anything is written and
raise ReportError on failure; the output directory is built in a temporary sibling and renamed at the end, so a
failure leaves no partial output. The expected values of findings F-31 to F-36 are cross-checked in
tests/test_make_report_assets.py, not here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TEST_RANGE = (9000, 9099)
VAL_RANGE = (2000, 2099)
TEST_LABEL = "test seeds 9000-9099"
VAL_LABEL = "validation seeds 2000-2099"
# Slide target for trigger precision on real OOD phases (slide/research.pdf, last pages); caption text only.
SLIDE_TARGET_PRECISION = 0.85
SLIDE_TARGET_FAST_LOOP_MS = 5  # same source; caption text only

# Relative to the results directory.
SRC = {
    "p1": "r1_test_phase1_2026-12-14/per_episode.csv",
    "p1_manifest": "r1_test_phase1_2026-12-14/manifest.json",
    "analysis": "r1_analysis_2026-12-14/report.json",
    "x2_report": "r1_x2_analysis_2026-12-15/report.json",
    "x2": "x2_phase2_2026-12-15/per_episode.csv",
    "x2_manifest": "x2_phase2_2026-12-15/manifest.json",
    "x2_calls": "x2_phase2_2026-12-15/calls.jsonl",
    "x2_summary": "x2_phase2_2026-12-15/calls_summary.json",
    "cmp_report": "r1_supp_compare_2026-12-15/report.json",
    "cmp": "r1_supp_compare_2026-12-15/per_episode.csv",
    "cmp_manifest": "r1_supp_compare_2026-12-15/manifest.json",
    "trg_report": "r1_supp_trigger_2026-12-15/report.json",
    "trg_slots": "r1_supp_trigger_2026-12-15/slots.csv",
    "trg_manifest": "r1_supp_trigger_2026-12-15/manifest.json",
    "lat_report": "r1_supp_latency_2026-12-15/report.json",
    "lat": "r1_supp_latency_2026-12-15/samples.csv",
    "lat_manifest": "r1_supp_latency_2026-12-15/manifest.json",
}

ARMS = ["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1", "X2"]  # fixed ladder order
MODES = ["nominal", "O1", "O2", "O3"]
MODE_NAMES = ["nominal", "O1 surge", "O2 CPU drop", "O3 load conc."]
MEAN_TOL = 1e-12
LAT_TOL_MS = 1e-6

C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [C_BLUE, C_ORANGE, C_AQUA]
C_TEXT, C_TEXT2, C_GRID, C_AXIS, C_NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c2c2c2"
C_MUTED = "#a9c8ee"  # tint of the first series colour, used for the non-highlighted arms in F2


class ReportError(Exception):
    """An input check failed or the output directory is unusable; nothing has been written."""


# ---------------------------------------------------------------- formatting
def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt_pp(x) -> str:
    """Fraction -> percentage points, two decimals, explicit sign."""
    return "n/a" if _missing(x) else f"{100 * x:+.2f}"


def fmt_ws(x) -> str:
    return "n/a" if _missing(x) else f"{x:.3f}"


def fmt_pct(x) -> str:
    return "n/a" if _missing(x) else f"{100 * x:.1f}"


def fmt_ms(x) -> str:
    return "n/a" if _missing(x) else f"{x:.2f}"


def fmt_val(x) -> str:
    return "n/a" if _missing(x) else str(x)


def fmt_ci(d: dict) -> str:
    return f"{fmt_pp(d['mean'])} [{fmt_pp(d['ci_lo'])}, {fmt_pp(d['ci_hi'])}]"


def fmt_pct_ci(est, ci) -> str:
    return f"{fmt_pct(est)} [{fmt_pct(ci[0])}, {fmt_pct(ci[1])}]"


def met(flag: bool) -> str:
    return "met" if flag else "not met"


def tex_escape(s: str) -> str:
    out = []
    for ch in str(s):
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


# ---------------------------------------------------------------- inputs and checks
@dataclass
class Inputs:
    paths: dict
    p1: pd.DataFrame
    x2: pd.DataFrame
    cmp: pd.DataFrame
    lat: pd.DataFrame
    slots: pd.DataFrame
    A: dict
    X: dict
    C: dict
    T: dict
    L: dict
    manifests: dict
    calls: list
    calls_summary: dict
    extra: dict = field(default_factory=dict)


def _read(path: Path, kind: str):
    if not path.is_file():
        raise ReportError(f"missing artifact: {path}")
    if kind == "csv":
        return pd.read_csv(path)
    if kind == "jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def load_inputs(results: Path) -> Inputs:
    paths = {k: results / v for k, v in SRC.items()}
    kind = lambda p: "csv" if p.suffix == ".csv" else ("jsonl" if p.suffix == ".jsonl" else "json")
    d = {k: _read(p, kind(p)) for k, p in paths.items()}
    return Inputs(
        paths=paths, p1=d["p1"], x2=d["x2"], cmp=d["cmp"], lat=d["lat"], slots=d["trg_slots"],
        A=d["analysis"], X=d["x2_report"], C=d["cmp_report"], T=d["trg_report"], L=d["lat_report"],
        manifests={k: d[k] for k in ("p1_manifest", "x2_manifest", "cmp_manifest", "trg_manifest", "lat_manifest")},
        calls=d["x2_calls"], calls_summary=d["x2_summary"],
    )


def _check_seed_values(seeds, rng, what: str) -> None:
    s = pd.Series(list(seeds))
    if s.empty or not s.between(*rng).all():
        raise ReportError(f"seed guard: {what} has seeds outside {rng[0]}-{rng[1]}")


def check_means(df: pd.DataFrame, ref: dict, what: str) -> None:
    """Arm means recomputed from per-episode rows must equal the report (NaN rows skipped, empty -> null)."""
    for arm, by_mode in ref.items():
        for mode, rep in by_mode.items():
            sub = df[(df.arm == arm) & (df["mode"] == mode)]
            if sub.empty:
                raise ReportError(f"mean check: {what} has no rows for {arm}/{mode}")
            for key in ("ws", "success_E", "window_success_E"):
                if key not in rep:
                    continue
                m = float(sub[key].mean()) if key in sub else float("nan")
                if _missing(rep[key]):
                    if not math.isnan(m):
                        raise ReportError(f"mean check: {what} {arm}/{mode}/{key}: report null, rows give {m}")
                elif math.isnan(m) or abs(m - rep[key]) > MEAN_TOL:
                    raise ReportError(f"mean check: {what} {arm}/{mode}/{key}: rows {m!r} vs report {rep[key]!r}")


def check_inputs(inp: Inputs) -> None:
    for name, df in (("r1 test per_episode.csv", inp.p1), ("x2 per_episode.csv", inp.x2)):
        _check_seed_values(df.seed, TEST_RANGE, name)
    for name in ("p1_manifest", "x2_manifest"):
        _check_seed_values(inp.manifests[name]["seeds"], TEST_RANGE, name)
    for name, df in (("compare per_episode.csv", inp.cmp), ("trigger slots.csv", inp.slots),
                     ("latency samples.csv", inp.lat)):
        _check_seed_values(df.seed, VAL_RANGE, name)
    for name in ("cmp_manifest", "trg_manifest", "lat_manifest"):
        _check_seed_values(inp.manifests[name]["seeds"], VAL_RANGE, name)
    if not inp.A.get("seed_check", {}).get("ok", False):
        raise ReportError("seed_check in the analysis report is not ok")
    if missing := [a for a in ARMS if a not in set(inp.p1.arm) | set(inp.x2.arm)]:
        raise ReportError(f"arms missing from per-episode files: {missing}")
    check_means(inp.p1, inp.A["reference"], "analysis report")
    check_means(inp.x2, {"X2": inp.X["means_x2"]}, "x2 report")
    check_means(inp.cmp, inp.C["means"], "compare report")
    n = len(inp.calls)
    reported = {"x2 analysis report": inp.X["calls"]["n_calls"], "calls_summary.json": inp.calls_summary["n_calls"]}
    if "n_calls" in inp.manifests["x2_manifest"]:
        reported["x2 manifest"] = inp.manifests["x2_manifest"]["n_calls"]
    for name, v in reported.items():
        if v != n:
            raise ReportError(f"calls check: calls.jsonl has {n} calls, {name} says {v}")
    samples = {"act": inp.lat.act_ns / 1e6, "act_plus_u": (inp.lat.act_ns + inp.lat.u_ns) / 1e6,
               "uncertainty": inp.lat.u_ns / 1e6}
    for key, x in samples.items():
        rep = inp.L["pooled"][key]
        for stat, val in (("median_ms", np.median(x)), ("p99_ms", np.percentile(x, 99))):
            if abs(val - rep[stat]) > LAT_TOL_MS:
                raise ReportError(f"latency check: samples.csv {key} {stat} {val:.6f} vs report {rep[stat]:.6f}")


# ---------------------------------------------------------------- tables
@dataclass
class Table:
    id: str
    caption: str
    header: list
    rows: list

    def csv(self) -> str:
        import io
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.header)
        w.writerows(self.rows)
        return buf.getvalue()

    def md(self) -> str:
        cell = lambda c: str(c).replace("|", "\\|")
        lines = [f"**Table {self.id}.** {self.caption}", "",
                 "| " + " | ".join(cell(h) for h in self.header) + " |",
                 "|" + "|".join(["---"] * len(self.header)) + "|"]
        lines += ["| " + " | ".join(cell(c) for c in r) + " |" for r in self.rows]
        return "\n".join(lines) + "\n"

    def tex(self) -> str:
        one = " ".join(self.caption.split())
        lines = [f"% {self.id}: {one}"]
        lines.append(" & ".join(tex_escape(h) for h in self.header) + r" \\ \hline")
        lines += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in self.rows]
        return "\n".join(lines) + "\n"


# what it shows, seed set, what it does not show
TABLE_META = {
    "T1a": ("Weighted success (WS) per arm and mode, mean over episodes (and checkpoints for learned arms).", TEST_LABEL,
            "It does not give uncertainty, and it does not show that the arm with the highest WS is the best for Emergency traffic."),
    "T1b": ("Emergency-class success rate (%) per arm and mode.", TEST_LABEL,
            "It does not show which arm is best overall; UB-H-prio has no Emergency success value (n/a)."),
    "T1c": ("Emergency success (%) inside the OOD window, mean of per-episode values; episodes with no Emergency task in the window are dropped.", TEST_LABEL,
            "It does not give uncertainty and does not cover time outside the windows."),
    "T2": ("H-R1 paired differences, M2+M3' against M2, nominal mode, with the registered thresholds.", TEST_LABEL,
           "It does not show an effect under disturbances or an effect of the learned part alone beyond the stated comparison."),
    "T2b": ("Descriptive paired differences of M2+M3' against the learned reference arms PD-ES-MAPPO and MAPPO (no threshold).", TEST_LABEL,
            "It does not test a registered hypothesis and does not rank the methods in general."),
    "T3": ("Paired differences, M2+M3' against DecOppPaced and against M2 (descriptive).", VAL_LABEL,
           "It is not a test result and does not show that M2+M3' wins on WS."),
    "T3b": ("Nominal WS and Emergency success of DecOppPaced, M2 and M2+M3'.", VAL_LABEL,
            "It is not a test result and shows no uncertainty."),
    "T4": ("H-R2 test and decomposition of the pooled OOD-window Emergency difference, with the WS guardrail.", TEST_LABEL,
           "It does not show where the difference between the parts comes from, and the registered H-R2 threshold is judged only on the first row."),
    "T4g": ("Safety-check counters (G-E4) per arm, as counted by the analysis reports.", TEST_LABEL,
            "Zero counters show no violation of the redefined constraints in these runs; they are not a proof of safety."),
    "T5": ("Paired differences of the local-LLM arm X2 against the rule arm and against M2+M3' (descriptive).", TEST_LABEL,
           "It does not show that an LLM helps; one model, one prompt, one run."),
    "T5b": ("What the local LLM chose in its calls, with call validity, latency and safety counters.", TEST_LABEL,
            "It does not show the quality of the choices and is not hardware latency on UAVs."),
    "T6": ("Trigger call precision and window recall per OOD group, with the chance level (prevalence).", VAL_LABEL,
           "It does not show that the trigger detects OOD, because precision stays close to chance."),
    "T6b": ("Trigger components u, v, k and their union at slot level, OOD slots, without cool-down.", VAL_LABEL,
            "It does not show which component is responsible for the trigger decisions in the full arm."),
    "T7": ("Per-slot compute time of the fast loop and of the uncertainty estimate on one laptop CPU.", VAL_LABEL,
           "It is not hardware latency on UAVs."),
    "T7b": ("Fast-loop time by mode.", VAL_LABEL, "It is not hardware latency on UAVs."),
}


def _caption(tid: str, extra: str = "") -> str:
    what, seeds, _ = TABLE_META[tid]
    return f"{what} ({seeds}.){(' ' + extra) if extra else ''}"


def _mode_means(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(["arm", "mode"])[col].mean()


def table_t1(inp: Inputs) -> list:
    df = pd.concat([inp.p1, inp.x2])
    ws, se, wn = _mode_means(df, "ws"), _mode_means(df, "success_E"), _mode_means(df, "window_success_E")
    get = lambda s, a, m: s.get((a, m), float("nan"))
    head = ["Arm"] + MODE_NAMES
    return [
        Table("T1a", _caption("T1a"), head, [[a] + [fmt_ws(get(ws, a, m)) for m in MODES] for a in ARMS]),
        Table("T1b", _caption("T1b"), head, [[a] + [fmt_pct(get(se, a, m)) for m in MODES] for a in ARMS]),
        Table("T1c", _caption("T1c"), ["Arm"] + MODE_NAMES[1:],
              [[a] + [fmt_pct(get(wn, a, m)) for m in MODES[1:]] for a in ARMS]),
    ]


def table_t2(inp: Inputs) -> list:
    h1 = inp.A["h_r1"]
    w, e = h1["ws_nominal"], h1["success_E_nominal"]
    t2 = Table("T2", _caption("T2"), ["Condition (nominal)", "Paired difference, pp [95% CI]", "Threshold", "Result"], [
        ["WS(M2+M3') - WS(M2)", fmt_ci(w), f"mean >= {fmt_pp(w['threshold'])} pp and CI low > 0", met(w["passes"])],
        ["Emergency success(M2+M3') - Emergency success(M2)", fmt_ci(e),
         f"mean >= {fmt_pp(e['floor'])} pp (CI only reported)", met(e["passes"])],
        ["H-R1 overall", "", "all conditions", str(h1["status"])],
    ])
    rows = []
    for ref in ("PD-ES-MAPPO", "MAPPO"):
        d = inp.A["h_r3"][ref]
        rows.append([f"M2+M3' - {ref}", fmt_ci(d["nominal"]["ws"]), fmt_ci(d["nominal"]["success_E"]),
                     fmt_ci(d["ood"]["ws"]), fmt_ci(d["ood"]["window_success_E"])])
    t2b = Table("T2b", _caption("T2b"), ["Difference, pp [95% CI]", "WS nominal", "Emergency success nominal",
                                        "WS OOD (O1-O3)", "Emergency in OOD window"], rows)
    return [t2, t2b]


def table_t3(inp: Inputs) -> list:
    d, mm = inp.C["differences"], inp.C["means"]
    keys = [("ws_nominal", "WS nominal"), ("ws_ood", "WS OOD (O1-O3)"), ("success_E_nominal", "Emergency success nominal"),
            ("success_E_ood", "Emergency success OOD"), ("window_success_E_ood", "Emergency in OOD window")]
    rows = [["M2+M3' - DecOppPaced"] + [fmt_ci(d["M2M3_minus_DecOppPaced"][k]) for k, _ in keys],
            ["M2+M3' - M2"] + [fmt_ci(d["M2M3_minus_M2"][k]) for k, _ in keys]]
    t3 = Table("T3", _caption("T3"), ["Paired difference, pp [95% CI]"] + [n for _, n in keys], rows)
    rows = [[a, fmt_ws(mm[a]["nominal"]["ws"]), fmt_pct(mm[a]["nominal"]["success_E"])]
            for a in ("DecOppPaced", "M2", "M2+M3'")]
    t3b = Table("T3b", _caption("T3b"), ["Arm (nominal)", "WS", "Emergency success, %"], rows)
    return [t3, t3b]


def table_t4(inp: Inputs) -> list:
    A = inp.A
    h2, dc, ge = A["h_r2"], A["decomposition"], A["g_e4"]
    gr = h2["guardrail"]
    floor = gr["floor"]
    rows = [
        ["Full arm - M2 (H-R2 primary)", fmt_ci(h2["primary"]),
         f"mean >= {fmt_pp(h2['primary']['threshold'])} pp and CI low > 0", met(h2["primary"]["passes"])],
        ["M3' part: M2+M3' - M2", fmt_ci(dc["M2M3_minus_M2"]), "descriptive", "-"],
        ["M4' part: full arm - M2+M3'", fmt_ci(dc["full_minus_M2M3"]), "descriptive", "-"],
        ["X1 - M2 (M4'-Rule without M3')", fmt_ci(dc["X1_minus_M2"]), "descriptive", "-"],
        ["Guardrail: WS(full) - WS(M2+M3'), nominal", fmt_ci(gr["nominal"]), f"mean >= {fmt_pp(floor)} pp",
         met(gr["nominal"]["mean"] >= floor)],
        ["Guardrail: WS(full) - WS(M2+M3'), OOD", fmt_ci(gr["ood"]), f"mean >= {fmt_pp(floor)} pp",
         met(gr["ood"]["mean"] >= floor)],
    ]
    t4 = Table("T4", _caption("T4", f"Pooled OOD-window Emergency success over O1-O3; analysis status {h2['status']}; "
                                     f"G-E4 safe: {'yes' if h2['g_e4_safe'] else 'no'}."),
               ["Pooled OOD-window Emergency success, pp [95% CI]", "Value", "Threshold", "Result"], rows)
    arms_g = ["M2", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]
    rows = [[a, fmt_val(ge[a]["cap_violations"]), fmt_val(ge[a]["reserved_violations"]),
             fmt_val(ge[a]["gamma_violations"]), fmt_val(ge[a]["violations"]), ge[a]["rows"]] for a in arms_g]
    gx = inp.X["g_e4"]
    rows.append(["X2", fmt_val(gx["cap_violations"]), fmt_val(gx["reserved_violations"]), fmt_val(gx["gamma_violations"]),
                 fmt_val(gx["violations"]), int((inp.x2.arm == "X2").sum())])
    t4g = Table("T4g", _caption("T4g"), ["Arm", "Energy-cap", "Reserved-subcarrier", "Gamma range", "Total", "Runs"], rows)
    return [t4, t4g]


def _count_rows(label: str, values: list, fmt) -> list:
    n = len(values)
    return [[f"{label} {fmt(v)}", f"{values.count(v)} ({100 * values.count(v) / n:.1f}%)"] for v in sorted(set(values))]


def table_t5(inp: Inputs) -> list:
    dx, X = inp.X["differences"], inp.X
    metrics = [("window_success_E_ood", "Emergency in OOD window (H-R4 metric)"), ("ws_nominal", "WS nominal"),
               ("ws_ood", "WS OOD"), ("success_E_nominal", "Emergency success nominal"),
               ("success_E_ood", "Emergency success OOD")]
    rows = [[n, fmt_ci(dx["X2_minus_rule"][k]), fmt_ci(dx["X2_minus_M2M3"][k])] for k, n in metrics]
    t5 = Table("T5", _caption("T5"), ["Paired difference, pp [95% CI]", "X2 - M2+M3'+M4'-Rule", "X2 - M2+M3' (no slow loop)"], rows)
    dirs = [c["directive"] for c in inp.calls]
    cs = X["calls"]
    lat = cs["latency_ms"]
    rows = _count_rows("gamma_emg =", [d["gamma_emg"] for d in dirs], lambda v: f"{v:.1f}")
    rows += _count_rows("reserved subcarriers: count =", [len(d["reserved_subcarriers"]) for d in dirs], str)
    rows += _count_rows("ttl_slots =", [d["ttl_slots"] for d in dirs], str)
    rows += [
        ["valid JSON, schema-valid, on time (share of calls)", fmt_pct(cs["ok_fraction"]) + "%"],
        ["infrastructure fraction (limit)", f"{fmt_pct(X['infra_fraction'])}% ({fmt_pct(X['infra_max'])}%)"],
        ["latency ms: median / p90 / max", f"{fmt_ms(lat['median'])} / {fmt_ms(lat['p90'])} / {fmt_ms(lat['max'])}"],
        ["G-E4 counters: cap / reserved / gamma / total",
         " / ".join(str(X["g_e4"][k]) for k in ("cap_violations", "reserved_violations", "gamma_violations", "violations"))],
    ]
    t5b = Table("T5b", _caption("T5b", f"{len(dirs)} calls."), ["What the local LLM chose (X2)", "Count (share)"], rows)
    return [t5, t5b]


def table_t6(inp: Inputs) -> list:
    G = inp.T["groups"]
    names = [("O1", "O1 surge"), ("O2", "O2 CPU drop"), ("O3", "O3 load concentration"), ("OOD", "O1-O3 pooled"),
             ("all", "All modes incl. nominal")]
    rows = []
    for k, nm in names:
        e = G[k]
        c = e["ci95"]
        rows.append([nm, e["n_calls"], fmt_pct_ci(e["call_precision"], c["call_precision"]), fmt_pct(e["prevalence"]),
                     fmt_pct_ci(e["window_recall"], c["window_recall"]), fmt_pct(e["covered_recall"]),
                     fmt_pct(e["call_rate"])])
    o, nom = G["OOD"], G["nominal"]
    note = (f"Nominal slots: the trigger fires in {fmt_pct(nom['call_rate'])}% of slots ({nom['n_calls']} calls in "
            f"{nom['n_slots']} slots). Precision with one slot of delay, O1-O3 pooled: "
            f"{fmt_pct_ci(o['call_precision_one_slot_delay'], o['ci95']['call_precision_one_slot_delay'])}%.")
    t6 = Table("T6", _caption("T6", note),
               ["Group", "Calls", "Call precision, % [95% CI]", "Chance (prevalence), %", "Window recall, % [95% CI]",
                "Covered recall, %", "Calls per slot, %"], rows)
    rows = []
    for c in ("u", "v", "k", "union"):
        e = o["components"][c]
        rows.append([c, fmt_pct(e["slot_precision"]), fmt_pct(e["slot_recall"]),
                     fmt_ws(e["auroc"]) if "auroc" in e else "n/a", fmt_pct(e["fire_rate"])])
    t6b = Table("T6b", _caption("T6b"), ["Component", "Slot precision, %", "Slot recall, %", "AUROC", "Fire rate, %"], rows)
    return [t6, t6b]


def table_t7(inp: Inputs) -> list:
    L = inp.L
    cpu = L["cpu"]
    rows = []
    for key, nm in (("act", "Fast loop: M2 + M3' + hard shield"), ("uncertainty", "Ensemble uncertainty u_t"),
                    ("act_plus_u", "Fast loop + u_t")):
        e = L["pooled"][key]
        rows.append([nm, e["n"], fmt_ms(e["median_ms"]), fmt_ms(e["p90_ms"]), fmt_ms(e["p99_ms"]), fmt_ms(e["max_ms"])])
    note = (f"All 8 sensors in sequence per slot. CPU: {cpu['cpu_model']}, {cpu['logical_cpus']} logical CPUs, pinned to "
            f"logical CPU {cpu['pinned_cpu']}, governor {cpu['governor']}, {cpu['torch_threads']} torch thread(s), "
            f"niceness {cpu['niceness']}, load average {cpu['load_average'][0]:.1f} at start, {cpu['platform']}; "
            f"{L['warmup_episodes']} untimed warm-up episodes.")
    t7 = Table("T7", _caption("T7", note), ["Quantity, ms per slot", "n", "median", "p90", "p99", "max"], rows)
    rows = []
    for m in MODES:
        e = L["by_mode"][m]["act"]
        rows.append([m, fmt_ms(e["median_ms"]), fmt_ms(e["p99_ms"]), fmt_ms(e["max_ms"])])
    t7b = Table("T7b", _caption("T7b"), ["Mode (fast loop)", "median", "p99", "max"], rows)
    return [t7, t7b]


def build_tables(inp: Inputs) -> list:
    out = []
    for fn in (table_t1, table_t2, table_t3, table_t4, table_t5, table_t6, table_t7):
        out += fn(inp)
    return out


# ---------------------------------------------------------------- figures
FIG_META = {
    "F1": ("Trade-off between nominal WS and nominal Emergency success for DecOppPaced, M2 and M2+M3'.", VAL_LABEL,
           "It is not a test result and does not show that M2+M3' has the highest WS."),
    "F2": (("Nominal WS and nominal Emergency success per arm in the fixed ladder order; UB-H-prio is an upper bound "
            "with no Emergency success value."), TEST_LABEL,
           "It does not show uncertainty and does not show which arm is best on both panels."),
    "F3": (("Paired differences in pooled OOD-window Emergency success (percentage points, point and 95% CI); the "
            "registered H-R2 threshold is drawn on the full - M2 row only."), TEST_LABEL,
           "It does not show that the LLM arbiter helps or that M4' reaches its registered target; the X2 row is descriptive."),
    "F4": ((f"Trigger call precision and window recall with 95% CI for O1, O2, O3 and pooled, with the chance level "
            f"(prevalence of positive slots). The slide target for precision is {100 * SLIDE_TARGET_PRECISION:.0f}% "
            f"and lies above the plotted range."), VAL_LABEL,
           "It does not show that the trigger detects OOD, because precision stays close to chance."),
    "F5": (("Empirical distribution of per-slot compute time for the fast loop and for the fast loop plus u_t, with median "
            f"and p99 marked; the {SLIDE_TARGET_FAST_LOOP_MS} ms slide target lies to the right of the plotted range."), VAL_LABEL,
           "It is not hardware latency on UAVs; it is one laptop CPU, one thread."),
}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT2, "ytick.color": C_TEXT2,
        "axes.edgecolor": C_AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "lines.solid_capstyle": "round",
    })
    return plt


def _clean_axis(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.6, linestyle="-")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, color=C_AXIS)


def _save(fig, figdir: Path, fid: str):
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{fid}.pdf", bbox_inches="tight")
    fig.savefig(figdir / f"{fid}.png", dpi=300, bbox_inches="tight")


def fig_tradeoff(inp: Inputs, figdir: Path):
    plt = _style()
    mm = inp.C["means"]
    arms = ["DecOppPaced", "M2", "M2+M3'"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    xs = [mm[a]["nominal"]["ws"] for a in arms]
    ys = [100 * mm[a]["nominal"]["success_E"] for a in arms]
    offs = {"DecOppPaced": (-8, 10, "right"), "M2": (8, -14, "left"), "M2+M3'": (8, 10, "left")}
    for a, x, y, c in zip(arms, xs, ys, (C_ORANGE, C_AQUA, C_BLUE)):  # M2+M3' is blue in every figure
        ax.plot([x], [y], "o", color=c, markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        dx, dy, ha = offs[a]
        ax.annotate(a, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=C_TEXT, fontsize=8)
    padx = max(0.02, 0.35 * (max(xs) - min(xs)))
    pady = max(3.0, 0.35 * (max(ys) - min(ys)))
    ax.set_xlim(min(xs) - padx, max(xs) + padx)
    ax.set_ylim(min(ys) - pady, max(ys) + pady)
    ax.set_xlabel("Weighted success (WS), nominal")
    ax.set_ylabel("Emergency success, nominal (%)")
    _clean_axis(ax)
    _save(fig, figdir, "F1")
    plt.close(fig)


def fig_arms(inp: Inputs, figdir: Path):
    plt = _style()
    from matplotlib.patches import Patch
    df = pd.concat([inp.p1, inp.x2])
    nom = df[df["mode"] == "nominal"].groupby("arm")[["ws", "success_E"]].mean()
    ub = "UB-H-prio"
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
    ypos = np.arange(len(ARMS))[::-1]
    panels = [("ws", "Weighted success (WS), nominal", 1.0, lambda v: fmt_ws(v)),
              ("success_E", "Emergency success, nominal (%)", 100.0, lambda v: fmt_pct(v / 100.0))]
    for ax, (col, label, scale, fmt) in zip(axes, panels):
        vals = [nom.loc[a, col] * scale for a in ARMS]
        top = max(v for v in vals if not _missing(v)) * 1.18
        for a, y, v in zip(ARMS, ypos, vals):
            if a == ub:
                if _missing(v):
                    ax.text(0.01 * top, y, "n/a", va="center", ha="left", color=C_TEXT2, fontsize=8)
                else:
                    ax.barh(y, v, height=0.5, color=C_NEUTRAL, hatch="////", edgecolor="#8f8f8f", linewidth=0)
                    ax.text(v + 0.012 * top, y, fmt(v), va="center", ha="left", color=C_TEXT, fontsize=8)
                continue
            ax.barh(y, v, height=0.5, color=C_BLUE if a == "M2+M3'" else C_MUTED, linewidth=0)
            ax.text(v + 0.012 * top, y, fmt(v), va="center", ha="left", color=C_TEXT, fontsize=8)
        ax.set_xlim(0, top)
        ax.set_xlabel(label)
        _clean_axis(ax, "x")
        ax.grid(False, axis="y")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([f"{a} (upper bound)" if a == ub else a for a in ARMS])
    handles = [Patch(facecolor=C_BLUE, label="M2+M3'"), Patch(facecolor=C_MUTED, label="other arms"),
               Patch(facecolor=C_NEUTRAL, hatch="////", edgecolor="#8f8f8f", label="upper bound (not a method)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, figdir, "F2")
    plt.close(fig)


def fig_effects(inp: Inputs, figdir: Path):
    plt = _style()
    A, X = inp.A, inp.X
    h2 = A["h_r2"]
    dc = A["decomposition"]
    rows = [("Full arm - M2", h2["primary"], 0), ("M2+M3' - M2", dc["M2M3_minus_M2"], 0),
            ("Full arm - M2+M3'", dc["full_minus_M2M3"], 0), ("X1 - M2", dc["X1_minus_M2"], 0),
            ("X2 - rule arm (full arm)", X["differences"]["X2_minus_rule"]["window_success_E_ood"], 1)]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ys = np.arange(len(rows))[::-1]
    for (lab, d, grp), y in zip(rows, ys):
        c = SERIES[grp]
        ax.plot([100 * d["ci_lo"], 100 * d["ci_hi"]], [y, y], "-", color=c, linewidth=1.5, solid_capstyle="round", zorder=3)
        ax.plot([100 * d["mean"]], [y], "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.annotate(fmt_pp(d["mean"]), (100 * d["mean"], y), xytext=(0, 9), textcoords="offset points", ha="center",
                    va="bottom", color=C_TEXT, fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    ax.axvline(0, color=C_TEXT2, linewidth=0.8, zorder=1)
    thr = h2["primary"]["threshold"]
    ax.plot([100 * thr], [ys[0]], marker="|", markersize=22, markeredgewidth=2.0, color=C_TEXT2, linestyle="", zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(min(-1.5, min(100 * r[1]["ci_lo"] for r in rows) - 0.5), max(100 * thr, max(100 * r[1]["ci_hi"] for r in rows)) + 0.8)
    ax.set_xlabel("Difference in pooled OOD-window Emergency success (percentage points)")
    _clean_axis(ax, "x")
    ax.grid(False, axis="y")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SERIES[0], marker="o", markersize=8, linewidth=1.5, label="Phase 1 arms (no LLM)"),
               Line2D([], [], color=SERIES[1], marker="o", markersize=8, linewidth=1.5, label="X2, local LLM (descriptive)"),
               Line2D([], [], color=C_TEXT2, marker="|", markersize=12, markeredgewidth=2.0, linestyle="",
                      label=f"H-R2 threshold ({fmt_pp(thr)} pp), full - M2 row only")]
    ax.legend(handles=handles, loc="lower right", handlelength=2.2)
    _save(fig, figdir, "F3")
    plt.close(fig)


def fig_trigger(inp: Inputs, figdir: Path):
    plt = _style()
    G = inp.T["groups"]
    groups = [("O1", "O1 surge"), ("O2", "O2 CPU drop"), ("O3", "O3 load conc."), ("OOD", "O1-O3 pooled")]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    x = np.arange(len(groups))
    off = 0.14
    for j, (key, name, marker) in enumerate([("call_precision", "Call precision", "o"), ("window_recall", "Window recall", "s")]):
        est = np.array([100 * G[g][key] for g, _ in groups])
        lo = np.array([100 * G[g]["ci95"][key][0] for g, _ in groups])
        hi = np.array([100 * G[g]["ci95"][key][1] for g, _ in groups])
        xx = x + (j - 0.5) * 2 * off
        ax.errorbar(xx, est, yerr=[est - lo, hi - est], fmt=marker, color=SERIES[j], markersize=8, linewidth=1.5,
                    capsize=0, markeredgecolor="white", markeredgewidth=1.2, label=name, zorder=3)
    for i, (g, _) in enumerate(groups):
        ax.plot([i - 0.32, i + 0.32], [100 * G[g]["prevalence"]] * 2, linestyle=(0, (6, 4)), color=C_TEXT2, linewidth=1.5,
                zorder=2, label="Chance level (prevalence)" if i == 0 else None)
    top = max(100 * G[g]["ci95"][k][1] for g, _ in groups for k in ("call_precision", "window_recall"))
    y_max = 5 * math.ceil(top * 1.12 / 5)
    if y_max >= 100 * SLIDE_TARGET_PRECISION:
        raise ReportError("F4: the caption says the slide target lies above the plotted range, which is no longer true")
    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in groups])
    ax.set_ylabel("Percent")
    _clean_axis(ax, "y")
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, columnspacing=1.2, handletextpad=0.4, handlelength=2.6)
    _save(fig, figdir, "F4")
    plt.close(fig)


def fig_latency(inp: Inputs, figdir: Path):
    plt = _style()
    from matplotlib.lines import Line2D
    a = (inp.lat.act_ns / 1e6).to_numpy()
    au = ((inp.lat.act_ns + inp.lat.u_ns) / 1e6).to_numpy()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    handles = []
    for x, c, lab in ((a, SERIES[0], "Fast loop"), (au, SERIES[1], "Fast loop + u_t")):
        s = np.sort(x)
        y = np.arange(1, len(s) + 1) / len(s)
        ax.step(s, y, where="post", color=c, linewidth=1.5, zorder=3)
        med, p99 = np.median(x), np.percentile(x, 99)
        ax.plot([med], [0.5], "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.plot([p99], [0.99], "D", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        handles.append(Line2D([], [], color=c, linewidth=1.5, label=f"{lab}: median {fmt_ms(med)} ms, p99 {fmt_ms(p99)} ms"))
    handles += [Line2D([], [], color=C_TEXT2, marker="o", linestyle="", markersize=8, label="median (at 50%)"),
                Line2D([], [], color=C_TEXT2, marker="D", linestyle="", markersize=8, label="p99 (at 99%)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.5)
    x_max = float(np.ceil(au.max() * 2.2)) / 2
    if x_max >= SLIDE_TARGET_FAST_LOOP_MS:
        raise ReportError("F5: the caption says the slide target lies right of the plotted range, which is no longer true")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Time per slot (ms), all 8 sensors in sequence")
    ax.set_ylabel("Share of slots with time <= x")
    _clean_axis(ax)
    _save(fig, figdir, "F5")
    plt.close(fig)


def build_figures(inp: Inputs, figdir: Path):
    for fn in (fig_tradeoff, fig_arms, fig_effects, fig_trigger, fig_latency):
        fn(inp, figdir)


# ---------------------------------------------------------------- captions, manifest, output
def build_captions(tables: list) -> str:
    lines = ["# Captions", "",
             ("Each caption says what the item shows, its seed set, and one thing it does not show. "
              "Numbers are in the tables; none is typed here."), ""]
    for fid, (what, seeds, limit) in FIG_META.items():
        lines += [f"**{fid}** {what} ({seeds}.) {limit}", ""]
    for t in tables:
        lines += [f"**{t.id}** {t.caption} {TABLE_META[t.id][2]}", ""]
    return "\n".join(lines)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_info() -> dict:
    def run(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else None
    commit, status = run("rev-parse", "HEAD"), run("status", "--porcelain")
    return {"git_commit": commit or "unknown", "git_dirty": bool(status) if status is not None else True}


def write_outputs(inp: Inputs, tables: list, tmp: Path, results: Path) -> None:
    (tmp / "tables").mkdir()
    for t in tables:
        for ext, text in (("csv", t.csv()), ("md", t.md()), ("tex", t.tex())):
            (tmp / "tables" / f"{t.id}.{ext}").write_text(text, encoding="utf-8")
    build_figures(inp, tmp / "figures")
    (tmp / "captions.md").write_text(build_captions(tables), encoding="utf-8")
    outputs = {str(p.relative_to(tmp)): sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    sources = {str(p.relative_to(results)): sha256(p) for p in sorted(inp.paths.values())}
    (tmp / "manifest.json").write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(), **git_info(), "results_dir": str(results),
        "sources": sources, "outputs": outputs}, indent=2), encoding="utf-8")


def generate(results: Path, out: Path) -> Path:
    results, out = Path(results), Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ReportError(f"output directory exists and is not empty: {out}")
    inp = load_inputs(results)
    check_inputs(inp)
    tables = build_tables(inp)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        write_outputs(inp, tables, tmp, results)
        if out.exists():
            out.rmdir()
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory; must not exist or must be empty")
    ap.add_argument("--results", default=str(ROOT / "results"), help="directory with the stored artifacts")
    a = ap.parse_args(argv)
    try:
        out = generate(Path(a.results), Path(a.out))
    except ReportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"tables and figures -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
