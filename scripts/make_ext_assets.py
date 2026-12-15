"""Tables T-G2, T-G3 and T-G4 of spec 20.10 from stored artifacts (CLAUDE.md Rule 4).

Reads only the given result folders (no simulation, no environment run, no LLM call) and writes into --out:
tables/<id>.csv|.md|.tex, captions.md and manifest.json (UTC timestamp, git commit, dirty flag, sha256 of every
input and output file). Nothing is typed by hand.

  T-G2  trigger (hybrid, oracle) x action (config 9, S1, S2, S3) minus M2+M3'   --diag-m4 and --diag-oracle
  T-G3  Lyapunov V grid                                                          --lyapunov
  T-G4  ablation of M3' (8 variants)                                             --ablation

A table whose input is not given is skipped with a message. An input folder is refused unless its manifest says
completed, its seeds (manifest and per_episode.csv) lie in 2000-2099, and the means recomputed from per_episode.csv
equal report.json. The output folder must not exist; it is built in a temporary sibling and renamed at the end.
Helpers are imported from make_report_assets.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report_assets as mra

ROOT = mra.ROOT
VAL_RANGE = mra.VAL_RANGE
VAL_LABEL = mra.VAL_LABEL
Table = mra.Table

# Registered readings (spec 20.10)
MATERIAL_PP, WS_FLOOR_PP, FLAG_PP, TOL = 2.6, -1.0, 1.0, 1e-9
SEL_TOL = 1e-9
HYBRID_ARMS = {"config 9": ("config9", "M2+M3'+M4'-Rule"), "S1": ("S1", "S1"), "S2": ("S2", "S2"), "S3": ("S3", "S3")}
VARIANTS = ["unbounded", "unbounded_no_shield", "fix_m", "fix_k", "fix_b", "only_m", "only_k", "only_b"]
OOD = ("O1", "O2", "O3")
KEEP_FILES = ("manifest.json", "report.json", "per_episode.csv", "counters.csv", "selection.json", "DIAGNOSTIC.txt")


class ExtReportError(mra.ReportError):
    """An input check failed or the output folder is unusable; nothing has been written."""


@dataclass
class Folder:
    path: Path
    manifest: dict
    report: dict
    per: pd.DataFrame


def _json(p: Path):
    if not p.is_file():
        raise ExtReportError(f"missing artifact: {p}")
    return json.loads(p.read_text())


def load_folder(path) -> Folder:
    path = Path(path)
    man = _json(path / "manifest.json")
    if man.get("completed") is not True:
        raise ExtReportError(f"{path}: manifest is not completed")
    ms = man.get("seeds")
    if not ms or min(ms) < VAL_RANGE[0] or max(ms) > VAL_RANGE[1]:
        raise ExtReportError(f"{path}: manifest seeds are not within {VAL_RANGE[0]}-{VAL_RANGE[1]}")
    pe = path / "per_episode.csv"
    if not pe.is_file():
        raise ExtReportError(f"missing artifact: {pe}")
    try:  # seed column first, so that outcomes of a wrong seed range are never read
        mra._check_seed_values(pd.read_csv(pe, usecols=["seed"]).seed, VAL_RANGE, f"{path.name}/per_episode.csv")
        per = pd.read_csv(pe)
        rep = _json(path / "report.json")
        mra.check_means(per, rep["means"], f"{path.name}/report.json")
    except mra.ReportError as e:
        raise ExtReportError(str(e)) from None
    if "selection" in rep:
        _check_selection(rep, path)
    if "counters" in rep and (path / "counters.csv").is_file():
        _check_counters(rep, path)
    return Folder(path, man, rep, per)


def _check_selection(rep: dict, path: Path) -> None:
    for g in rep["selection"]["grid"]:
        m = rep["means"].get(f"Lyapunov(V={g['V']:g})", {}).get("nominal")
        if m is None or abs(m["ws"] - g["ws"]) > SEL_TOL or abs(m["success_E"] - g["success_E"]) > SEL_TOL:
            raise ExtReportError(f"{path.name}: selection grid at V={g['V']} differs from the recomputed means")


def _check_counters(rep: dict, path: Path) -> None:
    c = pd.read_csv(path / "counters.csv")
    cols = ["n_actions", "n_shield_changed", "n_above_cap"]
    got = {str(a): {k: int(v) for k, v in g[cols].sum().items()} for a, g in c.groupby("arm")}
    if got != rep["counters"]:
        raise ExtReportError(f"{path.name}: counters in report.json differ from counters.csv")


# ---------------------------------------------------------------- T-G2
def is_material(d: dict) -> bool:
    """Registered reading of S-G2: window Emergency >= +2.6 pp with CI lower bound > 0, WS not > 1.0 pp lower."""
    w = d["window_success_E_ood"]
    return bool(w["mean"] >= MATERIAL_PP / 100 - TOL and w["ci_lo"] > 0
                and d["ws_nominal"]["mean"] >= WS_FLOOR_PP / 100 - TOL
                and d["ws_ood"]["mean"] >= WS_FLOOR_PP / 100 - TOL)


def _pooled(slow: dict, arm: str, key: str) -> float:
    n = sum(slow[arm][m]["episodes"] for m in OOD)
    return sum(slow[arm][m][key] * slow[arm][m]["episodes"] for m in OOD) / n


def table_g2(m4: Folder, oracle: Folder) -> Table:
    rows = []
    for trig, f in (("hybrid", m4), ("oracle", oracle)):
        for action, (key, arm) in HYBRID_ARMS.items():
            name = f"{key}_minus_M2+M3'"
            if name not in f.report["differences"] or arm not in f.report["slow_loop"]:
                raise ExtReportError(f"{f.path.name}: report has no {name!r} or slow_loop for {arm!r}")
            d = f.report["differences"][name]
            rows.append([trig, action, mra.fmt_ci(d["window_success_E_ood"]), mra.fmt_ci(d["ws_nominal"]),
                         mra.fmt_ci(d["ws_ood"]), f"{_pooled(f.report['slow_loop'], arm, 'mean_n_triggers'):.2f}",
                         f"{_pooled(f.report['slow_loop'], arm, 'mean_n_directive_slots'):.2f}",
                         "material" if is_material(d) else "not material"])
    cap = ("Diagnostic of why M4' gained little: trigger (frozen hybrid, oracle) by action (config 9, S1, S2, S3), "
           "each minus M2+M3', in percentage points with 95% bootstrap CI (paired by seed), pooled O1-O3 for the "
           "OOD-window Emergency success and the pooled OOD WS. The oracle arms use the true OOD label (A-90) and "
           "are not a method; this table is a diagnostic only. Trigger calls and directive slots are means per OOD "
           f"episode. \"material\": mean >= +{MATERIAL_PP} pp with CI lower bound > 0 and WS not more than "
           f"{abs(WS_FLOOR_PP)} pp below M2+M3' (nominal and pooled OOD). 8 arms, {VAL_LABEL}. It does not show "
           "that any action or trigger would help on test seeds; the frozen method is unchanged.")
    head = ["Trigger", "Action", "OOD-window Emergency, pp [95% CI]", "WS nominal, pp [95% CI]",
            "WS pooled OOD, pp [95% CI]", "Trigger calls per OOD episode", "Directive slots per OOD episode",
            "Material"]
    return Table("T-G2", cap, head, rows)


# ---------------------------------------------------------------- T-G3
def table_g3(f: Folder) -> Table:
    sel = f.report["selection"]
    qual = {float(v) for v in sel["qualifying"]}
    rows = []
    for g in sel["grid"]:
        v = float(g["V"])
        rows.append([f"V={v:g}", mra.fmt_ws(g["ws"]), mra.fmt_pct(g["success_E"]),
                     "yes" if v in qual else "no", "yes" if abs(v - float(sel["V"])) < 1e-15 else "no"])
    for arm in ("M2", "DecOppPaced"):
        m = f.report["means"].get(arm, {}).get("nominal")
        if m:
            rows.append([f"{arm} (reference)", mra.fmt_ws(m["ws"]), mra.fmt_pct(m["success_E"]), "-", "-"])
    cap = ("Lyapunov baseline (A-92): nominal WS and Emergency success (%) for each V of the grid, with M2 and "
           f"DecOppPaced as reference. Qualifying means WS >= {sel['threshold']:.7f}; the selected V is the "
           + ("qualifying V with the highest Emergency success (ties to the first listed)" if not sel["fallback"]
              else "V with the highest WS (no V qualified)")
           + f". Descriptive, not a test result, {VAL_LABEL}. It does not show how the baseline would be ranked on "
             "other seeds, and no V was tuned beyond this rule.")
    head = ["V / arm", "WS nominal", "Emergency success nominal (%)", "Qualifying", "Selected"]
    return Table("T-G3", cap, head, rows)


# ---------------------------------------------------------------- T-G4
def contribution_flag(stat: dict) -> str:
    ok = stat["mean"] >= FLAG_PP / 100 - TOL and stat["ci_lo"] > 0
    return "contributes" if ok else "no contribution shown"


def table_g4(f: Folder) -> Table:
    var, cnt = f.report["variants"], f.report.get("counters", {})
    rows = []
    g = lambda d, k: mra.fmt_ci(d[k]) if k in d else "n/a"
    for v in [x for x in VARIANTS if x in var]:
        a, b = var[v]["m3_minus_variant"], var[v]["variant_minus_m2"]
        flag = contribution_flag(a["ws_nominal"]) if "ws_nominal" in a else "n/a"
        if var[v].get("flag") not in (None, flag):
            raise ExtReportError(f"{f.path.name}: flag of {v!r} in report.json ({var[v]['flag']!r}) differs from "
                                 f"the registered rule ({flag!r})")
        c = cnt.get(v)
        shield = f"{c['n_shield_changed']}/{c['n_actions']}" if c else "n/a"
        cap = f"{c['n_above_cap']}/{c['n_actions']}" if c else "n/a"
        rows.append([v, g(a, "ws_nominal"), flag, g(a, "success_E_nominal"), g(a, "ws_ood"),
                     g(a, "window_success_E_ood"), g(b, "ws_nominal"), g(b, "success_E_nominal"), g(b, "ws_ood"),
                     g(b, "window_success_E_ood"), shield, cap])
    cap_text = (f"Ablation of M3' (A-93), {len(rows)} variants, no slow loop. Differences in percentage points with 95% "
                "bootstrap CI paired by seed: M2+M3' minus variant, and variant minus M2; WS and Emergency success "
                "nominal and pooled O1-O3, and Emergency success inside the OOD window. \"contributes\": M2+M3' minus "
                f"variant in nominal WS >= +{FLAG_PP} pp with CI lower bound > 0, otherwise \"no contribution shown\". "
                "Counters (evaluation only, summed over modes and checkpoints): sensor actions changed by the shield "
                "and sensor actions above the energy cap, as changed or over-cap / total actions. "
                f"{VAL_LABEL}. The masked variants (fix_*, only_*) show what the trained policy relies on, not what "
                "training without that component would reach, and the effects need not add up.")
    head = ["Variant", "M2+M3' - variant: WS nominal", "Contributes", "Emergency nominal", "WS pooled OOD",
            "Emergency OOD window", "Variant - M2: WS nominal", "Emergency nominal", "WS pooled OOD",
            "Emergency OOD window", "Shield changed", "Above energy cap"]
    return Table("T-G4", cap_text, head, rows)


# ---------------------------------------------------------------- output
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def generate(out, m4=None, oracle=None, lyapunov=None, ablation=None) -> Path:
    out = Path(out)
    if out.exists():
        raise ExtReportError(f"output directory exists, will not overwrite: {out}")
    jobs, folders = [], {}
    load = lambda p: folders.setdefault(str(p), load_folder(p))
    if m4 and oracle:
        jobs.append(lambda: table_g2(load(m4), load(oracle)))
    else:
        print("T-G2 skipped: needs both --diag-m4 and --diag-oracle", file=sys.stderr)
    for name, arg, flag, fn in (("T-G3", lyapunov, "--lyapunov", table_g3), ("T-G4", ablation, "--ablation", table_g4)):
        if arg:
            jobs.append(lambda arg=arg, fn=fn: fn(load(arg)))
        else:
            print(f"{name} skipped: no input given ({flag})", file=sys.stderr)
    if not jobs:
        raise ExtReportError("no input folder given, nothing to build")
    tables = [j() for j in jobs]  # every check runs before anything is written
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        (tmp / "tables").mkdir()
        for t in tables:
            for ext, text in (("csv", t.csv()), ("md", t.md()), ("tex", t.tex())):
                (tmp / "tables" / f"{t.id}.{ext}").write_text(text, encoding="utf-8")
        (tmp / "captions.md").write_text("# Captions\n\n" + "\n\n".join(f"**{t.id}** {t.caption}" for t in tables)
                                         + "\n", encoding="utf-8")
        inputs = {f"{_rel(f.path)}/{n}": _sha(f.path / n) for f in folders.values() for n in KEEP_FILES
                  if (f.path / n).is_file()}
        outputs = {str(p.relative_to(tmp)): _sha(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        (tmp / "manifest.json").write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(), **mra.git_info(), "tables": [t.id for t in tables],
            "inputs": inputs, "outputs": outputs}, indent=2), encoding="utf-8")
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new output directory (must not exist)")
    ap.add_argument("--diag-m4", help="folder of the hybrid-trigger diagnostic (T-G2)")
    ap.add_argument("--diag-oracle", help="folder of the oracle-trigger diagnostic (T-G2)")
    ap.add_argument("--lyapunov", help="folder of the Lyapunov V grid (T-G3)")
    ap.add_argument("--ablation", help="folder of the M3' ablation (T-G4)")
    a = ap.parse_args(argv)
    try:
        out = generate(a.out, a.diag_m4, a.diag_oracle, a.lyapunov, a.ablation)
    except mra.ReportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"tables -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
