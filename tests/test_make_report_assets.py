"""scripts/make_report_assets.py: every report table and figure comes from stored artifacts (CLAUDE.md Rule 4).

The unit tests use small synthetic artifacts in tmp_path (no dependency on results/). One test at the end runs on
the real artifacts and cross-checks the values of findings F-31 to F-36; it is skipped when results/ is absent.
"""

import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mra", ROOT / "scripts" / "make_report_assets.py")
mra = importlib.util.module_from_spec(_spec)
sys.modules["mra"] = mra  # dataclasses need the module registered
_spec.loader.exec_module(mra)

TABLE_IDS = ["T1a", "T1b", "T1c", "T2", "T2b", "T3", "T3b", "T4", "T4g", "T5", "T5b", "T6", "T6b", "T7", "T7b"]
FIGURE_IDS = ["F1", "F2", "F3", "F4", "F5"]
MODES = ["nominal", "O1", "O2", "O3"]
P1_ARMS = ["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]
CKS = ["ck0", "ck1"]


# ---------------------------------------------------------------- synthetic artifacts
def _w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def _stat(mean, lo=None, hi=None, **extra):
    lo = mean - 0.01 if lo is None else lo
    hi = mean + 0.01 if hi is None else hi
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": 3, "n_pairs": 3, "n_dropped": 0, **extra}


def _means(df, arm, with_n=True):
    out = {}
    for mode in MODES:
        s = df[(df.arm == arm) & (df["mode"] == mode)]
        e = {"ws": float(s.ws.mean())}
        for k in ("success_E", "window_success_E"):
            v = s[k].mean()
            e[k] = None if math.isnan(v) else float(v)
        out[mode] = e
    return out


def _episodes(arms, seeds, rng, cks):
    rows = []
    for arm in arms:
        for mode in MODES:
            for ck in cks if arm not in ("UB-H-prio", "M2", "MAPPO", "DecOppPaced") else ["-"]:
                for s in seeds:
                    ub = arm == "UB-H-prio"
                    rows.append({
                        "arm": arm, "mode": mode, "checkpoint": ck, "seed": s,
                        "ws": rng.uniform(0.3, 0.8),
                        "success_E": np.nan if ub else rng.uniform(0.2, 0.7),
                        "window_success_E": np.nan if (ub or mode == "nominal") else rng.uniform(0.2, 0.5),
                        "window_n_E": 0, "violations": 0, "cap_violations": 0, "reserved_violations": 0,
                        "gamma_violations": 0, "n_triggers": 0,
                    })
    return pd.DataFrame(rows)


def _trigger_group(rng, prev):
    prec, rec = rng.uniform(0.2, 0.4), rng.uniform(0.2, 0.4)
    ci = lambda v: [v - 0.05, v + 0.05]
    return {
        "n_slots": 900, "n_calls": 80, "call_precision": prec, "window_recall": rec, "covered_recall": 0.5,
        "call_precision_one_slot_delay": 0.4, "prevalence": prev, "call_rate": 0.09,
        "ci95": {"call_precision": ci(prec), "window_recall": ci(rec), "call_precision_one_slot_delay": ci(0.4)},
        "components": {c: {"slot_precision": 0.3, "slot_recall": 0.2, "fire_rate": 0.1,
                           **({"auroc": 0.55} if c != "union" else {})} for c in ["u", "v", "k", "union"]},
    }


def _lat(x_ms):
    return {"n": len(x_ms), "median_ms": float(np.median(x_ms)), "p90_ms": float(np.percentile(x_ms, 90)),
            "p99_ms": float(np.percentile(x_ms, 99)), "max_ms": float(np.max(x_ms))}


def make_results(root: Path, test_seeds=(9000, 9001, 9002), val_seeds=(2000, 2001, 2002), seed=0) -> Path:
    """A tiny but self-consistent copy of the artifact layout that the script reads."""
    rng = np.random.default_rng(seed)
    R = root / "results"
    # ---- test phase 1
    p1 = _episodes(P1_ARMS, test_seeds, rng, CKS)
    d = R / "r1_test_phase1_2026-12-14"
    d.mkdir(parents=True)
    p1.to_csv(d / "per_episode.csv", index=False)
    _w(d / "manifest.json", {"seeds": list(test_seeds), "git_commit": "abc"})
    # ---- X2
    x2 = _episodes(["X2"], test_seeds, rng, CKS)
    x2["n_calls"] = 1
    x2["n_fallbacks"] = 0
    d = R / "x2_phase2_2026-12-15"
    d.mkdir(parents=True)
    x2.to_csv(d / "per_episode.csv", index=False)
    _w(d / "manifest.json", {"seeds": list(test_seeds), "n_calls": 6})
    calls = [{"mode": "O1", "seed": 9000, "slot": i,
              "directive": {"gamma_emg": g, "ttl_slots": t, "reserved_subcarriers": list(range(r))}}
             for i, (g, t, r) in enumerate([(1.0, 5, 0), (1.5, 3, 1), (2.0, 5, 0), (2.0, 2, 2), (1.0, 5, 0), (2.0, 5, 0)])]
    (d / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n")
    lat = {"mean": 700.0, "median": 778.07, "p90": 797.05, "max": 825.42}
    summ = {"n_calls": len(calls), "ok_fraction": 1.0, "latency_ms": lat}
    _w(d / "calls_summary.json", summ)
    # ---- analysis (phase 1)
    ref = {a: _means(p1, a) for a in P1_ARMS}
    for m in MODES:
        ref["UB-H-prio"][m].pop("success_E")
        ref["UB-H-prio"][m].pop("window_success_E")
    ge = {a: {"violations": 0, "cap_violations": 0, "reserved_violations": 0, "gamma_violations": 0, "rows": 24}
          for a in ["M2", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]}
    ge["M2"]["cap_violations"] = None
    h3 = {r: {"nominal": {"ws": _stat(0.07), "success_E": _stat(0.2)},
              "ood": {"ws": _stat(0.05), "window_success_E": _stat(0.1)}} for r in ["PD-ES-MAPPO", "MAPPO"]}
    A = {
        "seed_check": {"ok": True, "n_expected_seeds": 3, "missing": [], "bad": []},
        "h_r1": {"status": "pass",
                 "ws_nominal": _stat(0.0458, threshold=0.025, passes=True),
                 "success_E_nominal": _stat(0.0155, floor=-0.01, passes=True)},
        "h_r2": {"status": "fail", "primary": _stat(0.0168, threshold=0.04, passes=False), "g_e4_safe": True,
                 "guardrail": {"floor": -0.01, "passes": True, "nominal": _stat(-0.0004), "ood": _stat(-0.0011)}},
        "decomposition": {"full_minus_M2M3": _stat(0.003), "M2M3_minus_M2": _stat(0.0138), "X1_minus_M2": _stat(0.0016)},
        "h_r3": h3, "reference": ref, "g_e4": ge, "g_e4_safe": True, "partial": False,
    }
    _w(R / "r1_analysis_2026-12-14" / "report.json", A)
    X = {
        "status": "measured", "descriptive_only": True, "infra_fraction": 0.0, "infra_max": 0.5,
        "calls": summ,
        "differences": {k: {m: _stat(-0.002) for m in ["window_success_E_ood", "ws_nominal", "ws_ood",
                                                      "success_E_nominal", "success_E_ood"]}
                        for k in ["X2_minus_rule", "X2_minus_M2M3"]},
        "g_e4": {"violations": 0, "cap_violations": 0, "reserved_violations": 0, "gamma_violations": 0},
        "means_x2": _means(x2, "X2"),
    }
    _w(R / "r1_x2_analysis_2026-12-15" / "report.json", X)
    # ---- validation compare
    cdf = _episodes(["DecOppPaced", "M2", "M2+M3'"], val_seeds, rng, CKS)
    d = R / "r1_supp_compare_2026-12-15"
    d.mkdir(parents=True)
    cdf.to_csv(d / "per_episode.csv", index=False)
    _w(d / "manifest.json", {"seeds": list(val_seeds)})
    keys = ["ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood", "window_success_E_ood"]
    _w(d / "report.json", {
        "label": "validation seeds 2000-2099, descriptive, not a test result",
        "differences": {k: {kk: _stat(0.01) for kk in keys} for k in ["M2M3_minus_DecOppPaced", "M2M3_minus_M2"]},
        "means": {a: _means(cdf, a) for a in ["DecOppPaced", "M2", "M2+M3'"]},
    })
    # ---- validation trigger
    d = R / "r1_supp_trigger_2026-12-15"
    d.mkdir(parents=True)
    _w(d / "manifest.json", {"seeds": list(val_seeds)})
    groups = {g: _trigger_group(rng, 0.3) for g in ["O1", "O2", "O3", "OOD"]}
    groups["nominal"] = _trigger_group(rng, 0.0)
    groups["all"] = _trigger_group(rng, 0.225)
    _w(d / "report.json", {"label": "validation seeds 2000-2099", "groups": groups})
    pd.DataFrame({"mode": "O1", "seed": list(val_seeds), "t": 0}).to_csv(d / "slots.csv", index=False)
    # ---- validation latency
    d = R / "r1_supp_latency_2026-12-15"
    d.mkdir(parents=True)
    _w(d / "manifest.json", {"seeds": list(val_seeds)})
    n = 400
    samples = pd.DataFrame({
        "mode": np.tile(MODES, n // 4), "checkpoint": "ck0", "seed": rng.choice(list(val_seeds), n), "t": 0,
        "act_ns": rng.integers(900_000, 1_300_000, n), "u_ns": rng.integers(300_000, 450_000, n)})
    samples.to_csv(d / "samples.csv", index=False)
    a, u = samples.act_ns / 1e6, samples.u_ns / 1e6
    by_mode = {m: {"act": _lat(a[samples["mode"] == m])} for m in MODES}
    _w(d / "report.json", {
        "label": "validation seeds 2000-2099",
        "cpu": {"cpu_model": "Test CPU", "logical_cpus": 4, "pinned_cpu": 0, "governor": "performance",
                "torch_threads": 1, "niceness": 0, "load_average": [0.5, 0.4, 0.3], "platform": "Linux"},
        "warmup_episodes": 20,
        "pooled": {"act": _lat(a), "uncertainty": _lat(u), "act_plus_u": _lat(a + u)},
        "by_mode": by_mode,
    })
    return R


def _edit(R: Path, rel: str, fn) -> None:
    p = R / rel
    obj = json.loads(p.read_text())
    fn(obj)
    p.write_text(json.dumps(obj))


A_REL = "r1_analysis_2026-12-14/report.json"


@pytest.fixture()
def res(tmp_path):
    return make_results(tmp_path)


def tree(p: Path):
    return sorted(str(x.relative_to(p)) for x in p.rglob("*")) if p.exists() else None


# ---------------------------------------------------------------- formatting
def test_rounding_and_na():
    assert mra.fmt_pp(0.045826) == "+4.58"
    assert mra.fmt_pp(-0.0021049) == "-0.21"
    assert mra.fmt_pp(0.0) == "+0.00"
    assert mra.fmt_ws(0.72388) == "0.724"
    assert mra.fmt_pct(0.31175) == "31.2"
    assert mra.fmt_ms(0.98716) == "0.99"
    for f in (mra.fmt_pp, mra.fmt_ws, mra.fmt_pct, mra.fmt_ms):
        assert f(None) == "n/a"
        assert f(float("nan")) == "n/a"


def test_tex_escape():
    assert mra.tex_escape("a_b & 50% #1 $x") == r"a\_b \& 50\% \#1 \$x"


# ---------------------------------------------------------------- happy path
def test_all_files_and_manifest_hashes(res, tmp_path):
    out = tmp_path / "out"
    mra.generate(res, out)
    for t in TABLE_IDS:
        for ext in ("csv", "md", "tex"):
            assert (out / "tables" / f"{t}.{ext}").is_file(), (t, ext)
    for f in FIGURE_IDS:
        for ext in ("pdf", "png"):
            assert (out / "figures" / f"{f}.{ext}").stat().st_size > 1000, (f, ext)
    assert (out / "captions.md").is_file()
    man = json.loads((out / "manifest.json").read_text())
    assert man["timestamp"].endswith("+00:00")
    assert "git_commit" in man and isinstance(man["git_dirty"], bool)
    assert man["sources"] and man["outputs"]
    for rel, h in man["outputs"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == h
    for rel, h in man["sources"].items():
        assert hashlib.sha256((res / rel).read_bytes()).hexdigest() == h
    assert "manifest.json" not in man["outputs"]
    assert any(k.endswith("calls.jsonl") for k in man["sources"])
    cap = (out / "captions.md").read_text()
    for i in TABLE_IDS + FIGURE_IDS:
        assert f"**{i}**" in cap
    assert "85%" in cap and "chance" in cap


def test_captions_in_md_and_tex_with_seed_sets(res, tmp_path):
    out = tmp_path / "out"
    mra.generate(res, out)
    for t in ("T1a", "T2", "T4", "T5"):
        assert "test seeds 9000-9099" in (out / "tables" / f"{t}.md").read_text()
        tex = (out / "tables" / f"{t}.tex").read_text()
        assert tex.startswith("% ") and "test seeds 9000-9099" in tex.splitlines()[0]
    for t in ("T3", "T3b", "T6", "T6b", "T7", "T7b"):
        assert "validation seeds 2000-2099" in (out / "tables" / f"{t}.md").read_text()
        assert "validation seeds 2000-2099" in (out / "tables" / f"{t}.tex").read_text().splitlines()[0]


def test_values_and_na_in_tables(res, tmp_path):
    out = tmp_path / "out"
    mra.generate(res, out)
    t1b = pd.read_csv(out / "tables" / "T1b.csv", dtype=str, keep_default_na=False)
    ub = t1b[t1b.iloc[:, 0] == "UB-H-prio"].iloc[0]
    assert ub["nominal"] == "n/a"
    t2 = pd.read_csv(out / "tables" / "T2.csv", dtype=str, keep_default_na=False)
    assert "+4.58 [+3.58, +5.58]" in t2.iloc[0, 1]
    t4g = pd.read_csv(out / "tables" / "T4g.csv", dtype=str, keep_default_na=False)
    assert "n/a" in t4g.iloc[0].tolist()  # M2 energy-cap counter is null in the report
    assert "\\_" not in (out / "tables" / "T1a.csv").read_text()
    assert "M2+M3'" in (out / "tables" / "T1a.tex").read_text()


def test_pass_fail_words_follow_report_fields(res, tmp_path):
    out1 = tmp_path / "o1"
    mra.generate(res, out1)
    t2 = pd.read_csv(out1 / "tables" / "T2.csv", dtype=str, keep_default_na=False)
    t4 = pd.read_csv(out1 / "tables" / "T4.csv", dtype=str, keep_default_na=False)
    assert t2.iloc[0, -1] == "met" and t2.iloc[2, -1] == "pass"
    assert t4.iloc[0, -1] == "not met"

    def flip(a):
        a["h_r1"]["ws_nominal"]["passes"] = False
        a["h_r1"]["status"] = "fail"
        a["h_r2"]["primary"]["passes"] = True

    _edit(res, A_REL, flip)
    out2 = tmp_path / "o2"
    mra.generate(res, out2)
    t2 = pd.read_csv(out2 / "tables" / "T2.csv", dtype=str, keep_default_na=False)
    t4 = pd.read_csv(out2 / "tables" / "T4.csv", dtype=str, keep_default_na=False)
    assert t2.iloc[0, -1] == "not met" and t2.iloc[2, -1] == "fail"
    assert t4.iloc[0, -1] == "met"


# ---------------------------------------------------------------- checks
def test_seed_guard_test_csv(res, tmp_path):
    p = res / "r1_test_phase1_2026-12-14" / "per_episode.csv"
    df = pd.read_csv(p)
    df.loc[0, "seed"] = 2005
    df.to_csv(p, index=False)
    with pytest.raises(mra.ReportError, match="seed"):
        mra.generate(res, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_seed_guard_x2_csv(res, tmp_path):
    p = res / "x2_phase2_2026-12-15" / "per_episode.csv"
    df = pd.read_csv(p)
    df.loc[3, "seed"] = 9100
    df.to_csv(p, index=False)
    with pytest.raises(mra.ReportError, match="seed"):
        mra.generate(res, tmp_path / "out")


def test_seed_guard_validation_manifest(res, tmp_path):
    _edit(res, "r1_supp_trigger_2026-12-15/manifest.json", lambda m: m.update(seeds=[2000, 9001]))
    with pytest.raises(mra.ReportError, match="seed"):
        mra.generate(res, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_mean_mismatch(res, tmp_path):
    _edit(res, A_REL, lambda a: a["reference"]["M2"]["O1"].update(ws=a["reference"]["M2"]["O1"]["ws"] + 1e-9))
    with pytest.raises(mra.ReportError, match="mean"):
        mra.generate(res, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_mean_mismatch_validation(res, tmp_path):
    _edit(res, "r1_supp_compare_2026-12-15/report.json",
          lambda c: c["means"]["M2"]["nominal"].update(success_E=0.5))
    with pytest.raises(mra.ReportError, match="mean"):
        mra.generate(res, tmp_path / "out")


def test_call_count_mismatch(res, tmp_path):
    p = res / "x2_phase2_2026-12-15" / "calls.jsonl"
    p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(mra.ReportError, match="calls"):
        mra.generate(res, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_missing_artifact(res, tmp_path):
    (res / "r1_supp_latency_2026-12-15" / "samples.csv").unlink()
    with pytest.raises(mra.ReportError, match="samples.csv"):
        mra.generate(res, tmp_path / "out")


def test_refuses_non_empty_output_dir(res, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(mra.ReportError, match="not empty"):
        mra.generate(res, out)
    assert tree(out) == ["keep.txt"]
    assert mra.main(["--out", str(out), "--results", str(res)]) == 2


def test_empty_existing_output_dir_is_accepted(res, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert mra.main(["--out", str(out), "--results", str(res)]) == 0
    assert (out / "manifest.json").is_file()


def test_no_partial_output_after_late_failure(res, tmp_path, monkeypatch):
    out = tmp_path / "parent" / "out"

    def boom(*a, **k):
        raise RuntimeError("figure failed")

    monkeypatch.setattr(mra, "fig_latency", boom)
    with pytest.raises(RuntimeError):
        mra.generate(res, out)
    assert not out.exists()
    assert tree(tmp_path / "parent") == []  # no temp dir left behind


def test_main_reports_check_failure(res, tmp_path, capsys):
    _edit(res, A_REL, lambda a: a["seed_check"].update(ok=False))
    assert mra.main(["--out", str(tmp_path / "out"), "--results", str(res)]) == 2
    assert "seed_check" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_does_not_mutate_inputs(res, tmp_path):
    before = {p: p.read_bytes() for p in res.rglob("*") if p.is_file()}
    mra.generate(res, tmp_path / "out")
    assert before == {p: p.read_bytes() for p in res.rglob("*") if p.is_file()}
    assert copy.copy(before) == before


# ---------------------------------------------------------------- real artifacts
REAL = ROOT / "results" / "r1_analysis_2026-12-14" / "report.json"


@pytest.mark.skipif(not REAL.exists() or not (ROOT / "results" / "r1_supp_latency_2026-12-15" / "samples.csv").exists(),
                    reason="results/ is local (gitignored)")
def test_real_artifacts_match_findings_f31_to_f36(tmp_path):
    out = tmp_path / "real"
    assert mra.main(["--out", str(out)]) == 0

    def cell(table, row_prefix, col):
        t = pd.read_csv(out / "tables" / f"{table}.csv", dtype=str, keep_default_na=False)
        r = t[t.iloc[:, 0].str.startswith(row_prefix)].iloc[0]
        return r[col] if isinstance(col, str) else r.iloc[col]

    lead = lambda s: s.split(" ")[0]
    assert lead(cell("T2", "WS(M2+M3')", 1)) == "+4.58"  # F-31
    assert lead(cell("T2", "Emergency success(M2+M3')", 1)) == "+1.55"
    assert lead(cell("T2b", "M2+M3' - PD-ES-MAPPO", 1)) == "+7.23"
    assert lead(cell("T2b", "M2+M3' - MAPPO", 1)) == "+12.06"
    assert lead(cell("T4", "Full arm - M2", 1)) == "+1.68"  # F-32
    assert lead(cell("T4", "M3' part", 1)) == "+1.38"
    assert lead(cell("T4", "M4' part", 1)) == "+0.30"
    assert cell("T4", "Full arm - M2", -1) == "not met"
    assert lead(cell("T5", "Emergency in OOD window", 1)) == "-0.21"  # F-33
    assert lead(cell("T3", "M2+M3' - DecOppPaced", 1)) == "-0.72"  # F-34
    assert lead(cell("T3", "M2+M3' - DecOppPaced", 3)) == "+18.62"
    assert cell("T6", "O1-O3 pooled", 2).startswith("31.2 [")  # F-35
    assert cell("T6", "O1-O3 pooled", 4).startswith("28.9 [")
    assert cell("T7", "Fast loop", 2) == "0.99"  # F-36
    assert cell("T7", "Fast loop", 4) == "1.22"
    assert cell("T7", "Fast loop", 5) == "1.96"


def test_captions_about_slide_targets_are_guarded(res, tmp_path, monkeypatch):
    """The F4 and F5 captions say the slide target is outside the plotted range; the run stops if it is not."""
    for name, value, fig in (("SLIDE_TARGET_PRECISION", 0.01, "F4"), ("SLIDE_TARGET_FAST_LOOP_MS", 0.01, "F5")):
        with monkeypatch.context() as m:
            m.setattr(mra, name, value)
            with pytest.raises(mra.ReportError, match=fig):
                mra.generate(res, tmp_path / "out")
        assert not (tmp_path / "out").exists()
