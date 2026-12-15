"""scripts/make_ext_assets.py: T-G2, T-G3, T-G4 of spec 20.10 from stored artifacts (CLAUDE.md Rule 4).

Unit tests use small synthetic artifact folders in tmp_path; they do not read results/.
"""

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
_spec = importlib.util.spec_from_file_location("meg", ROOT / "scripts" / "make_ext_assets.py")
meg = importlib.util.module_from_spec(_spec)
sys.modules["meg"] = meg
_spec.loader.exec_module(meg)

MODES = ["nominal", "O1", "O2", "O3"]
SEEDS = [2000, 2001, 2002]
S_ARMS = ["M2+M3'", "M2+M3'+M4'-Rule", "S1", "S2", "S3"]
VARIANTS = ["unbounded", "unbounded_no_shield", "fix_m", "fix_k", "fix_b", "only_m", "only_k", "only_b"]
V_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]


def _w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def _stat(mean, lo=None, hi=None):
    lo = mean - 0.01 if lo is None else lo
    hi = mean + 0.01 if hi is None else hi
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": 3, "n_pairs": 3, "n_dropped": 0}


def _rows(arms, seeds=SEEDS, modes=MODES, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for arm in arms:
        for mode in modes:
            for s in seeds:
                rows.append({"arm": arm, "mode": mode, "checkpoint": "-", "seed": s, "ws": rng.uniform(0.3, 0.7),
                             "success_E": rng.uniform(0.2, 0.7),
                             "window_success_E": np.nan if mode == "nominal" else rng.uniform(0.2, 0.5)})
    return pd.DataFrame(rows)


def _means(df):
    out = {}
    for arm, x in df.groupby("arm"):
        out[arm] = {}
        for mode, g in x.groupby("mode"):
            out[arm][mode] = {k: (None if math.isnan(g[k].mean()) else float(g[k].mean()))
                              for k in ("ws", "success_E", "window_success_E")}
    return out


def _manifest(df, seeds=SEEDS, completed=True, **extra):
    return {"label": "validation seeds 2000-2099", "seeds": list(seeds), "completed": completed,
            "modes": MODES, "arms": list(df.arm.unique()), **extra}


def _diff_set(ws_nom, ws_ood, win, win_lo=None):
    return {"ws_nominal": _stat(ws_nom), "ws_ood": _stat(ws_ood), "success_E_nominal": _stat(0.0),
            "success_E_ood": _stat(0.0), "window_success_E_ood": _stat(win, win_lo)}


def make_diag(root: Path, name: str, oracle=False, **over) -> Path:
    d = root / name
    df = _rows(S_ARMS)
    df["n_triggers"] = 1
    df["n_directive_slots"] = 5
    d.mkdir(parents=True)
    df.to_csv(d / "per_episode.csv", index=False)
    diffs = {}
    for s in ("S1", "S2", "S3"):
        diffs[f"{s}_minus_M2+M3'"] = _diff_set(-0.002, -0.003, 0.01 if not oracle else 0.04, 0.001)
        diffs[f"{s}_minus_config9"] = _diff_set(0.0, 0.0, 0.0)
    diffs["config9_minus_M2+M3'"] = _diff_set(-0.001, -0.001, 0.0018, -0.0001)
    diffs.update(over)
    slow = {a: {m: {"episodes": 3, "mean_n_triggers": 1.0, "mean_n_directive_slots": 5.0} for m in MODES}
            for a in S_ARMS}
    for m in MODES:
        slow["M2+M3'"][m]["mean_n_triggers"] = 0.0
        slow["M2+M3'"][m]["mean_n_directive_slots"] = 0.0
    _w(d / "report.json", {"label": "x", "differences": diffs, "means": _means(df), "slow_loop": slow})
    _w(d / "manifest.json", _manifest(df))
    return d


def make_lyap(root: Path, name="lyap") -> Path:
    d = root / name
    arms = ["DecOppPaced", "M2"] + [f"Lyapunov(V={v:g})" for v in V_GRID]
    df = _rows(arms, modes=["nominal"])
    d.mkdir(parents=True)
    df.to_csv(d / "per_episode.csv", index=False)
    mm = _means(df)
    grid = [{"V": v, "ws": mm[f"Lyapunov(V={v:g})"]["nominal"]["ws"],
             "success_E": mm[f"Lyapunov(V={v:g})"]["nominal"]["success_E"]} for v in V_GRID]
    sel = {"V": 0.01, "fallback": False, "criterion": "success_E", "qualifying": [0.003, 0.01, 0.03],
           "threshold": 0.4445702080601491, "tolerance": 1e-12, "grid": grid}
    _w(d / "report.json", {"label": "x", "selection": sel, "means": mm})
    _w(d / "selection.json", sel)
    _w(d / "manifest.json", _manifest(df, modes=["nominal"]))
    return d


def make_abl(root: Path, name="abl") -> Path:
    d = root / name
    df = _rows(["M2", "M2+M3'"] + VARIANTS)
    d.mkdir(parents=True)
    df.to_csv(d / "per_episode.csv", index=False)
    var = {}
    for i, v in enumerate(VARIANTS):
        ws = 0.012 if i == 0 else 0.004
        var[v] = {"m3_minus_variant": _diff_set(ws, 0.0, 0.0), "variant_minus_m2": _diff_set(0.03, 0.02, 0.0),
                  "flag": "contributes" if i == 0 else "no contribution shown"}
    var["unbounded"]["m3_minus_variant"]["ws_nominal"] = _stat(0.012, 0.004, 0.02)
    counters = {"M2+M3'": {"n_actions": 100, "n_shield_changed": 0, "n_above_cap": 0},
                "unbounded": {"n_actions": 100, "n_shield_changed": 7, "n_above_cap": 0},
                "unbounded_no_shield": {"n_actions": 100, "n_shield_changed": 0, "n_above_cap": 9}}
    cdf = pd.DataFrame([{"arm": a, "mode": "nominal", "checkpoint": "ck", **c} for a, c in counters.items()])
    cdf.to_csv(d / "counters.csv", index=False)
    _w(d / "report.json", {"label": "x", "variants": var, "means": _means(df), "counters": counters})
    _w(d / "manifest.json", _manifest(df))
    return d


@pytest.fixture
def folders(tmp_path):
    return {"m4": make_diag(tmp_path, "m4"), "oracle": make_diag(tmp_path, "oracle", oracle=True),
            "lyap": make_lyap(tmp_path), "abl": make_abl(tmp_path)}


def _gen(tmp_path, f, name="out", **kw):
    args = {"m4": f["m4"], "oracle": f["oracle"], "lyapunov": f["lyap"], "ablation": f["abl"]}
    args.update(kw)
    return meg.generate(tmp_path / name, **args)


# ---------------------------------------------------------------- T-G2
def test_g2_rows_and_caption(folders):
    t = meg.table_g2(meg.load_folder(folders["m4"]), meg.load_folder(folders["oracle"]))
    assert t.id == "T-G2" and len(t.rows) == 8
    assert [r[0] for r in t.rows] == ["hybrid"] * 4 + ["oracle"] * 4
    assert [r[1] for r in t.rows] == ["config 9", "S1", "S2", "S3"] * 2
    for phrase in ("diagnostic", "true OOD label", "not a method", "validation seeds 2000-2099"):
        assert phrase in t.caption


def test_g2_material_flag(folders):
    t = meg.table_g2(meg.load_folder(folders["m4"]), meg.load_folder(folders["oracle"]))
    flag = {(r[0], r[1]): r[-1] for r in t.rows}
    assert flag[("oracle", "S1")] == "material" and flag[("hybrid", "S1")] == "not material"
    assert flag[("hybrid", "config 9")] == "not material"


@pytest.mark.parametrize("win,lo,wsn,wso,expected", [
    (0.026, 0.001, 0.0, 0.0, True), (0.0259, 0.001, 0.0, 0.0, False), (0.05, 0.0, 0.0, 0.0, False),
    (0.05, -0.001, 0.0, 0.0, False), (0.05, 0.001, -0.01, 0.0, True), (0.05, 0.001, -0.0101, 0.0, False),
    (0.05, 0.001, 0.0, -0.0101, False), (0.05, 0.001, 0.02, 0.02, True)])
def test_material_rule(win, lo, wsn, wso, expected):
    assert meg.is_material(_diff_set(wsn, wso, win, lo)) is expected


def test_g2_trigger_and_slot_columns(folders):
    t = meg.table_g2(meg.load_folder(folders["m4"]), meg.load_folder(folders["oracle"]))
    row = next(r for r in t.rows if r[:2] == ["hybrid", "S1"])
    assert "1.00" in row[-3] and "5.00" in row[-2]


# ---------------------------------------------------------------- T-G3
def test_g3_grid(folders):
    t = meg.table_g3(meg.load_folder(folders["lyap"]))
    assert t.id == "T-G3"
    v_rows = [r for r in t.rows if r[0].startswith("V=")]
    assert [r[0] for r in v_rows] == [f"V={v:g}" for v in V_GRID]
    assert [r[-1] for r in v_rows] == ["no", "no", "yes", "no", "no", "no"]
    assert [r[-2] for r in v_rows] == ["no", "yes", "yes", "yes", "no", "no"]
    assert {r[0] for r in t.rows if not r[0].startswith("V=")} == {"M2 (reference)", "DecOppPaced (reference)"}


def test_g3_selection_must_match_means(tmp_path):
    d = make_lyap(tmp_path)
    rep = json.loads((d / "report.json").read_text())
    rep["selection"]["grid"][0]["ws"] += 0.01
    (d / "report.json").write_text(json.dumps(rep))
    with pytest.raises(meg.ExtReportError, match="selection"):
        meg.load_folder(d)


# ---------------------------------------------------------------- T-G4
def test_g4_rows(folders):
    t = meg.table_g4(meg.load_folder(folders["abl"]))
    assert t.id == "T-G4" and [r[0] for r in t.rows] == VARIANTS
    assert t.rows[0][2] == "contributes" and t.rows[1][2] == "no contribution shown"
    joined = " ".join(map(str, t.rows[0]))
    assert "7/100" in joined
    assert "9/100" in " ".join(map(str, t.rows[1]))


def test_g4_flag_mismatch_refused(tmp_path):
    d = make_abl(tmp_path)
    rep = json.loads((d / "report.json").read_text())
    rep["variants"]["fix_m"]["flag"] = "contributes"
    (d / "report.json").write_text(json.dumps(rep))
    with pytest.raises(meg.ExtReportError, match="flag"):
        meg.table_g4(meg.load_folder(d))


def test_g4_counters_checked_against_csv(tmp_path):
    d = make_abl(tmp_path)
    c = pd.read_csv(d / "counters.csv")
    c.loc[0, "n_actions"] += 1
    c.to_csv(d / "counters.csv", index=False)
    with pytest.raises(meg.ExtReportError, match="counters"):
        meg.load_folder(d)


# ---------------------------------------------------------------- refusals
def test_refuse_not_completed(tmp_path):
    d = make_diag(tmp_path, "m4")
    m = json.loads((d / "manifest.json").read_text())
    m["completed"] = False
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(meg.ExtReportError, match="completed"):
        meg.load_folder(d)


def test_refuse_missing_completed_key(tmp_path):
    d = make_diag(tmp_path, "m4")
    m = json.loads((d / "manifest.json").read_text())
    del m["completed"]
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(meg.ExtReportError, match="completed"):
        meg.load_folder(d)


@pytest.mark.parametrize("seeds", [[9000, 9001, 9002], [1999, 2000], []])
def test_refuse_manifest_seeds(tmp_path, seeds):
    d = make_diag(tmp_path, "m4")
    m = json.loads((d / "manifest.json").read_text())
    m["seeds"] = seeds
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(meg.ExtReportError, match="seed"):
        meg.load_folder(d)


def test_refuse_row_seeds_without_reading_outcomes(tmp_path):
    d = make_diag(tmp_path, "m4")
    df = pd.read_csv(d / "per_episode.csv")
    df.loc[0, "seed"] = 9005
    df.to_csv(d / "per_episode.csv", index=False)
    with pytest.raises(meg.ExtReportError, match="seed"):
        meg.load_folder(d)


def test_refuse_mean_mismatch(tmp_path):
    d = make_diag(tmp_path, "m4")
    df = pd.read_csv(d / "per_episode.csv")
    df.loc[df.arm == "S1", "ws"] += 0.001
    df.to_csv(d / "per_episode.csv", index=False)
    with pytest.raises(meg.ExtReportError, match="mean check"):
        meg.load_folder(d)


def test_refuse_missing_files(tmp_path):
    d = make_diag(tmp_path, "m4")
    (d / "report.json").unlink()
    with pytest.raises(meg.ExtReportError, match="missing"):
        meg.load_folder(d)


# ---------------------------------------------------------------- output
def test_generate_writes_files_and_manifest(tmp_path, folders):
    out = _gen(tmp_path, folders)
    for tid in ("T-G2", "T-G3", "T-G4"):
        for ext in ("csv", "md", "tex"):
            assert (out / "tables" / f"{tid}.{ext}").is_file()
    assert (out / "captions.md").is_file()
    man = json.loads((out / "manifest.json").read_text())
    assert man["git_commit"] and "timestamp" in man
    f = folders["m4"] / "per_episode.csv"
    key = next(k for k in man["inputs"] if k.endswith("m4/per_episode.csv"))
    assert man["inputs"][key] == hashlib.sha256(f.read_bytes()).hexdigest()
    for rel, h in man["outputs"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == h
    assert "T-G2.csv" in " ".join(man["outputs"])
    assert "diagnostic" in (out / "tables" / "T-G2.md").read_text()


def test_never_overwrite(tmp_path, folders):
    (tmp_path / "out").mkdir()
    with pytest.raises(meg.ExtReportError, match="exists"):
        _gen(tmp_path, folders)
    assert list((tmp_path / "out").iterdir()) == []


def test_failure_leaves_no_output(tmp_path, folders):
    (folders["lyap"] / "manifest.json").write_text(json.dumps({"completed": False, "seeds": SEEDS}))
    with pytest.raises(meg.ExtReportError):
        _gen(tmp_path, folders)
    assert not (tmp_path / "out").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".out")]


def test_skip_tables_without_input(tmp_path, folders, capsys):
    out = _gen(tmp_path, folders, ablation=None, oracle=None)
    err = capsys.readouterr().err
    assert "T-G4" in err and "skipped" in err and "T-G2" in err
    assert (out / "tables" / "T-G3.md").is_file()
    assert not (out / "tables" / "T-G4.md").exists() and not (out / "tables" / "T-G2.md").exists()


def test_nothing_to_build(tmp_path):
    with pytest.raises(meg.ExtReportError, match="no input"):
        meg.generate(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_main_exit_codes(tmp_path, folders):
    ok = meg.main(["--out", str(tmp_path / "o1"), "--diag-m4", str(folders["m4"]), "--diag-oracle",
                   str(folders["oracle"]), "--lyapunov", str(folders["lyap"])])
    assert ok == 0 and (tmp_path / "o1" / "tables" / "T-G3.csv").is_file()
    assert meg.main(["--out", str(tmp_path / "o1"), "--lyapunov", str(folders["lyap"])]) == 2
    assert meg.main(["--out", str(tmp_path / "o2")]) == 2
