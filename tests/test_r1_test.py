"""scripts/r1_test.py: Phase 1 runner of spec 20.6 (f), arms 1-6 and X1. Written before the code.

Never runs 5000-8099 or 9000-9099 (only the refusals are tested, with a fake git and a fake record). Real runs use
seeds 1000 and 2000 only. No network, no client.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
M3 = [f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]
THR = ROOT / "results/r1_thresholds_2026-12-14/thresholds.json"
SEL = ROOT / "results/r1_select_rule_2026-12-14/selection.json"
E2 = ROOT / "results/e2_runs_2026-12-01"
HAVE = (THR.is_file() and SEL.is_file() and all((ROOT / c / "final.pt").is_file() for c in M3)
        and all((E2 / f"{n}_v3_3_seed{i}" / "final.pt").is_file() for n in ("mappo", "fast_loop") for i in range(3)))
COLS = ["arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E", "window_n_E", "violations",
        "cap_violations", "reserved_violations", "gamma_violations", "n_triggers"]
FILES = ([f"results/e2_runs_2026-12-01/{n}_v3_3_seed{i}/final.pt" for n in ("mappo", "fast_loop") for i in range(3)]
         + ["scripts/r1_baselines.py", "src/uavmec/agents/residual_m2.py", "src/uavmec/control/m4.py",
            "configs/lin2025_v3_3.yaml", "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json"])
FULL = list(range(9000, 9100))
ALL_ARMS = ["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'", "M2+M3'+M4'-Rule", "X1"]


@pytest.fixture(scope="module")
def rt():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("r1_test", ROOT / "scripts" / "r1_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_constants(rt):
    assert list(rt.ARMS) == ALL_ARMS
    assert tuple(rt.MODES) == ("nominal", "O1", "O2", "O3")
    assert list(rt.COLUMNS) == COLS
    assert list(rt.M3_RUNS) == M3


# ------------------------------------------------------------------------------------------------------ guard
def _fake_git(head="a" * 40, tag="a" * 40, dirty=""):
    def git(args):
        if args[:2] == ["rev-parse", "HEAD"]:
            return head + "\n"
        if args[0] == "rev-parse" and args[1].startswith("r1-frozen"):
            if tag is None:
                raise RuntimeError("no tag")
            return tag + "\n"
        if args[0] == "status":
            return dirty
        raise AssertionError(args)

    return git


def _record(tmp_path, files, script, ck_files):
    fsha = {}
    for rel in FILES:
        f = Path(ck_files[M3[0]]).parents[3] / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rel.encode())
        fsha[rel] = _sha(f)
    rec = {"files_sha256": fsha, "script_sha256": _sha(script), "thresholds_sha256": _sha(files["thr"]),
           "selection_sha256": _sha(files["sel"]), "checkpoints_sha256": {c: _sha(p) for c, p in ck_files.items()}}
    p = tmp_path / "record.json"
    p.write_text(json.dumps(rec))
    return p, rec


def _fake_world(tmp_path):
    """A fake root with thresholds, selection and three final.pt, a fake script and a matching record."""
    root = tmp_path / "root"
    ck = {}
    for c in M3:
        (root / c).mkdir(parents=True)
        (root / c / "final.pt").write_bytes(c.encode())
        ck[c] = root / c / "final.pt"
    thr, sel, script = tmp_path / "thr.json", tmp_path / "sel.json", tmp_path / "script.py"
    thr.write_text('{"a": 1}')
    sel.write_text(json.dumps({"selected_config_index": 9, "selected_gamma_r_ttl": [2.0, 0, 5]}))
    script.write_text("# fake")
    rec, doc = _record(tmp_path, {"thr": thr, "sel": sel}, script, ck)
    return {"root": root, "thr": thr, "sel": sel, "script": script, "rec": rec, "doc": doc, "ck": ck}


def test_seed_ranges_without_final_test(rt):
    rt.check_seeds([1000, 1001])
    rt.check_seeds([2000, 2099])
    for bad in ([999], [1100], [3000], [9000], [5000], [8099], [1001, 1000], [1000, 1000], []):
        with pytest.raises(ValueError):
            rt.check_seeds(bad)


def test_closed_seeds_always_refused(rt, tmp_path):
    w = _fake_world(tmp_path)
    for s in (5000, 6050, 8099):
        with pytest.raises(ValueError, match="closed"):
            rt.check_seeds([s], final_test=True, frozen=w["rec"], git=_fake_git())
        with pytest.raises(ValueError, match="closed"):
            rt.check_seeds([s, 9000], final_test=True, frozen=w["rec"], git=_fake_git())


def test_final_test_conditions(rt, tmp_path):
    w = _fake_world(tmp_path)
    kw = {"final_test": True, "frozen": w["rec"]}
    rt.check_seeds(FULL, git=_fake_git(), **kw)
    with pytest.raises(ValueError, match="final-test"):
        rt.check_seeds([9000], git=_fake_git())  # no flag
    with pytest.raises(ValueError, match="frozen"):
        rt.check_seeds([9000], final_test=True, frozen=None, git=_fake_git())
    with pytest.raises(ValueError, match="frozen"):
        rt.check_seeds([9000], final_test=True, frozen=tmp_path / "nope.json", git=_fake_git())
    with pytest.raises(ValueError, match="r1-frozen"):
        rt.check_seeds([9000], git=_fake_git(tag=None), **kw)
    with pytest.raises(ValueError, match="r1-frozen"):
        rt.check_seeds([9000], git=_fake_git(tag="b" * 40), **kw)
    with pytest.raises(ValueError, match="modified"):
        rt.check_seeds([9000], git=_fake_git(dirty=" M x.py\n"), **kw)
    with pytest.raises(ValueError):  # final test opens 9000-9099 only
        rt.check_seeds([1000], git=_fake_git(), **kw)
    with pytest.raises(ValueError):
        rt.check_seeds([9000, 9100], git=_fake_git(), **kw)
    for part in ([9000], [9000, 9099], FULL[:-1], FULL[1:], FULL[:50]):  # exactly 9000..9099 (spec 20.3)
        with pytest.raises(ValueError, match="9000"):
            rt.check_seeds(part, git=_fake_git(), **kw)


def _kw(w):
    return {"thresholds": w["thr"], "selection": w["sel"], "root": w["root"], "script": w["script"], "runs": M3}


def test_verify_record_ok(rt, tmp_path):
    w = _fake_world(tmp_path)
    rt.verify_record(w["rec"], **_kw(w))


def test_verify_record_mismatches(rt, tmp_path):
    for field in ("script_sha256", "thresholds_sha256", "selection_sha256", "checkpoint", "missing_key", "bad_json"):
        w = _fake_world(tmp_path / field)
        doc = json.loads(json.dumps(w["doc"]))
        if field == "checkpoint":
            doc["checkpoints_sha256"][M3[1]] = "0" * 64
        elif field == "missing_key":
            del doc["checkpoints_sha256"][M3[2]]
        elif field != "bad_json":
            doc[field] = "0" * 64
        w["rec"].write_text("not json" if field == "bad_json" else json.dumps(doc))
        with pytest.raises(ValueError):
            rt.verify_record(w["rec"], **_kw(w))


def test_changed_file_after_record_is_refused(rt, tmp_path):
    for name in ("thr", "sel", "script"):
        w = _fake_world(tmp_path / name)
        w[name].write_text(w[name].read_text() + " ")
        with pytest.raises(ValueError):
            rt.verify_record(w["rec"], **_kw(w))
    w = _fake_world(tmp_path / "ck")
    w["ck"][M3[0]].write_bytes(b"changed")
    with pytest.raises(ValueError):
        rt.verify_record(w["rec"], **_kw(w))


def test_frozen_files_list(rt):
    assert list(rt.FROZEN_FILES) == FILES
    assert list(rt.MANIFEST_FILES) == FILES + ["scripts/f3_test.py", "scripts/r1_analyse.py"]


def test_files_sha256_checked(rt, tmp_path):
    for i, rel in enumerate(FILES):
        for mode in ("mismatch", "missing_key", "file_absent"):
            w = _fake_world(tmp_path / f"{i}{mode}")
            doc = json.loads(w["rec"].read_text())
            if mode == "mismatch":
                (w["root"] / rel).write_bytes(b"changed")
            elif mode == "missing_key":
                del doc["files_sha256"][rel]
                w["rec"].write_text(json.dumps(doc))
            else:
                (w["root"] / rel).unlink()
            with pytest.raises(ValueError, match="files_sha256"):
                rt.verify_record(w["rec"], **_kw(w))
    w = _fake_world(tmp_path / "nodict")
    doc = json.loads(w["rec"].read_text())
    del doc["files_sha256"]
    w["rec"].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="files_sha256"):
        rt.verify_record(w["rec"], **_kw(w))


def _boom(*a, **k):
    raise AssertionError("runner must not be called")


def test_final_test_fails_before_any_run(rt, tmp_path):
    w = _fake_world(tmp_path)
    w["thr"].write_text("changed")
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        rt.run_test(out, [9000], modes=["nominal"], arms=["M2"], final_test=True, frozen=w["rec"], runner=_boom,
                    git=_fake_git(), **_kw(w))
    assert not out.exists()
    with pytest.raises(ValueError, match="r1-frozen"):
        rt.run_test(out, [9000], modes=["nominal"], arms=["M2"], final_test=True, frozen=w["rec"], runner=_boom,
                    git=_fake_git(tag=None), **_kw(w))
    assert not out.exists()
    with pytest.raises(ValueError, match="closed"):
        rt.run_test(out, [5000], modes=["nominal"], arms=["M2"], runner=_boom, git=_fake_git(), **_kw(w))


# ------------------------------------------------------------------------------------------------------ plan, rows
def test_preflight_ok(rt):
    if not HAVE:
        pytest.skip("real files absent")
    rt.preflight(THR, SEL, ROOT)


def test_preflight_failures(rt, tmp_path, monkeypatch):
    if not HAVE:
        pytest.skip("real files absent")
    with pytest.raises((FileNotFoundError, ValueError), match="final.pt"):
        rt.preflight(THR, SEL, tmp_path)  # no checkpoints under this root
    doc = json.loads(THR.read_text())
    del doc["checkpoints"]["X1"]
    bad = tmp_path / "thr_nox1.json"
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        rt.preflight(bad, SEL, ROOT)
    doc = json.loads(THR.read_text())
    del doc["checkpoints"][M3[1]]
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        rt.preflight(bad, SEL, ROOT)
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"selected_config_index": 3, "selected_gamma_r_ttl": [2.0, 0, 5]}))
    with pytest.raises(ValueError):
        rt.preflight(THR, sel, ROOT)
    monkeypatch.setattr(rt.rb, "_check_m2_selection", lambda: (_ for _ in ()).throw(RuntimeError("m2 sel")))
    with pytest.raises(RuntimeError, match="m2 sel"):
        rt.preflight(THR, SEL, ROOT)
    monkeypatch.undo()
    monkeypatch.setattr(rt.rb, "_check_config", lambda: (_ for _ in ()).throw(RuntimeError("cfg")))
    with pytest.raises(RuntimeError, match="cfg"):
        rt.preflight(THR, SEL, ROOT)


def test_default_runner_preflight_writes_nothing(rt, tmp_path):
    w = _fake_world(tmp_path)  # fake thresholds and no baseline checkpoints: preflight must refuse
    out = tmp_path / "out"
    with pytest.raises((FileNotFoundError, ValueError)):
        rt.run_test(out, [1000], modes=["nominal"], arms=["M2"], git=_fake_git(), **_kw(w))
    assert not out.exists()


def test_plan(rt):
    jobs = rt.plan(["UB-H-prio", "M2", "MAPPO", "M2+M3'", "X1"], ["nominal", "O1"])
    assert ("UB-H-prio", "nominal", "-") in jobs and ("M2", "O1", "-") in jobs and ("X1", "O1", "-") in jobs
    assert [j for j in jobs if j[0] == "M2+M3'" and j[1] == "O1"] == [("M2+M3'", "O1", c) for c in M3]
    assert len([j for j in jobs if j[0] == "MAPPO"]) == 6
    assert len(jobs) == 2 * (1 + 1 + 3 + 3 + 1)
    assert len(rt.plan(ALL_ARMS, list(rt.MODES))) == 4 * (1 + 1 + 3 + 3 + 3 + 3 + 1)


def test_row_normalisation(rt):
    r = rt.normalise({"seed": 1000, "ws": 0.4}, "UB-H-prio", "nominal", "-")
    assert list(r) == COLS
    assert r["checkpoint"] == "-" and r["n_triggers"] == 0
    assert all(math.isnan(r[c]) for c in ("success_E", "window_success_E", "window_n_E", "violations",
                                          "cap_violations", "reserved_violations", "gamma_violations"))
    full = {"seed": 1, "ws": 0.5, "success_E": 0.6, "window_success_E": 0.7, "window_n_E": 3, "violations": 2,
            "cap_violations": 1, "reserved_violations": 1, "gamma_violations": 0, "n_triggers": 4, "extra": 9}
    r = rt.normalise(full, "X1", "O2", "-")
    assert r["n_triggers"] == 4 and r["violations"] == 2 and "extra" not in r and r["mode"] == "O2"


def _fake_runner(calls=None, fail_on=None):
    def run(arm, mode, seeds, ck):
        if calls is not None:
            calls.append((arm, mode, ck))
        if fail_on == (arm, mode):
            raise RuntimeError("boom")
        return [{"seed": s, "ws": 0.5, "success_E": 0.4} for s in seeds]

    return run


def test_run_test_writes_files(rt, tmp_path, capsys):
    w = _fake_world(tmp_path)
    out = tmp_path / "out"
    calls = []
    res = rt.run_test(out, [1000, 1001], modes=["nominal", "O1"], arms=["UB-H-prio", "M2+M3'"], runner=_fake_runner(calls),
                      git=_fake_git(dirty=" M a\n"), **_kw(w))
    assert res["completed"] is True
    df = pd.read_csv(out / "per_episode.csv")
    assert list(df.columns) == COLS
    assert len(df) == 2 * (1 + 3) * 2 and set(df["mode"]) == {"nominal", "O1"}
    assert set(df[df.arm == "M2+M3'"].checkpoint) == set(M3) and set(df[df.arm == "UB-H-prio"].checkpoint) == {"-"}
    m = json.loads((out / "manifest.json").read_text())
    assert m["completed"] is True and m["llm_client"] == "none" and m["seeds"] == [1000, 1001]
    assert m["git_dirty"] is True and m["modes"] == ["nominal", "O1"] and m["arms"] == ["UB-H-prio", "M2+M3'"]
    for k in ("git_commit", "git_status_porcelain", "versions", "timestamp", "record_sha256", "final_test",
              "thresholds_sha256", "selection_sha256", "script_sha256"):
        assert k in m
    assert m["record_sha256"] is None and m["final_test"] is False
    assert m["selected_config_index"] == 9 and m["selected_gamma_r_ttl"] == [2.0, 0, 5]
    assert m["m2_config"] == [2, 3, 2] and m["n_rows"] == 16
    for k in ("config", "config_sha256", "heuristic_selection_sha256"):
        assert k in m
    assert set(m["files_sha256"]) == set(rt.MANIFEST_FILES)


def test_out_never_overwritten(rt, tmp_path):
    w = _fake_world(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        rt.run_test(out, [1000], modes=["nominal"], arms=["M2"], runner=_boom, git=_fake_git(), **_kw(w))


def test_crash_leaves_completed_false(rt, tmp_path):
    w = _fake_world(tmp_path)
    out = tmp_path / "out"
    res = rt.run_test(out, [1000], modes=["nominal", "O1"], arms=["M2", "X1"], runner=_fake_runner(fail_on=("X1", "O1")),
                      git=_fake_git(), **_kw(w))
    assert res["completed"] is False
    m = json.loads((out / "manifest.json").read_text())
    assert m["completed"] is False and "n_rows" in m and m["n_rows"] is None
    assert not (out / "per_episode.csv").exists()


def test_main_prints_one_json_line(rt, tmp_path, capsys, monkeypatch):
    w = _fake_world(tmp_path)
    monkeypatch.setattr(rt, "default_runner_factory", lambda *a, **k: _fake_runner())
    monkeypatch.setattr(rt, "preflight", lambda *a, **k: 9)
    monkeypatch.setattr(rt, "_git", _fake_git())
    monkeypatch.setattr(rt, "ROOT", w["root"])
    out = tmp_path / "out"
    code = rt.main(["--out", str(out), "--seeds", "1000", "--modes", "nominal", "--arms", "M2",
                    "--thresholds", str(w["thr"]), "--selection", str(w["sel"])])
    assert code == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert json.loads(lines[-1]) == {"completed": True}


def test_selection_loader(rt, tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"selected_config_index": 9, "selected_gamma_r_ttl": [2.0, 0, 5]}))
    assert rt.load_selection(p) == 9
    p.write_text(json.dumps({"selected_config_index": 9, "selected_gamma_r_ttl": [1.25, 0, 3]}))
    with pytest.raises(ValueError):
        rt.load_selection(p)
    p.write_text(json.dumps({"selected_config_index": 12, "selected_gamma_r_ttl": [2.0, 0, 5]}))
    with pytest.raises(ValueError):
        rt.load_selection(p)


# ------------------------------------------------------------------------------------------------------ real runs
@pytest.mark.skipif(not HAVE, reason="checkpoints, thresholds or selection absent")
def test_real_smoke_all_arms(rt, tmp_path):
    out = tmp_path / "smoke"
    res = rt.run_test(out, [1000], modes=["nominal", "O1"], arms=ALL_ARMS)
    assert res["completed"] is True
    df = pd.read_csv(out / "per_episode.csv")
    assert list(df.columns) == COLS and len(df) == 2 * (1 + 1 + 3 + 3 + 3 + 3 + 1)
    assert set(df.arm) == set(ALL_ARMS)
    assert df.ws.between(0, 1).all()
    ub = df[df.arm == "UB-H-prio"]
    assert ub.success_E.isna().all()
    nom = df[df["mode"] == "nominal"]
    assert nom.window_success_E.isna().all()
    o1 = df[(df["mode"] == "O1") & (df.arm != "UB-H-prio")]
    assert (o1.window_n_E > 0).all()
    new = df[df.arm.isin(["M2+M3'", "M2+M3'+M4'-Rule", "X1"])]
    assert (new[["violations", "cap_violations", "reserved_violations", "gamma_violations"]] == 0).all().all()
    assert (df[df.arm.isin(["UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO", "M2+M3'"])].n_triggers == 0).all()
    m = json.loads((out / "manifest.json").read_text())
    assert m["completed"] is True


@pytest.mark.skipif(not HAVE, reason="checkpoints, thresholds or selection absent")
def test_arm5_and_arm6_equal_select_rule_evaluator(rt, tmp_path):
    import r1_select_rule as sr

    ck = M3[0]
    out = tmp_path / "eq"
    rt.run_test(out, [2000], modes=["nominal"], arms=["M2+M3'", "M2+M3'+M4'-Rule"])
    df = pd.read_csv(out / "per_episode.csv")
    from uavmec.control import m4

    a5 = sr.default_evaluator("arm5", -1, ck, [2000], None)[0]
    a6 = sr.default_evaluator("arm6", 9, ck, [2000], m4.trigger_from_thresholds(THR, ck))[0]
    for arm, ref in (("M2+M3'", a5), ("M2+M3'+M4'-Rule", a6)):
        r = df[(df.arm == arm) & (df.checkpoint == ck)].iloc[0]
        for c in ("ws", "success_E", "violations", "cap_violations", "reserved_violations", "gamma_violations",
                  "n_triggers"):
            assert r[c] == ref[c], (arm, c)
