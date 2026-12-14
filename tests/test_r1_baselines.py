"""scripts/r1_baselines.py: non-trained baseline arms of spec 20.4 (arms 1-4). Written before the code.

Seeds used here: 1000-1001 only (calibration range). Never 5000-8099, never 9000-9099 (only the refusal is tested).
No network, no client, no .env.
"""

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/e2_runs_2026-12-01"
HAVE = all((RUNS / f"{n}_v3_3_seed{i}" / "final.pt").exists() for n in ("mappo", "fast_loop") for i in range(3))


def _load():
    spec = importlib.util.spec_from_file_location("r1_baselines", ROOT / "scripts" / "r1_baselines.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rb():
    return _load()


def test_arm_list_and_names(rb):
    assert rb.ARMS == ("UB-H-prio", "M2", "MAPPO", "PD-ES-MAPPO")
    assert rb.MODES == ("nominal", "O1", "O2", "O3")
    assert len(rb.CHECKPOINTS["MAPPO"]) == 3 and len(rb.CHECKPOINTS["PD-ES-MAPPO"]) == 3
    assert all(c.endswith(f"mappo_v3_3_seed{i}") for i, c in enumerate(rb.CHECKPOINTS["MAPPO"]))
    assert all(c.endswith(f"fast_loop_v3_3_seed{i}") for i, c in enumerate(rb.CHECKPOINTS["PD-ES-MAPPO"]))
    assert rb.M2_CONFIG == (2, 3, 2)


@pytest.mark.parametrize("seed", [5000, 6050, 7000, 8099])
def test_closed_seeds_always_refused(rb, seed, tmp_path):
    rec = tmp_path / "record.json"
    rec.write_text("{}")
    with pytest.raises(ValueError, match="closed"):
        rb.check_seeds([1000, seed], allow_test=True, record=rec)


def test_fresh_test_seeds_refused_without_flag_or_record(rb, tmp_path):
    with pytest.raises(ValueError, match="9000"):
        rb.check_seeds([9000])
    with pytest.raises(ValueError, match="9000"):
        rb.check_seeds([9099], allow_test=True, record=None)
    with pytest.raises(ValueError, match="9000"):
        rb.check_seeds([9050], allow_test=True, record=tmp_path / "missing.json")
    rec = tmp_path / "record.json"
    rec.write_text("{}")
    with pytest.raises(ValueError, match="9000"):
        rb.check_seeds([9050], allow_test=False, record=rec)
    rb.check_seeds([1000, 2099])  # calibration and validation seeds are fine
    rb.check_seeds([9050], allow_test=True, record=rec, git=_fake_git())  # flag, record, tag, clean tree


def test_main_refuses_test_seeds_in_practice(rb, tmp_path):
    out = tmp_path / "out"
    rc = rb.main(["--out", str(out), "--seeds", "9000", "9001"])
    assert rc != 0 and not out.exists()
    rc = rb.main(["--out", str(out), "--seeds", "9000", "--allow-test", "--record", str(tmp_path / "none.json")])
    assert rc != 0 and not out.exists()
    rc = rb.main(["--out", str(out), "--seeds", "8000"])
    assert rc != 0 and not out.exists()


def test_out_dir_required_and_no_overwrite(rb, tmp_path):
    with pytest.raises(SystemExit):
        rb.main(["--seeds", "1000"])  # no default out dir
    d = tmp_path / "full"
    d.mkdir()
    (d / "x.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        rb.run_baselines(d, [1000], runner=lambda *a: [])
    assert (d / "x.txt").read_text() == "keep"
    e = tmp_path / "empty"
    e.mkdir()
    rb.run_baselines(e, [1000], modes=("nominal",), arms=("M2",), runner=lambda *a: [])  # empty dir is allowed


def _fake_runner(arm, mode, seeds, checkpoint):
    base = {"UB-H-prio": 0.9, "M2": 0.5, "MAPPO": 0.1, "PD-ES-MAPPO": 0.2}[arm]
    k = {None: 0, "a": 0, "b": 1, "c": 2}.get(checkpoint and checkpoint[-1], 0)
    return [{"seed": s, "ws": base + 0.01 * k, "success_E": base / 2 + 0.02 * k,
             "window_success_E": float("nan") if mode == "nominal" else base + 0.03 * k,
             "window_n_E": 0 if mode == "nominal" else 4} for s in seeds]


def test_rows_columns_and_learned_average(rb, tmp_path):
    cks = {}
    for arm, top in (("MAPPO", "x"), ("PD-ES-MAPPO", "y")):
        cks[arm] = []
        for k in "abc":  # absolute dirs: ROOT / absolute == absolute
            d = tmp_path / top / k
            d.mkdir(parents=True)
            (d / "final.pt").write_bytes(b"x")
            cks[arm].append(str(d))
    out = tmp_path / "o"
    rb.run_baselines(out, [1000, 1001], modes=("nominal", "O1"), checkpoints=cks, runner=_fake_runner)
    raw = pd.read_csv(out / "per_episode.csv")
    mean = pd.read_csv(out / "per_episode_mean.csv")
    for col in ("seed", "mode", "arm", "ws", "success_E", "window_success_E"):
        assert col in raw.columns and col in mean.columns
    assert set(mean["arm"]) == set(rb.ARMS)
    assert set(mean["mode"]) == {"nominal", "emergency_surge"}
    assert len(mean) == 4 * 2 * 2  # arms x modes x seeds, one row each
    assert len(raw) == (1 + 1 + 3 + 3) * 2 * 2
    row = mean[(mean.arm == "MAPPO") & (mean["mode"] == "emergency_surge") & (mean.seed == 1000)].iloc[0]
    assert row["ws"] == pytest.approx(0.1 + 0.01)  # mean of 0.10, 0.11, 0.12
    assert row["window_success_E"] == pytest.approx(0.1 + 0.03)
    nom = mean[(mean.arm == "MAPPO") & (mean["mode"] == "nominal")]
    assert nom["window_success_E"].isna().all()
    one = mean[(mean.arm == "M2") & (mean["mode"] == "nominal") & (mean.seed == 1001)].iloc[0]
    assert one["ws"] == pytest.approx(0.5)


def test_manifest(rb, tmp_path):
    out = tmp_path / "o"
    rb.run_baselines(out, [1000, 1001], modes=("nominal",), arms=("M2",), runner=_fake_runner)
    m = json.loads((out / "manifest.json").read_text())
    assert m["llm_client"] == "none"
    assert m["seeds"] == [1000, 1001]
    assert m["config"].endswith("configs/lin2025_v3_3.yaml")
    assert len(m["git_commit"]) == 40
    assert m["timestamp"] and m["arms"] == ["M2"] and m["modes"] == ["nominal"]
    assert m["m2_config"] == [2, 3, 2]


@pytest.mark.skipif(not HAVE, reason="e2 checkpoints absent")
def test_real_tiny_run_all_arms(rb, tmp_path):
    out = tmp_path / "real"
    rb.run_baselines(out, [1000], modes=("nominal", "O1"))
    mean = pd.read_csv(out / "per_episode_mean.csv")
    assert len(mean) == 4 * 2
    assert mean["ws"].between(0, 1).all()
    ub = mean[mean.arm == "UB-H-prio"]
    assert ub["success_E"].isna().all()  # the bound has no per-class outcomes: NaN, not estimated
    rest = mean[mean.arm != "UB-H-prio"]
    nom = mean[mean["mode"] == "nominal"]
    assert rest[rest["mode"] == "nominal"]["success_E"].between(0, 1).all()
    assert nom["window_success_E"].isna().all()
    raw = pd.read_csv(out / "per_episode.csv")
    assert (raw[raw.arm == "MAPPO"]["checkpoint"].nunique()) == 3
    assert not math.isnan(float(mean[mean.arm == "UB-H-prio"]["ws"].iloc[0]))


# ------------------------------------------------------------------------------------------- review items 1-6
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


def test_fresh_seeds_need_r1_frozen_tag_head_and_clean_tree(rb, tmp_path):
    rec = tmp_path / "record.json"
    rec.write_text("{}")
    kw = {"allow_test": True, "record": rec}
    rb.check_seeds([9050], git=_fake_git(), **kw)  # all conditions met
    with pytest.raises(ValueError, match="r1-frozen"):
        rb.check_seeds([9050], git=_fake_git(tag=None), **kw)  # tag missing
    with pytest.raises(ValueError, match="r1-frozen"):
        rb.check_seeds([9050], git=_fake_git(tag="b" * 40), **kw)  # HEAD != tag
    with pytest.raises(ValueError, match="modified"):
        rb.check_seeds([9050], git=_fake_git(dirty=" M x.py\n"), **kw)  # dirty tracked tree
    rb.check_seeds([1000], git=_fake_git(tag=None, dirty=" M x"))  # non-test seeds do not need git


def test_seeds_unique_and_ascending(rb):
    with pytest.raises(ValueError, match="duplicate"):
        rb.check_seeds([1000, 1000])
    with pytest.raises(ValueError, match="ascending"):
        rb.check_seeds([1001, 1000])
    rb.check_seeds([1000, 1001, 2000])


def test_config_single_source(rb, monkeypatch):
    rb._check_config()  # f3/e2 CONFIG equals the manifest CONFIG
    import e2_tune

    monkeypatch.setattr(e2_tune, "CONFIG", ROOT / "configs" / "other.yaml")
    with pytest.raises(RuntimeError, match="CONFIG"):
        rb._check_config()


def test_manifest_extra_fields(rb, tmp_path):
    out = tmp_path / "o"
    rb.run_baselines(out, [1000], modes=("nominal",), arms=("M2",), runner=_fake_runner)
    m = json.loads((out / "manifest.json").read_text())
    assert isinstance(m["git_dirty"], bool)
    sel = ROOT / "results/f3_reselect_2026-12-02/heuristic/selection_heuristic.json"
    import hashlib

    assert m["selection_heuristic_sha256"] == hashlib.sha256(sel.read_bytes()).hexdigest()
    assert m["allow_test"] is False and m["record"] is None


def test_manifest_records_allow_test_and_record(rb, tmp_path, monkeypatch):
    rec = tmp_path / "record.json"
    rec.write_text("{}")
    monkeypatch.setattr(rb, "check_seeds", lambda *a, **k: None)  # git state is covered above
    out = tmp_path / "o"
    rb.run_baselines(out, [1000], modes=("nominal",), arms=("M2",), allow_test=True, record=rec, runner=_fake_runner)
    m = json.loads((out / "manifest.json").read_text())
    assert m["allow_test"] is True and m["record"] == str(rec)


def test_missing_checkpoint_raises_before_any_run(rb, tmp_path):
    called = []

    def runner(*a):
        called.append(a)
        return []

    cks = {"MAPPO": [str(tmp_path / "nope")], "PD-ES-MAPPO": []}
    with pytest.raises(FileNotFoundError, match="final.pt"):
        rb.run_baselines(tmp_path / "o", [1000], modes=("nominal",), arms=("M2", "MAPPO"), checkpoints=cks,
                         runner=runner)
    assert not called and not (tmp_path / "o").exists()


def test_m2_selection_mismatch_raises(rb, tmp_path, monkeypatch):
    import f3_test

    d = tmp_path / "heuristic"
    d.mkdir()
    (d / "selection_heuristic.json").write_text(json.dumps({"choice": {"m": 1, "k": 3, "s": 2}}))
    monkeypatch.setattr(f3_test, "SEL", tmp_path)
    with pytest.raises(RuntimeError, match="not M2"):
        rb._check_m2_selection()
    (d / "selection_heuristic.json").write_text(json.dumps({"choice": {"m": 2, "k": 3, "s": 2}}))
    rb._check_m2_selection()


def test_m2_row_equals_f3_reference(rb):
    import f3_test

    got = rb.default_runner("M2", "nominal", [1000], None)
    want = f3_test.run_reference("DecOppPacedPrio", "nominal", [1000])
    assert pd.DataFrame(got).equals(pd.DataFrame(want))  # exact, NaN-aware


@pytest.mark.skipif(not HAVE, reason="e2 checkpoints absent")
def test_mappo_row_equals_direct_run_episodes(rb):
    import f3_reselect as f3r
    import f3_test

    from uavmec.control.two_timescale import SlowLoop, run_episodes

    ck = rb.CHECKPOINTS["MAPPO"][0]
    got = rb.default_runner("MAPPO", "nominal", [1000], ck)
    env = f3_test.guard_test_env(f3_test.make_env("nominal"), "nominal")
    lrn, _ = f3r.e2._learner(str(f3r._abs(ck)), env)
    want, _ = run_episodes(env, lrn, [1000], SlowLoop("none"))
    assert pd.DataFrame(got).equals(pd.DataFrame(want))  # exact, NaN-aware
