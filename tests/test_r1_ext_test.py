"""One run on 9000-9099 for S-G1 and S-G3 (spec 20.10): scripts/r1_ext_test.py. Written before the code.

No test seed is run. Synthetic rows, fake git, fake runners, tmp directories. The only real simulation is a two-episode
smoke on seeds 1000-1001 with a tiny synthetic MAPPO-GRU checkpoint (no success value is looked at)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
TEST = list(range(9000, 9100))
COLS = ["arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E", "window_n_E", "violations",
        "cap_violations", "reserved_violations", "gamma_violations", "n_triggers"]


@pytest.fixture(scope="module")
def x():
    spec = importlib.util.spec_from_file_location("r1_ext_test", ROOT / "scripts" / "r1_ext_test.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r1_ext_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_git(head="abc", tag="abc", dirty=""):
    def git(args):
        if args[0] == "status":
            return dirty
        ref = args[1]
        if ref == "HEAD":
            return head + "\n"
        if tag is None:
            raise RuntimeError("no tag")
        return tag + "\n"

    return git


# ------------------------------------------------------------------------------------------------ constants
def test_arm_list_and_plan(x):
    assert x.ARMS == ("DecOppPaced", "Lyapunov", "MAPPO-GRU", "PD-ES-MAPPO-GRU")
    assert x.MODES == ("nominal", "O1", "O2", "O3")
    assert x.TEST_SEEDS == TEST
    assert x.TAG == "r1-ext-frozen"
    jobs = x.plan(x.ARMS, x.MODES)
    assert len(jobs) == 4 * (1 + 1 + 3 + 3)  # 32
    assert [j for j in jobs if j[0] == "MAPPO-GRU" and j[1] == "nominal"] == [
        ("MAPPO-GRU", "nominal", f"results/r1_ext_train_2026-12-15/mappo_gru_seed{i}") for i in range(3)]
    assert [j[2] for j in jobs if j[0] == "PD-ES-MAPPO-GRU" and j[1] == "O3"] == [
        f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
    assert {j[2] for j in jobs if j[0] in ("DecOppPaced", "Lyapunov")} == {"-"}
    assert x.MARKER.is_absolute() and "results" in x.MARKER.parts  # outside any output folder


# ------------------------------------------------------------------------------------------------ seeds and git guards
def test_smoke_seeds(x):
    x.check_seeds([1000, 1001], False, fake_git())
    x.check_seeds([2000, 2099], False, fake_git(tag=None))
    for bad in ([9000], [5000], [8050], [3000], [999], [2001, 2000], [2000, 2000], [], [1099, 2000, 9000]):
        with pytest.raises(ValueError):
            x.check_seeds(bad, False, fake_git())


def test_final_seeds_and_git(x):
    x.check_seeds(TEST, True, fake_git())
    for bad in (TEST[:-1], TEST[1:], [2000], [*TEST, 9100], list(reversed(TEST)), [5000, *TEST[1:]]):
        with pytest.raises(ValueError):
            x.check_seeds(bad, True, fake_git())
    with pytest.raises(ValueError, match="tag"):
        x.check_seeds(TEST, True, fake_git(tag=None))
    with pytest.raises(ValueError, match="HEAD"):
        x.check_seeds(TEST, True, fake_git(head="abc", tag="def"))
    with pytest.raises(ValueError, match="modified"):
        x.check_seeds(TEST, True, fake_git(dirty=" M src/x.py\n"))


def test_5000_8099_always_refused(x):
    for s in (5000, 6000, 8099):
        for ft in (False, True):
            with pytest.raises(ValueError):
                x.check_seeds([s], ft, fake_git())


# ------------------------------------------------------------------------------------------------ V selection
def test_read_v(x, tmp_path):
    for i, body in enumerate(({"V": 0.03}, {"selected_V": 0.03}, {"choice": {"V": 0.03}})):
        p = tmp_path / f"s{i}.json"
        p.write_text(json.dumps(body))
        assert x.read_v(p) == 0.03
    for body in ({"V": 0.05}, {"foo": 1}, {"V": "0.03"}, [1]):
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(body))
        with pytest.raises(ValueError):
            x.read_v(p)


# ------------------------------------------------------------------------------------------------ record
@pytest.fixture
def world(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for n in ("a.txt", "b.txt"):
        (root / n).write_text(n)
    (root / "sel.json").write_text(json.dumps({"V": 0.03}))
    return root, ["a.txt", "b.txt"]


def test_record_roundtrip_and_mismatches(x, world, tmp_path):
    root, files = world
    out = tmp_path / "rec" / "frozen.json"
    rec = x.build_record(out, root / "sel.json", fake_git(), root=root, files=files)
    assert rec["V"] == 0.03 and rec["git_commit"] == "abc"
    assert rec["arms"] == list(x.ARMS) and rec["modes"] == list(x.MODES) and rec["test_seeds"] == [9000, 9099]
    assert set(rec["files_sha256"]) == set(files)
    assert rec["v_selection_sha256"]
    x.verify_record(out, fake_git(), root=root, files=files)
    with pytest.raises(FileExistsError):
        x.build_record(out, root / "sel.json", fake_git(), root=root, files=files)
    with pytest.raises(ValueError, match="modified"):
        x.build_record(tmp_path / "r2.json", root / "sel.json", fake_git(dirty=" M f"), root=root, files=files)
    with pytest.raises(ValueError, match="git_commit"):  # other commit
        x.verify_record(out, fake_git(head="zzz"), root=root, files=files)
    (root / "b.txt").write_text("changed")
    with pytest.raises(ValueError, match="b.txt"):
        x.verify_record(out, fake_git(), root=root, files=files)
    (root / "b.txt").write_text("b.txt")
    (root / "sel.json").write_text(json.dumps({"V": 0.1}))  # V changed after the freeze
    with pytest.raises(ValueError):
        x.verify_record(out, fake_git(), root=root, files=files)


def test_record_missing_file_and_tampered_fields(x, world, tmp_path):
    root, files = world
    out = tmp_path / "frozen.json"
    x.build_record(out, root / "sel.json", fake_git(), root=root, files=files)
    rec = json.loads(out.read_text())
    for key, val in (("arms", ["DecOppPaced"]), ("modes", ["nominal"]), ("test_seeds", [9000, 9050]), ("V", 0.3)):
        bad = tmp_path / f"bad_{key}.json"
        bad.write_text(json.dumps({**rec, key: val}))
        with pytest.raises(ValueError):
            x.verify_record(bad, fake_git(), root=root, files=files)
    (root / "a.txt").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        x.verify_record(out, fake_git(), root=root, files=files)


def test_default_file_list_has_required_inputs(x):
    f = set(x.FILES)
    for i in range(3):
        assert f"results/r1_ext_train_2026-12-15/mappo_gru_seed{i}/final.pt" in f
        assert f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}/final.pt" in f
        assert f"results/r1_m3_train_2026-12-14/seed{i}/final.pt" in f
    for p in ("results/r1_ext_lyapunov_2026-12-15/per_episode.csv", "results/r1_ext_lyapunov_2026-12-15/selection.json",
              *(f"results/f2_eval_2026-12-02/eval_fast_loop_gru_seed{i}.json" for i in range(3)),
              "scripts/r1_ext_test.py", "configs/lin2025_v3_3.yaml", "results/r1_test_phase1_2026-12-14/per_episode.csv",
              "results/r1_supp_compare_2026-12-15/per_episode.csv", "src/uavmec/baselines/lyapunov.py",
              "src/uavmec/agents/mappo_gru.py", "scripts/r1_analyse.py"):
        assert p in f


# ------------------------------------------------------------------------------------------------ check
def _stored(path, seeds=range(2000, 2012)):
    rows = []
    for mode in ("nominal", "O1", "O2", "O3"):
        for s in seeds:
            for arm, cks in (("M2", ["-"]), ("DecOppPaced", ["-"]), ("M2+M3'", ["c0", "c1", "c2"])):
                for ck in cks:
                    rows.append([arm, mode, ck, s, 0.5 + s * 1e-4, 0.3, np.nan if mode == "nominal" else 0.2,
                                 0 if mode == "nominal" else 4, 0, np.nan, 0, np.nan, 0])
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return pd.read_csv(path)


def _runner_from(df, mutate=None):
    def run(arm, mode, seeds, ck):
        sub = df[(df["arm"] == arm) & (df["mode"] == mode) & (df["checkpoint"] == ck) & df["seed"].isin(seeds)]
        out = []
        for _, r in sub.iterrows():
            d = {c: r[c] for c in COLS[4:]}
            d["seed"] = int(r["seed"])
            if mutate:
                d = mutate(arm, mode, d)
            out.append(d)
        return out

    return run


def _frozen(x, world, tmp_path):
    root, files = world
    out = tmp_path / "frozen.json"
    x.build_record(out, root / "sel.json", fake_git(), root=root, files=files)
    return out, root, files


def test_check_passes_and_writes_file(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    res = x.run_check(fz, fake_git(), root=root, files=files, runner=_runner_from(df), stored=tmp_path / "stored.csv",
                      m3_checkpoints=("c0", "c1", "c2"), references=[])
    assert res["passed"] and res["n_rows"] == 4 * 10 * (1 + 3)
    cp = x.check_path(fz)
    assert cp.is_file() and cp.parent == fz.parent
    x.check_passed(fz, fake_git(), root=root, files=files)


def test_check_stops_on_any_mismatch(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")

    def mut(arm, mode, d):
        if arm == "M2+M3'" and mode == "O2" and d["seed"] == 2007:
            d["ws"] = d["ws"] + 1e-12
        return d

    with pytest.raises(ValueError, match="mismatch"):
        x.run_check(fz, fake_git(), root=root, files=files, runner=_runner_from(df, mut),
                    stored=tmp_path / "stored.csv", m3_checkpoints=("c0", "c1", "c2"), references=[])
    assert not x.check_path(fz).exists()
    with pytest.raises(ValueError):
        x.check_passed(fz, fake_git(), root=root, files=files)


def test_check_missing_rows_is_mismatch(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    base = _runner_from(df)

    def short(arm, mode, seeds, ck):
        return base(arm, mode, seeds, ck)[:-1]

    with pytest.raises(ValueError, match="mismatch"):
        x.run_check(fz, fake_git(), root=root, files=files, runner=short, stored=tmp_path / "stored.csv",
                    m3_checkpoints=("c0", "c1", "c2"), references=[])


def test_check_nan_equal_and_only_2000_2009(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    seen = []
    base = _runner_from(df)

    def spy(arm, mode, seeds, ck):
        seen.append((arm, tuple(seeds)))
        return base(arm, mode, seeds, ck)

    x.run_check(fz, fake_git(), root=root, files=files, runner=spy, stored=tmp_path / "stored.csv",
                m3_checkpoints=("c0", "c1", "c2"), references=[])
    assert {s for _a, s in seen} == {tuple(range(2000, 2010))}
    assert {a for a, _s in seen} == {"M2", "M2+M3'"}  # DecOppPaced is not part of the exact reproduction


def test_check_refuses_changed_record(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    (root / "a.txt").write_text("changed")
    df = _stored(tmp_path / "stored.csv")
    with pytest.raises(ValueError):
        x.run_check(fz, fake_git(), root=root, files=files, runner=_runner_from(df), stored=tmp_path / "stored.csv",
                    m3_checkpoints=("c0", "c1", "c2"), references=[])


def test_check_file_bound_to_record_and_commit(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    x.run_check(fz, fake_git(), root=root, files=files, runner=_runner_from(df), stored=tmp_path / "stored.csv",
                m3_checkpoints=("c0", "c1", "c2"), references=[])
    cp = x.check_path(fz)
    d = json.loads(cp.read_text())
    cp.write_text(json.dumps({**d, "frozen_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="record"):
        x.check_passed(fz, fake_git(), root=root, files=files)
    cp.write_text(json.dumps({**d, "passed": False}))
    with pytest.raises(ValueError):
        x.check_passed(fz, fake_git(), root=root, files=files)
    cp.write_text(json.dumps(d))
    x.check_passed(fz, fake_git(), root=root, files=files)


# ------------------------------------------------------------------------------------------------ run
def fake_rows(arm, mode, seeds, ck):
    return [{"seed": int(s), "ws": 0.5, "success_E": 0.3, "window_success_E": float("nan"), "window_n_E": 0,
             "violations": 0} for s in seeds]


@pytest.fixture
def ready(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    x.run_check(fz, fake_git(), root=root, files=files, runner=_runner_from(df), stored=tmp_path / "stored.csv",
                m3_checkpoints=("c0", "c1", "c2"), references=[])
    return {"fz": fz, "root": root, "files": files, "marker": tmp_path / "marker" / "OPENED.json",
            "out": tmp_path / "out"}


def go(x, r, **kw):
    a = {"out": r["out"], "seeds": TEST, "final_test": True, "frozen": r["fz"], "runner": fake_rows, "git": fake_git(),
         "root": r["root"], "files": r["files"], "marker": r["marker"]}
    a.update(kw)
    return x.run(**a)


def test_final_run_ok_writes_marker_first_and_rows_per_job(x, ready):
    calls = []

    def runner(arm, mode, seeds, ck):
        if list(seeds) != TEST:  # the pre-marker probe on seed 1000 is not an episode of the test run
            return fake_rows(arm, mode, seeds, ck)
        calls.append((ready["marker"].is_file(), (ready["out"] / "per_episode.csv").is_file()
                      and len(pd.read_csv(ready["out"] / "per_episode.csv"))))
        return fake_rows(arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    assert res["completed"]
    assert len(calls) == 32 and all(m for m, _n in calls)  # marker exists before the first episode
    assert calls[0][1] is False  # nothing saved yet at the first job
    assert [n for _m, n in calls[1:4]] == [100, 200, 300]  # rows are saved after every finished job
    df = pd.read_csv(ready["out"] / "per_episode.csv")
    assert len(df) == 3200 and list(df.columns) == COLS
    assert set(df["arm"]) == set(x.ARMS) and set(df["mode"]) == set(x.MODES)
    assert sorted(df["seed"].unique()) == TEST
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["completed"] and man["final_test"] and man["V"] == 0.03 and man["llm_client"] == "none"
    assert man["arms"] == list(x.ARMS) and man["seeds"] == [9000, 9099] and man["n_rows"] == 3200
    assert man["record_sha256"] and man["git_commit"] == "abc"
    mk = json.loads(ready["marker"].read_text())
    assert mk["git_commit"] == "abc" and mk["out"] == str(ready["out"])
    assert not ready["marker"].is_relative_to(ready["out"])


def test_marker_makes_second_run_impossible(x, ready, tmp_path):
    go(x, ready)
    with pytest.raises(FileExistsError, match="marker|opened"):
        go(x, ready, out=tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_each_guard_refuses_before_marker(x, ready, tmp_path):
    cases = [
        {"seeds": TEST[:-1]}, {"seeds": [2000]}, {"git": fake_git(tag=None)}, {"git": fake_git(dirty=" M f")},
        {"git": fake_git(head="abc", tag="def")}, {"modes": ("nominal",)}, {"arms": ("Lyapunov",)},
        {"frozen": None},
    ]
    for kw in cases:
        with pytest.raises(ValueError):
            go(x, ready, **kw)
        assert not ready["marker"].exists() and not ready["out"].exists(), kw


def test_record_mismatch_refuses_before_marker(x, ready):
    (ready["root"] / "a.txt").write_text("changed after freeze")
    with pytest.raises(ValueError):
        go(x, ready)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_missing_or_stale_check_refuses(x, ready):
    x.check_path(ready["fz"]).unlink()
    with pytest.raises(ValueError):
        go(x, ready)
    assert not ready["marker"].exists()


def test_existing_output_dir_refuses_without_marker(x, ready):
    ready["out"].mkdir()
    with pytest.raises(FileExistsError):
        go(x, ready)
    assert not ready["marker"].exists()


def test_existing_marker_refuses_and_is_untouched(x, ready):
    ready["marker"].parent.mkdir(parents=True)
    ready["marker"].write_text('{"old": true}')
    with pytest.raises(FileExistsError):
        go(x, ready)
    assert json.loads(ready["marker"].read_text()) == {"old": True} and not ready["out"].exists()


def test_crash_after_marker_voids_the_run(x, ready, tmp_path):
    n = {"i": 0}

    def runner(arm, mode, seeds, ck):
        if list(seeds) != TEST:
            return fake_rows(arm, mode, seeds, ck)
        n["i"] += 1
        if n["i"] == 4:
            raise RuntimeError("boom")
        return fake_rows(arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    assert res["completed"] is False
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["completed"] is False and man["voided"] is True
    assert "boom" in (ready["out"] / "errors.txt").read_text()
    assert len(pd.read_csv(ready["out"] / "per_episode.csv")) == 300  # finished jobs are kept
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and "boom" in mk["error"]
    with pytest.raises(FileExistsError):  # the opening is used up
        go(x, ready, out=tmp_path / "again")


def test_smoke_run_needs_no_marker_or_record(x, tmp_path):
    out = tmp_path / "smoke"
    res = x.run(out=out, seeds=[1000, 1001], final_test=False, frozen=None, runner=fake_rows, git=fake_git(tag=None),
                v=0.03, marker=tmp_path / "m.json")
    assert res["completed"] and not (tmp_path / "m.json").exists()
    man = json.loads((out / "manifest.json").read_text())
    assert man["final_test"] is False and "smoke" in man["label"]
    with pytest.raises(ValueError):
        x.run(out=tmp_path / "s2", seeds=[9000], final_test=False, runner=fake_rows, git=fake_git(), v=0.03,
              marker=tmp_path / "m.json")
    with pytest.raises(ValueError):
        x.run(out=tmp_path / "s3", seeds=[1000], final_test=False, runner=fake_rows, git=fake_git(), v=0.07,
              marker=tmp_path / "m.json")


# ------------------------------------------------------------------------------------------------ analysis
M3 = "M2+M3'"


def synth(per_arm_shift, seeds=TEST, n_ck=3, rng_seed=0):
    """Phase 1 rows (M2+M3') and run rows; arm differences set by per_arm_shift {arm: shift of M2+M3' minus arm}."""
    rng = np.random.default_rng(rng_seed)
    base = {(m, s): rng.uniform(0.4, 0.6) for m in ("nominal", "O1", "O2", "O3") for s in seeds}
    nwin = {(m, s): 0 if m == "nominal" else 4 for m in ("nominal", "O1", "O2", "O3") for s in seeds}
    p1, run = [], []
    for (m, s), b in base.items():
        for i in range(3):
            p1.append([M3, m, f"ck{i}", s, b, b, np.nan if m == "nominal" else b, nwin[(m, s)], 0, 0, 0, 0, 0])
        for arm, sh in per_arm_shift.items():
            cks = ["-"] if arm in ("DecOppPaced", "Lyapunov") else [f"{arm}{i}" for i in range(n_ck)]
            for ck in cks:
                v = b - sh
                run.append([arm, m, ck, s, v, v, np.nan if m == "nominal" else v, nwin[(m, s)], 0, np.nan, 0, np.nan, 0])
    return pd.DataFrame(p1, columns=COLS), pd.DataFrame(run, columns=COLS)


def write_marker(path, out, rec="r" * 8, **kw):
    Path(path).write_text(json.dumps({"completed": True, "voided": False, "out": str(out), "record_sha256": rec, **kw}))


def make_run_dir(x, tmp_path, run_df, completed=True, final=True):
    d = tmp_path / "run"
    d.mkdir()
    run_df.to_csv(d / "per_episode.csv", index=False)
    (d / "manifest.json").write_text(json.dumps({"completed": completed, "voided": False, "final_test": final,
                                                 "V": 0.03, "arms": list(x.ARMS), "git_commit": "abc",
                                                 "record_sha256": "r" * 8}))
    write_marker(tmp_path / "mk.json", d)
    return d


SHIFT = dict.fromkeys(("DecOppPaced", "Lyapunov", "MAPPO-GRU", "PD-ES-MAPPO-GRU"), 0.05)


def test_analyse_values_and_label(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)
    d = make_run_dir(x, tmp_path, run)
    rep = x.analyse_run(d, tmp_path / "an", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")
    assert "post hoc, descriptive" in rep["label"] and "already opened for Phase 1 and Phase 2" in rep["label"]
    assert rep["n_comparisons"] == 20
    c = rep["comparisons"]["MAPPO-GRU"]
    assert set(c) == {"ws_nominal", "ws_ood", "success_E_nominal", "success_E_ood", "window_success_E_ood"}
    for arm in x.ARMS:
        for k, v in rep["comparisons"][arm].items():
            assert v["mean"] == pytest.approx(0.05) and v["ci_lo"] > 0, (arm, k)
    assert rep["comparisons"]["Lyapunov"]["ws_nominal"]["n"] == 100
    assert rep["comparisons"]["Lyapunov"]["ws_ood"]["n"] == 300
    assert rep["sg1"]["reading_holds"] is True and "not explained" in rep["sg1"]["text"]
    assert set(rep["means"]) == {M3, *x.ARMS}
    assert rep["means"]["DecOppPaced"]["nominal"]["ws"] == pytest.approx(
        p1[(p1["mode"] == "nominal")]["ws"].mean() - 0.05)
    assert (tmp_path / "an" / "report.json").is_file()
    assert json.loads((tmp_path / "an" / "report.json").read_text())["n_comparisons"] == 20


def test_analyse_reading_false_when_one_arm_fails(x, tmp_path):
    p1, run = synth({**SHIFT, "PD-ES-MAPPO-GRU": -0.05})  # M3' is worse than this arm
    p1.to_csv(tmp_path / "p1.csv", index=False)
    rep = x.analyse_run(make_run_dir(x, tmp_path, run), tmp_path / "an", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")
    assert rep["sg1"]["reading_holds"] is False and "not explained" not in rep["sg1"]["text"].split("NOT")[0]
    assert rep["sg1"]["per_arm"]["MAPPO-GRU"]["holds"] is True
    assert rep["sg1"]["per_arm"]["PD-ES-MAPPO-GRU"]["holds"] is False


def _cmp(lo_ws, lo_se):
    return {"ws_nominal": {"ci_lo": lo_ws}, "success_E_nominal": {"ci_lo": lo_se}}


def test_sg1_reading_boundary(x):
    ok = {"MAPPO-GRU": _cmp(1e-9, 1e-9), "PD-ES-MAPPO-GRU": _cmp(0.01, 0.02), "Lyapunov": _cmp(-1, -1)}
    assert x.sg1_reading(ok)["reading_holds"] is True  # Lyapunov and DecOppPaced do not enter S-G1
    for arm, which in (("MAPPO-GRU", 0), ("MAPPO-GRU", 1), ("PD-ES-MAPPO-GRU", 0), ("PD-ES-MAPPO-GRU", 1)):
        bad = json.loads(json.dumps(ok))
        key = ("ws_nominal", "success_E_nominal")[which]
        bad[arm][key]["ci_lo"] = 0.0  # exactly 0 is not > 0
        assert x.sg1_reading(bad)["reading_holds"] is False
        bad[arm][key]["ci_lo"] = -1e-9
        assert x.sg1_reading(bad)["reading_holds"] is False
    assert "NOT written" in x.sg1_reading({**ok, "MAPPO-GRU": _cmp(0.0, 1)})["text"]


def test_analyse_refuses_partial_data(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)

    def attempt(df=None, name="r", **kw):
        d = tmp_path / name
        d.mkdir()
        (df if df is not None else run).to_csv(d / "per_episode.csv", index=False)
        (d / "manifest.json").write_text(json.dumps({"completed": kw.get("completed", True),
                                                     "final_test": kw.get("final", True), "voided": False,
                                                     "V": 0.03, "record_sha256": "r" * 8}))
        write_marker(tmp_path / "mk.json", d)
        return x.analyse_run(d, tmp_path / f"an_{name}", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")

    with pytest.raises(ValueError, match="partial|complete"):
        attempt(run[run["seed"] != 9050], "a")
    with pytest.raises(ValueError, match="partial|complete"):
        attempt(run[run["arm"] != "Lyapunov"], "b")
    with pytest.raises(ValueError, match="partial|complete"):
        attempt(run[~((run["arm"] == "MAPPO-GRU") & (run["checkpoint"] == "MAPPO-GRU2"))], "c")
    with pytest.raises(ValueError, match="partial|complete|voided"):
        attempt(None, "d", completed=False)
    with pytest.raises(ValueError, match="smoke|final"):
        attempt(None, "e", final=False)
    with pytest.raises(ValueError, match="partial|complete"):
        attempt(run[run["mode"] != "O3"], "f")
    with pytest.raises(ValueError, match="partial|complete"):  # nan in ws
        bad = run.copy()
        bad.loc[bad.index[0], "ws"] = np.nan
        attempt(bad, "g")
    # a partial Phase 1 file is refused too
    p1[p1["seed"] != 9001].to_csv(tmp_path / "p1.csv", index=False)
    with pytest.raises(ValueError, match="partial|complete|Phase 1"):
        attempt(None, "h")


def test_analyse_never_overwrites(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)
    d = make_run_dir(x, tmp_path, run)
    (tmp_path / "an").mkdir()
    with pytest.raises(FileExistsError):
        x.analyse_run(d, tmp_path / "an", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")


# ------------------------------------------------------------------------------------------------ real runners (smoke)
def _tiny_gru_checkpoint(tmp_path, algo, section_file, name):
    import f3_test as f3
    import torch
    import yaml

    from uavmec.agents.factory import make_learner

    env = f3.make_env("nominal")
    cfg = yaml.safe_load((ROOT / "configs" / section_file).read_text())
    lrn = make_learner(algo, env, cfg, False, 0)
    d = tmp_path / name
    d.mkdir()
    torch.save({"learner": lrn.state_dict()}, d / "final.pt")
    (d / "manifest.json").write_text(json.dumps({"cli_args": {"algo": algo, "mode": "POS", "seed": 0},
                                                 "train_config": cfg}))
    return d


def test_learned_runner_resets_hidden_state_between_episodes(x, tmp_path):
    ck = _tiny_gru_checkpoint(tmp_path, "mappo_gru", "train_mappo_gru.yaml", "mg")
    both = x.learned_rows("nominal", [1000, 1001], str(ck))
    alone = x.learned_rows("nominal", [1001], str(ck))
    b = {r["seed"]: r for r in both}
    a = alone[0]
    for k in ("ws", "success_E", "window_n_E"):
        assert b[1001][k] == a[k] or (np.isnan(b[1001][k]) and np.isnan(a[k]))
    assert [r["seed"] for r in both] == [1000, 1001]


def test_default_runner_all_arms_smoke(x, tmp_path):
    ck = _tiny_gru_checkpoint(tmp_path, "mappo_gru", "train_mappo_gru.yaml", "mg")
    run = x.make_runner(0.03)
    for arm, c in (("DecOppPaced", "-"), ("Lyapunov", "-"), ("MAPPO-GRU", str(ck))):
        rows = run(arm, "O1", [1000, 1001], c)
        assert [r["seed"] for r in rows] == [1000, 1001]
        assert {"ws", "success_E", "window_success_E", "window_n_E"} <= set(rows[0])
    assert run("Lyapunov", "O1", [1000], "-") == run("Lyapunov", "O1", [1000], "-")  # fresh policy per call
    with pytest.raises(ValueError):
        run("M2", "O1", [1000], "-")


# ------------------------------------------------------------------------------------------------ B1: pre-marker probe
def test_preflight_runs_every_job_on_seed_1000_before_marker(x, ready):
    seen = []

    def runner(arm, mode, seeds, ck):
        seen.append((arm, mode, ck, list(seeds), ready["marker"].exists(), ready["out"].exists()))
        return fake_rows(arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    probe = [s for s in seen if s[3] == [1000]]
    assert len(probe) == 32 and [p[:3] for p in probe] == [j for j in x.plan(x.ARMS, x.MODES)]
    assert not any(p[4] or p[5] for p in probe)  # no marker and no output folder yet
    assert seen[:32] == probe  # all probes come first
    assert not (ready["out"] / "probe.csv").exists()


def test_preflight_failure_stops_before_marker(x, ready):
    def bad_runner(arm, mode, seeds, ck):
        if (arm, mode) == ("Lyapunov", "O2"):
            raise RuntimeError("cannot build")
        return fake_rows(arm, mode, seeds, ck)

    with pytest.raises(RuntimeError, match="cannot build"):
        go(x, ready, runner=bad_runner)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_preflight_window_n_E_must_agree_across_arms(x, ready):
    def runner(arm, mode, seeds, ck):
        rows = fake_rows(arm, mode, seeds, ck)
        if arm == "PD-ES-MAPPO-GRU" and mode == "O1":
            rows[0]["window_n_E"] = 7
        return rows

    with pytest.raises(ValueError, match="window_n_E"):
        go(x, ready, runner=runner)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_preflight_bad_rows_and_disk_and_probe_file(x, ready, monkeypatch):
    def nan_runner(arm, mode, seeds, ck):
        rows = fake_rows(arm, mode, seeds, ck)
        rows[0]["ws"] = float("nan")
        return rows

    with pytest.raises(ValueError):
        go(x, ready, runner=nan_runner)
    monkeypatch.setattr(x, "MIN_FREE_BYTES", 10**18)
    with pytest.raises(OSError, match="disk"):
        go(x, ready)
    monkeypatch.undo()
    assert not ready["marker"].exists() and not ready["out"].exists()
    go(x, ready)
    assert [p.name for p in ready["out"].parent.iterdir() if p.name.startswith(".probe")] == []


def test_real_preflight_of_final_branch(x, ready, tmp_path, monkeypatch):
    """default runner (runner=None): checkpoints missing -> refusal before any marker or output."""
    monkeypatch.setattr(x, "CHECKPOINTS", {a: (f"nope/{a}/{i}",) for a in x.GRU_ARMS for i in range(1)})
    with pytest.raises(FileNotFoundError):
        go(x, ready, runner=None)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_real_runner_through_final_branch_with_tiny_checkpoints(x, ready, tmp_path, monkeypatch):
    mg = _tiny_gru_checkpoint(tmp_path, "mappo_gru", "train_mappo_gru.yaml", "mg")
    fl = _tiny_gru_checkpoint(tmp_path, "fast_loop_gru", "train_f2.yaml", "fl")
    monkeypatch.setattr(x, "CHECKPOINTS", {"MAPPO-GRU": (str(mg),), "PD-ES-MAPPO-GRU": (str(fl),)})
    real, calls = x.make_runner, []

    def guarded(v):
        r = real(v)

        def run(arm, mode, seeds, ck):
            if list(seeds) == TEST:
                raise RuntimeError("guard: test seeds are never run in tests")
            calls.append((arm, mode, ck))
            return r(arm, mode, seeds, ck)

        return run

    monkeypatch.setattr(x, "make_runner", guarded)
    res = go(x, ready, runner=None)
    assert res["completed"] is False  # stopped by the guard at the first test job, after the real probes
    assert len(calls) == 4 * (1 + 1 + 1 + 1)  # one real episode per (arm, mode, checkpoint)
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and "guard" in mk["error"]


# ------------------------------------------------------------------------------------------------ B2: voided from the start
def test_marker_and_manifest_voided_from_the_start_and_cleared_on_completion(x, ready):
    seen = {}

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST and not seen:
            seen["marker"] = json.loads(ready["marker"].read_text())
            seen["manifest"] = json.loads((ready["out"] / "manifest.json").read_text())
        return fake_rows(arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    assert seen["marker"]["voided"] is True and seen["manifest"]["voided"] is True
    assert seen["manifest"]["completed"] is False
    assert json.loads(ready["marker"].read_text())["voided"] is False
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["voided"] is False and man["completed"] is True


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_after_marker_is_recorded_and_reraised(x, ready, exc):
    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            raise exc("stop")
        return fake_rows(arm, mode, seeds, ck)

    with pytest.raises(exc):
        go(x, ready, runner=runner)
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and exc.__name__ in mk["error"]
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["voided"] is True and man["completed"] is False
    assert (ready["out"] / "errors.txt").is_file()


def test_sigterm_becomes_systemexit_during_run(x, ready):
    import os
    import signal

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            os.kill(os.getpid(), signal.SIGTERM)
        return fake_rows(arm, mode, seeds, ck)

    old = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        go(x, ready, runner=runner)
    assert signal.getsignal(signal.SIGTERM) == old  # handler restored
    assert json.loads(ready["marker"].read_text())["voided"] is True


def test_analyse_requires_completed_and_not_voided(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)
    for i, man in enumerate(({"completed": True, "voided": True}, {"completed": True}, {"completed": False, "voided": False},
                             {"voided": False})):
        d = tmp_path / f"r{i}"
        d.mkdir()
        run.to_csv(d / "per_episode.csv", index=False)
        (d / "manifest.json").write_text(json.dumps({"final_test": True, "V": 0.03, "record_sha256": "r" * 8, **man}))
        write_marker(tmp_path / "mk.json", d)
        with pytest.raises(ValueError, match="complete|voided"):
            x.analyse_run(d, tmp_path / f"an{i}", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")


def test_report_states_pooling_rule(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)
    rep = x.analyse_run(make_run_dir(x, tmp_path, run), tmp_path / "an", phase1=tmp_path / "p1.csv", marker=tmp_path / "mk.json")
    assert "keep all episodes" in rep["pooling_note"] and "empty window" in rep["pooling_note"]


# ------------------------------------------------------------------------------------------------ B1: extended check
def _refs(tmp_path, arms=("DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU")):
    rows = []
    for arm in arms:
        for mode in (("nominal",) if arm != "DecOppPaced" else ("nominal", "O1")):
            for s in range(2000, 2010):
                rows.append([arm, mode, "ck" if arm == "PD-ES-MAPPO-GRU" else "-", s, 0.4 + s * 1e-4, 0.2, np.nan, 0,
                             0, np.nan, 0, np.nan, 0])
    df = pd.DataFrame(rows, columns=COLS)
    return df


def test_check_reproduces_extra_references(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    ref = _refs(tmp_path)
    refs = [{"name": a, "stored": ref[ref["arm"] == a], "fields": tuple(COLS[4:]) if a != "PD-ES-MAPPO-GRU"
             else ("ws", "success_E", "violations"), "note": None} for a in ("DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU")]
    base, extra = _runner_from(df), _runner_from(ref)

    def runner(arm, mode, seeds, ck):
        return extra(arm, mode, seeds, ck) if arm in ("DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU") else base(arm, mode, seeds, ck)

    res = x.run_check(fz, fake_git(), root=root, files=files, runner=runner, stored=tmp_path / "stored.csv",
                      m3_checkpoints=("c0", "c1", "c2"), references=refs)
    assert res["passed"] and set(res["references"]) == {"DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU"}
    assert res["references"]["DecOppPaced"]["n_rows"] == 20 and res["references"]["Lyapunov"]["n_rows"] == 10
    assert "MAPPO-GRU" in res["not_reproduced"] and "no stored rows" in res["not_reproduced"]["MAPPO-GRU"]
    assert json.loads(x.check_path(fz).read_text())["not_reproduced"] == res["not_reproduced"]

    def mut(arm, mode, d):
        if arm == "Lyapunov" and d["seed"] == 2003:
            d["ws"] += 1e-13
        return d

    extra2 = _runner_from(ref, mut)

    def runner2(arm, mode, seeds, ck):
        return extra2(arm, mode, seeds, ck) if arm in ("DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU") else base(arm, mode, seeds, ck)

    with pytest.raises(ValueError, match="mismatch"):
        x.run_check(fz, fake_git(), root=root, files=files, runner=runner2, stored=tmp_path / "stored.csv",
                    m3_checkpoints=("c0", "c1", "c2"), references=refs)
    assert not x.check_path(fz).exists()


def test_check_compares_only_listed_fields(x, world, tmp_path):
    fz, root, files = _frozen(x, world, tmp_path)
    df = _stored(tmp_path / "stored.csv")
    ref = _refs(tmp_path, ("PD-ES-MAPPO-GRU",))
    refs = [{"name": "PD-ES-MAPPO-GRU", "stored": ref, "fields": ("ws", "success_E", "violations"), "note": "x"}]
    base, extra = _runner_from(df), _runner_from(ref, lambda a, m, d: {**d, "window_n_E": 99})  # not compared

    def runner(arm, mode, seeds, ck):
        return extra(arm, mode, seeds, ck) if arm == "PD-ES-MAPPO-GRU" else base(arm, mode, seeds, ck)

    assert x.run_check(fz, fake_git(), root=root, files=files, runner=runner, stored=tmp_path / "stored.csv",
                       m3_checkpoints=("c0", "c1", "c2"), references=refs)["passed"]


def test_default_references_use_stored_files_without_loosening(x):
    refs = {r["name"]: r for r in x.default_references()}
    assert set(refs) == {"DecOppPaced", "Lyapunov", "PD-ES-MAPPO-GRU"}
    assert refs["Lyapunov"]["fields"] == tuple(COLS[4:]) and refs["DecOppPaced"]["fields"] == tuple(COLS[4:])
    assert refs["PD-ES-MAPPO-GRU"]["fields"] == ("ws", "success_E", "violations")
    lyap = refs["Lyapunov"]["stored"]
    assert set(lyap["mode"]) == {"nominal"} and set(lyap["arm"]) == {"Lyapunov"} and len(lyap) == 10
    pd_ = refs["PD-ES-MAPPO-GRU"]["stored"]
    assert len(pd_) == 30 and set(pd_["checkpoint"]) == {f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)}
    assert len(refs["DecOppPaced"]["stored"]) == 40


# ------------------------------------------------------------------------------------------------ atomic completion, marker in analyse
def _analyse_ready(x, tmp_path):
    p1, run = synth(SHIFT)
    p1.to_csv(tmp_path / "p1.csv", index=False)
    return make_run_dir(x, tmp_path, run)


def _an(x, tmp_path, d, marker="mk.json"):
    return x.analyse_run(d, tmp_path / "an", phase1=tmp_path / "p1.csv", marker=tmp_path / marker)


def test_analyse_accepts_matching_marker(x, tmp_path):
    assert _an(x, tmp_path, _analyse_ready(x, tmp_path))["n_comparisons"] == 20


def test_analyse_marker_must_exist_and_match(x, tmp_path):
    d = _analyse_ready(x, tmp_path)
    with pytest.raises(ValueError, match="marker"):
        _an(x, tmp_path, d, marker="absent.json")
    mk = tmp_path / "mk.json"
    for i, kw in enumerate(({"voided": True}, {"completed": False}, {"out": str(tmp_path / "other")},
                            {"rec": "zzzz"}, {"rec": None})):
        write_marker(mk, **{"out": d, **kw})
        with pytest.raises(ValueError, match="marker"):
            x.analyse_run(d, tmp_path / f"an{i}", phase1=tmp_path / "p1.csv", marker=mk)
    mk.write_text(json.dumps({"completed": True, "out": str(d), "record_sha256": "r" * 8}))  # no voided key
    with pytest.raises(ValueError, match="marker"):
        x.analyse_run(d, tmp_path / "an_nokey", phase1=tmp_path / "p1.csv", marker=mk)
    mk.write_text("not json")
    with pytest.raises(ValueError, match="marker"):
        x.analyse_run(d, tmp_path / "an_junk", phase1=tmp_path / "p1.csv", marker=mk)


def test_analyse_refuses_manifest_complete_marker_voided_and_reverse(x, tmp_path):
    d = _analyse_ready(x, tmp_path)
    mk = tmp_path / "mk.json"
    write_marker(mk, d, voided=True, completed=False)  # manifest complete, marker voided
    with pytest.raises(ValueError):
        x.analyse_run(d, tmp_path / "an1", phase1=tmp_path / "p1.csv", marker=mk)
    write_marker(mk, d)  # marker complete, manifest voided
    man = json.loads((d / "manifest.json").read_text())
    (d / "manifest.json").write_text(json.dumps({**man, "voided": True, "completed": False}))
    with pytest.raises(ValueError):
        x.analyse_run(d, tmp_path / "an2", phase1=tmp_path / "p1.csv", marker=mk)


def test_normal_run_then_analysis_state_and_no_tmp_files(x, ready):
    go(x, ready)
    man = json.loads((ready["out"] / "manifest.json").read_text())
    mk = json.loads(ready["marker"].read_text())
    assert man["completed"] and not man["voided"] and mk["completed"] and not mk["voided"]
    assert mk["out"] == str(ready["out"]) and mk["record_sha256"] == man["record_sha256"]
    assert not list(ready["out"].glob("*.tmp")) and not list(ready["marker"].parent.glob("*.tmp"))


@pytest.mark.parametrize("fail_on", ["manifest", "marker"])
@pytest.mark.parametrize("exc", [OSError, KeyboardInterrupt])
def test_failure_in_completion_voids_both_files(x, ready, monkeypatch, fail_on, exc):
    real = x._atomic_write

    def flaky(path, text):
        d = json.loads(text)
        if d.get("completed") is True and Path(path).name == ("manifest.json" if fail_on == "manifest" else ready["marker"].name):
            raise exc("disk error")
        return real(path, text)

    monkeypatch.setattr(x, "_atomic_write", flaky)
    if exc is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            go(x, ready)
    else:
        assert go(x, ready)["completed"] is False
    man = json.loads((ready["out"] / "manifest.json").read_text())
    mk = json.loads(ready["marker"].read_text())
    assert man["voided"] is True and man["completed"] is False
    assert mk["voided"] is True and mk["completed"] is False and exc.__name__ in mk["error"]
    with pytest.raises(ValueError):  # and analyse would refuse (see the tests above for the file states)
        x.analyse_run(ready["out"], ready["out"].parent / "an", marker=ready["marker"])


def test_atomic_write_keeps_old_content_on_failure(x, tmp_path, monkeypatch):
    import os

    p = tmp_path / "f.json"
    p.write_text("old")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("no")))
    with pytest.raises(OSError):
        x._atomic_write(p, "new")
    assert p.read_text() == "old"


def test_sigterm_handler_active_during_completion(x, ready, monkeypatch):
    import os
    import signal

    real = x._atomic_write

    def killer(path, text):
        if json.loads(text).get("completed") is True and Path(path).name == "manifest.json":
            os.kill(os.getpid(), signal.SIGTERM)
        return real(path, text)

    monkeypatch.setattr(x, "_atomic_write", killer)
    with pytest.raises(SystemExit):
        go(x, ready)
    assert json.loads(ready["marker"].read_text())["voided"] is True
    assert json.loads((ready["out"] / "manifest.json").read_text())["voided"] is True


def test_marker_open_failure_gives_clear_error(x, ready):
    def runner(arm, mode, seeds, ck):
        if list(seeds) == [1000] and not ready["marker"].exists():  # another process opens during the probe
            ready["marker"].parent.mkdir(parents=True, exist_ok=True)
            ready["marker"].write_text("{}")
        return fake_rows(arm, mode, seeds, ck)

    with pytest.raises(FileExistsError, match="left over"):
        go(x, ready, runner=runner)
    assert ready["marker"].read_text() == "{}"


def test_relative_output_path_is_stored_absolute(x, ready, tmp_path, monkeypatch):
    """A run started with a relative --out must be accepted from any folder, and only for that folder."""
    monkeypatch.chdir(tmp_path)
    assert go(x, ready, out=Path("rel_out"))["completed"] is True
    mk = json.loads(ready["marker"].read_text())
    assert mk["out"] == str(tmp_path / "rel_out")
    man = json.loads((tmp_path / "rel_out" / "manifest.json").read_text())
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    x._check_marker(ready["marker"], tmp_path / "rel_out", man)
    with pytest.raises(ValueError, match="another run folder"):
        x._check_marker(ready["marker"], Path("rel_out"), man)
