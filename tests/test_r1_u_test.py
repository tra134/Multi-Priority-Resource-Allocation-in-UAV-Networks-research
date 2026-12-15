"""One confirmation run on 9100-9199 (spec 20.11): scripts/r1_u_test.py and scripts/run_cool.sh. Written before the code.

No test seed is run. Synthetic rows, fake git, fake runners, tmp directories. The only real simulations are a few
two-episode runs on seeds 1000-1001 and 2000-2001 (no success value is looked at). The shell guard is tested with fake
sysfs files and sleeping processes."""

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
TEST = list(range(9100, 9200))
DRY = list(range(2000, 2100))
MODES = ("nominal", "O1", "O2", "O3")
M2, M3, M3U, PACED, LYAP, MG, PD = ("M2", "M2+M3'", "M2+M3'-U", "DecOppPaced", "Lyapunov", "MAPPO-GRU",
                                    "PD-ES-MAPPO-GRU")
ARMS = (M2, M3, M3U, PACED, LYAP, MG, PD)
COLS = ["arm", "mode", "checkpoint", "seed", "ws", "success_E", "window_success_E", "window_n_E", "violations",
        "cap_violations", "reserved_violations", "gamma_violations", "n_triggers"]
COOL = ROOT / "scripts" / "run_cool.sh"


@pytest.fixture(scope="module")
def x():
    spec = importlib.util.spec_from_file_location("r1_u_test", ROOT / "scripts" / "r1_u_test.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r1_u_test"] = mod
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


# ------------------------------------------------------------------------------------------------ fake data
def _gen(arm, mode, s, off, which):
    i = ARMS.index(arm)
    if which == "ws":
        base = 0.5 + 0.1 * np.sin(0.37 * s) + (0.03 if mode != "nominal" else 0.0)
    else:
        base = 0.3 + 0.1 * np.cos(0.21 * s) + (0.05 if mode != "nominal" else 0.0)
    return float(base + off.get(arm, {}).get(which, 0.0) + 0.02 * np.sin(1.3 * s * (i + 1) + (which == "E")))


def make_fake(off=None, viol=None, shield=(10, 0, 0)):
    """runner(arm, mode, seeds, ck) -> (frame, counters). off {arm: {"ws": d, "E": d}}; viol {arm: counter value}."""
    off, viol = off or {}, viol or {}

    def runner(arm, mode, seeds, ck):
        rows = []
        for s in seeds:
            ood = mode != "nominal"
            n_e = 0 if (ood and s % 10 == 0) else (4 if ood else 0)
            e = _gen(arm, mode, s, off, "E")
            c = float(viol.get(arm, 0)) if arm in (M3, M3U) else float("nan")
            rows.append([arm, mode, ck, s, _gen(arm, mode, s, off, "ws"), e, e if n_e else float("nan"), n_e, 0,
                         c, 0 if arm in (M3, M3U) else float("nan"), c, 0])
        cnt = None
        if arm in (M3, M3U):
            cnt = {"arm": arm, "mode": mode, "checkpoint": ck, "n_actions": shield[0], "n_shield_changed": shield[1],
                   "n_above_cap": shield[2]}
        return pd.DataFrame(rows, columns=COLS), cnt

    return runner


def fake_refs(x, seeds=DRY):
    """Stored references that equal the fake rows (arms 1-5 all columns, arm 7 three fields, nominal)."""
    run, refs = make_fake(), {}
    for arm in (M2, M3, M3U, PACED, LYAP, PD):
        parts = [run(a, m, seeds, c)[0] for a, m, c in x.plan((arm,), MODES) if arm != LYAP or m == "nominal"
                 if arm != PD or m == "nominal"]
        df = pd.concat(parts, ignore_index=True)
        refs[arm] = {"stored": df, "fields": ("ws", "success_E", "violations") if arm == PD else tuple(COLS[4:])}
    return refs


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for n in ("a.txt", "b.txt"):
        (root / n).write_text(n)
    return root, ["a.txt", "b.txt"]


def dry_world(tmp_path):
    """A small root for dry runs: the same two files and contents as the `world` fixture."""
    root = tmp_path / "droot"
    root.mkdir(exist_ok=True)
    for n in ("a.txt", "b.txt"):
        (root / n).write_text(n)
    return root, ["a.txt", "b.txt"]


def make_dry(x, tmp_path, name="dry", git=None, **kw):
    root, files = dry_world(tmp_path)
    a = {"runner": make_fake(), "references": fake_refs(x), "workers": 4, "root": root, "files": files,
         "git": git or fake_git()}
    a.update(kw)
    out = tmp_path / name
    x.dryrun(out, DRY, **a)
    return out


def write_cool_log(path, dry, workers=4, mx=60.0, cmd=None, extra="", pause=75, resume=65, cpus="12-19", code=0):
    cmd = cmd or f"venv/bin/python scripts/r1_u_test.py dryrun --out {dry} --workers {workers}"
    Path(path).write_text(f"2026-12-16T10:00:00Z START cpus={cpus} pause_c={pause} resume_c={resume} "
                          f"battery_pause_pct=10 min_ram_mb=300 interval_s=1 zone=z temp_c=50.0 mains=1 "
                          f"battery_pct=50 cmd={cmd}\n{extra}2026-12-16T11:00:00Z END exit_code={code} "
                          f"max_temp_c={mx} pauses=1 ram_stop=0 signal=none\n")
    return Path(path)


def build(x, out, dry, git=None, root=None, files=None, cool_log="auto", **kw):
    """x.build_record with a good cool log written next to `out` unless one is given."""
    if cool_log == "auto":
        w = json.loads((Path(dry) / "manifest.json").read_text()).get("workers", 4) \
            if (Path(dry) / "manifest.json").is_file() else 4
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cool_log = write_cool_log(Path(out).parent / (Path(out).name + ".cool.log"), Path(dry).resolve(), w)
    return x.build_record(out, dry, git, root=root, files=files, cool_log=cool_log, **kw)


# ------------------------------------------------------------------------------------------------ constants, plan
def test_constants_and_plan(x):
    assert x.ARMS == ARMS and x.MODES == MODES and x.TEST_SEEDS == TEST and x.V == 0.01
    assert x.TAG == "r1u-frozen" and x.WORKERS == 4
    assert x.MARKER == ROOT / "results" / "R1U_TEST_OPENED.json" and x.MARKER.is_absolute()
    jobs = x.plan(x.ARMS, x.MODES)
    assert len(jobs) == 4 * (1 + 3 + 3 + 1 + 1 + 3 + 3) == 60
    assert [j for j in jobs if j[0] == M3U and j[1] == "O2"] == [
        (M3U, "O2", f"results/r1_ext_train_2026-12-15/unbounded_seed{i}") for i in range(3)]
    assert [j[2] for j in jobs if j[0] == M3 and j[1] == "nominal"] == [
        f"results/r1_m3_train_2026-12-14/seed{i}" for i in range(3)]
    assert [j[2] for j in jobs if j[0] == MG and j[1] == "nominal"] == [
        f"results/r1_ext_train_2026-12-15/mappo_gru_seed{i}" for i in range(3)]
    assert [j[2] for j in jobs if j[0] == PD and j[1] == "O3"] == [
        f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
    assert {j[2] for j in jobs if j[0] in (M2, PACED, LYAP)} == {"-"}
    assert [j[0] for j in jobs][::1] == sorted([j[0] for j in jobs], key=ARMS.index)  # arm order of the table


# ------------------------------------------------------------------------------------------------ seeds and git
def test_seed_ranges_per_kind(x):
    x.check_seed_range(DRY, "dryrun")
    x.check_seed_range([2000, 2001], "dryrun")
    x.check_seed_range([1000], "probe")
    x.check_seed_range(TEST, "final")
    bad = {"dryrun": [[9100], [5000], [9099], [1000], [2001, 2000], [2000, 2000], [], [2099, 2100], TEST],
           "probe": [[2000], [9100], [1000, 1001], [5000]],
           "final": [TEST[:-1], TEST[1:], [2000], [*TEST, 9200], list(reversed(TEST)), [5000, *TEST[1:]], [9000, *TEST],
                     list(range(9099, 9199))]}
    for kind, cases in bad.items():
        for s in cases:
            with pytest.raises(ValueError):
                x.check_seed_range(s, kind)
    with pytest.raises(ValueError):
        x.check_seed_range([2000], "other")


def test_5000_to_9099_always_refused_9100_only_in_final(x):
    for s in (5000, 6000, 8099, 9000, 9050, 9099):
        for kind in ("dryrun", "probe", "final"):
            with pytest.raises(ValueError):
                x.check_seed_range([s], kind)
    for kind in ("dryrun", "probe"):
        with pytest.raises(ValueError):
            x.check_seed_range([9100], kind)
        with pytest.raises(ValueError):
            x.check_seeds(TEST, kind, fake_git())


def test_final_git_guards(x):
    x.check_seeds(TEST, "final", fake_git())
    with pytest.raises(ValueError, match="tag"):
        x.check_seeds(TEST, "final", fake_git(tag=None))
    with pytest.raises(ValueError, match="HEAD"):
        x.check_seeds(TEST, "final", fake_git(head="abc", tag="def"))
    with pytest.raises(ValueError, match="modified"):
        x.check_seeds(TEST, "final", fake_git(dirty=" M src/x.py\n"))
    x.check_seeds(DRY, "dryrun", fake_git(tag=None, dirty=" M f"))  # the dry run needs neither tag nor clean tree


def test_child_process_checks_seeds_itself(x):
    for seeds, kind in (([9100], "dryrun"), ([5000], "final"), (TEST[:-1], "final"), ([2000], "probe"),
                        ([1000, 1001], "dryrun")):
        with pytest.raises(ValueError):
            x._run_job(M2, "nominal", "-", seeds, kind)
    with pytest.raises(ValueError):
        x._worker(0, M2, "nominal", "-", [9100], "dryrun", None)


# ------------------------------------------------------------------------------------------------ hypotheses
def S(mean, lo=0.01, hi=0.1):
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": 100}


def stats(u1w=0.03, u1e=0.0, u2w=0.02, u2e=0.0, u3w=0.01, u3e=0.1, ci3=(0.005, 0.05)):
    return {"u1_ws": S(u1w), "u1_e": S(u1e, lo=-0.5), "u2_ws": S(u2w), "u2_e": S(u2e, lo=-0.5),
            "u3_ws": S(0.0, ci3[0]), "u3_e": S(u3e, lo=ci3[1])}


def test_all_pass_and_fixed_order(x):
    r = x.evaluate(stats(), True)
    assert r["order"] == ["H-U1", "H-U2", "H-U3"]
    assert [r[h]["passes"] for h in r["order"]] == [True, True, True]
    assert [r[h]["claimed"] for h in r["order"]] == [True, True, True]


@pytest.mark.parametrize("val,ok", [(0.025, True), (0.025 - 5e-10, True), (0.025 - 2e-9, False), (0.0249, False),
                                    (0.03, True)])
def test_h_u1_threshold_boundary(x, val, ok):
    assert x.evaluate(stats(u1w=val), True)["H-U1"]["passes"] is ok


@pytest.mark.parametrize("val,ok", [(0.010, True), (0.010 - 5e-10, True), (0.010 - 2e-9, False), (0.0099, False)])
def test_h_u2_threshold_boundary(x, val, ok):
    assert x.evaluate(stats(u2w=val), True)["H-U2"]["passes"] is ok


@pytest.mark.parametrize("val,ok", [(-0.010, True), (-0.010 - 5e-10, True), (-0.010 - 2e-9, False), (-0.02, False),
                                    (0.0, True)])
def test_emergency_condition_is_mean_only_tolerance(x, val, ok):
    r = x.evaluate(stats(u1e=val, u2e=val), True)
    assert r["H-U1"]["passes"] is ok and r["H-U2"]["passes"] is (ok and r["H-U1"]["passes"] or ok)
    # the confidence interval of the Emergency difference is reported and is not a condition
    s = stats(u1e=0.0, u2e=0.0)
    s["u1_e"]["ci_lo"], s["u2_e"]["ci_lo"] = -0.9, -0.9
    r = x.evaluate(s, True)
    assert r["H-U1"]["passes"] and r["H-U2"]["passes"]
    assert r["H-U1"]["emergency"]["ci_lo"] == -0.9  # reported


def test_ci_lower_bound_exactly_zero_fails(x):
    s = stats()
    s["u1_ws"]["ci_lo"] = 0.0
    assert x.evaluate(s, True)["H-U1"]["passes"] is False
    s = stats()
    s["u2_ws"]["ci_lo"] = 0.0
    assert x.evaluate(s, True)["H-U2"]["passes"] is False
    assert x.evaluate(stats(ci3=(0.0, 0.05)), True)["H-U3"]["passes"] is False
    assert x.evaluate(stats(ci3=(0.005, 0.0)), True)["H-U3"]["passes"] is False
    s = stats()
    s["u1_ws"]["ci_lo"] = 1e-12
    assert x.evaluate(s, True)["H-U1"]["passes"] is True


def test_h_u3_needs_both_ci_lower_bounds(x):
    assert x.evaluate(stats(ci3=(-0.01, 0.05)), True)["H-U3"]["passes"] is False
    assert x.evaluate(stats(ci3=(0.005, -0.01)), True)["H-U3"]["passes"] is False
    assert x.evaluate(stats(u3e=-0.5, ci3=(0.005, 0.05)), True)["H-U3"]["passes"] is True  # mean is no condition


def test_claim_chain_and_gate(x):
    r = x.evaluate(stats(u1w=0.0), True)  # H-U1 fails: H-U2 and H-U3 pass by their own rule but are not claimed
    assert [r[h]["passes"] for h in r["order"]] == [False, True, True]
    assert [r[h]["claimed"] for h in r["order"]] == [False, False, False]
    r = x.evaluate(stats(u2w=0.0), True)
    assert [r[h]["claimed"] for h in r["order"]] == [True, False, False]
    r = x.evaluate(stats(ci3=(-1, 0.05)), True)
    assert [r[h]["claimed"] for h in r["order"]] == [True, True, False]
    r = x.evaluate(stats(), False)  # safety gate failed: nothing is claimed whatever the numbers say
    assert [r[h]["passes"] for h in r["order"]] == [True, True, True]
    assert [r[h]["claimed"] for h in r["order"]] == [False, False, False]


def test_consequences_text(x):
    both = " ".join(x.consequences(x.evaluate(stats(), True), True))
    assert "main method" in both and "bounded version" in both
    fail1 = " ".join(x.consequences(x.evaluate(stats(u1w=0.0), True), True))
    assert "M3' stays the main method" in fail1 and "not confirmed" in fail1
    fail2 = " ".join(x.consequences(x.evaluate(stats(u2w=0.0), True), True))
    assert "M3' stays the main method" in fail2
    fail3 = " ".join(x.consequences(x.evaluate(stats(ci3=(-1, 0.05)), True), True))
    assert "no claim of a higher WS than DecOppPaced" in fail3 and "main method of the paper" in fail3
    unsafe = " ".join(x.consequences(x.evaluate(stats(), False), False))
    assert "unsafe" in unsafe and "no hypothesis is claimed" in unsafe
    for t in (both, fail1, unsafe):
        assert "No second run" in t


# ------------------------------------------------------------------------------------------------ safety gate
def _gate_frame(viol=0.0, arm_v=M3):
    rows = []
    for arm in (M3, M3U):
        for m in MODES:
            for c in range(3):
                for s in (9100, 9101):
                    v = viol if arm == arm_v else 0.0
                    rows.append([arm, m, f"c{c}", s, 0.5, 0.5, 0.5, 4, 0, v if (m, c, s) == ("O2", 1, 9101) else 0.0,
                                 0.0, 0.0, 0])
    return pd.DataFrame(rows, columns=COLS)


def test_safety_gate_counts(x):
    g = x.safety_gate(_gate_frame())
    assert g["ok"] is True and all(g["totals"][a][m][c] == 0 for a in (M3, M3U) for m in MODES for c in g["counters"])
    for arm in (M3, M3U):
        g = x.safety_gate(_gate_frame(1.0, arm))
        assert g["ok"] is False and g["totals"][arm]["O2"]["cap_violations"] == 1 and arm in g["unsafe_arms"]


def test_safety_gate_nan_counter_is_an_error(x):
    f = _gate_frame()
    f.loc[3, "cap_violations"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        x.safety_gate(f)
    f = _gate_frame()
    f.loc[3, "gamma_violations"] = float("nan")  # reported, not part of the gate
    assert x.safety_gate(f)["ok"] is True
    f = _gate_frame().drop(columns=[]).copy()
    f = f[f["mode"] != "O3"]
    with pytest.raises(ValueError):  # a mode is missing
        x.safety_gate(f)


# ------------------------------------------------------------------------------------------------ dry run
def test_dryrun_writes_arm6_apart_and_reproduces(x, tmp_path, capsys):
    out = make_dry(x, tmp_path)
    man = json.loads((out / "manifest.json").read_text())
    assert man["completed"] is True and man["failed"] is False and man["reproduction_passed"] is True
    assert man["full_dryrun"] is True and man["seeds"] == DRY and man["n_jobs"] == 60
    assert man["script_sha256"] == x._sha(ROOT / "scripts" / "r1_u_test.py") and man["workers"] == 4
    per = pd.read_csv(out / "per_episode.csv")
    assert set(per["arm"]) == set(ARMS) - {MG} and len(per) == (60 - 12) * 100
    arm6_dir = out / man["arm6_dir"]
    assert "do_not_inspect" in man["arm6_dir"].lower() and arm6_dir.is_dir()
    arm6 = pd.read_csv(arm6_dir / "mappo_gru_rows.csv")
    assert set(arm6["arm"]) == {MG} and len(arm6) == 12 * 100
    assert len(list(arm6_dir.rglob("*.csv"))) == 1 + 12  # combined file and one file per job
    is6 = re.compile(r"(?<![A-Za-z-])MAPPO-GRU")  # not the "MAPPO-GRU" inside "PD-ES-MAPPO-GRU"
    outside = [p for p in out.rglob("*") if p.is_file() and arm6_dir not in p.parents and p.name != "manifest.json"]
    assert outside and not [p for p in outside if is6.search(p.name) or is6.search(p.read_text(errors="ignore"))]
    assert not is6.search(json.dumps({k: v for k, v in man.items() if k not in ("arms", "arm6_dir")}))
    assert not is6.search(capsys.readouterr().out)
    cnt = pd.read_csv(out / "counters.csv")
    assert len(cnt) == 24 and set(cnt["arm"]) == {M3, M3U}


def test_dryrun_mismatch_with_stored_rows_fails_and_is_not_freezable(x, tmp_path, world):
    refs = fake_refs(x)
    refs[M3U]["stored"].loc[5, "ws"] += 1e-12
    out = tmp_path / "dry"
    with pytest.raises(x.ReproductionError):
        x.dryrun(out, DRY, runner=make_fake(), references=refs, workers=4)
    man = json.loads((out / "manifest.json").read_text())
    assert man["failed"] is True and man["completed"] is False and man["reproduction_passed"] is False
    root, files = world
    with pytest.raises(ValueError, match="dry run"):
        build(x, tmp_path / "f.json", out, fake_git(), root=root, files=files)


def test_dryrun_checks_every_reference_field_and_missing_rows(x, tmp_path):
    refs = fake_refs(x)
    refs[PD]["stored"].loc[2, "violations"] += 1
    with pytest.raises(x.ReproductionError):
        x.dryrun(tmp_path / "d1", DRY, runner=make_fake(), references=refs, workers=4)
    refs = fake_refs(x)
    refs[PACED]["stored"] = refs[PACED]["stored"].iloc[:-1]  # a row that the run has and the store lacks
    with pytest.raises(x.ReproductionError):
        x.dryrun(tmp_path / "d2", DRY, runner=make_fake(), references=refs, workers=4)
    refs = fake_refs(x)  # arm 7 is compared in the stored fields only: other columns may differ
    refs[PD]["stored"]["window_success_E"] = 123.0
    x.dryrun(tmp_path / "d3", DRY, runner=make_fake(), references=refs, workers=4)


def test_dryrun_partial_seeds_is_not_a_full_dryrun(x, tmp_path):
    out = tmp_path / "d"
    x.dryrun(out, [2000, 2001], runner=make_fake(), references=fake_refs(x), workers=2)
    man = json.loads((out / "manifest.json").read_text())
    assert man["full_dryrun"] is False and man["completed"] is True
    with pytest.raises(FileExistsError):
        x.dryrun(out, [2000], runner=make_fake(), references=fake_refs(x), workers=2)
    for bad in ([9100], [5000], [1000], TEST):
        with pytest.raises(ValueError):
            x.dryrun(tmp_path / "d9", bad, runner=make_fake(), references=fake_refs(x))
        assert not (tmp_path / "d9").exists()


# ------------------------------------------------------------------------------------------------ record
def test_record_roundtrip_and_refusals(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path)
    out = tmp_path / "rec" / "frozen.json"
    rec = build(x, out, dry, fake_git(), root=root, files=files)
    assert rec["V"] == 0.01 and rec["git_commit"] == "abc" and rec["workers"] == 4 and rec["cores"] == "12-19"
    assert rec["arms"] == list(ARMS) and rec["modes"] == list(MODES) and rec["test_seeds"] == [9100, 9199]
    assert rec["thresholds"] == {"pause_c": 75, "resume_c": 65, "battery_pause_pct": 10, "min_ram_mb": 300,
                                 "dryrun_max_c": 85, "target_c": 90}
    assert set(rec["files_sha256"]) == set(files) and Path(rec["dryrun"]["dir"]).is_absolute()
    assert {"manifest_sha256", "per_episode_sha256", "arm6_rows_sha256"} <= set(rec["dryrun"])
    x.verify_record(out, fake_git(), root=root, files=files)
    with pytest.raises(FileExistsError):
        build(x, out, dry, fake_git(), root=root, files=files)
    with pytest.raises(ValueError, match="modified"):
        build(x, tmp_path / "r2.json", dry, fake_git(dirty=" M f"), root=root, files=files)
    with pytest.raises(ValueError, match="git_commit"):
        x.verify_record(out, fake_git(head="zzz"), root=root, files=files)
    (root / "b.txt").write_text("changed")
    with pytest.raises(ValueError, match="b.txt"):
        x.verify_record(out, fake_git(), root=root, files=files)
    (root / "b.txt").write_text("b.txt")
    x.verify_record(out, fake_git(), root=root, files=files)
    (dry / "per_episode.csv").write_text("changed")  # dry-run file changed after the freeze
    with pytest.raises(ValueError, match="dry"):
        x.verify_record(out, fake_git(), root=root, files=files)


def test_record_refuses_bad_dryruns(x, world, tmp_path):
    root, files = world
    good = make_dry(x, tmp_path, "good")
    man = json.loads((good / "manifest.json").read_text())

    def variant(name, **upd):
        d = tmp_path / name
        import shutil
        shutil.copytree(good, d)
        (d / "manifest.json").write_text(json.dumps({**man, **upd}))
        return d

    for name, upd in (("incomplete", {"completed": False}), ("failed", {"failed": True}),
                      ("repro", {"reproduction_passed": False}), ("partial", {"full_dryrun": False}),
                      ("script", {"script_sha256": "0" * 64}), ("seeds", {"seeds": [2000, 2099]}), ("seeds2", {"seeds": DRY[:-1]}),
                      ("jobs", {"n_jobs": 59}), ("workers", {"workers": 3}), ("arms", {"arms": list(ARMS[:-1])})):
        with pytest.raises(ValueError):
            build(x, tmp_path / f"{name}.json", variant(name, **upd), fake_git(), root=root, files=files)
    with pytest.raises(FileNotFoundError):
        build(x, tmp_path / "nodir.json", tmp_path / "nodir", fake_git(), root=root, files=files)
    d = variant("noarm6")
    import shutil
    shutil.rmtree(d / man["arm6_dir"])
    with pytest.raises((ValueError, FileNotFoundError)):
        build(x, tmp_path / "noarm6.json", d, fake_git(), root=root, files=files)


def test_cool_log_is_required_and_checked(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path)
    d = Path(dry).resolve()

    def attempt(name, **kw):
        log = write_cool_log(tmp_path / f"{name}.log", **{"dry": d, **kw})
        return build(x, tmp_path / f"{name}.json", dry, fake_git(), root=root, files=files, cool_log=log)

    with pytest.raises(ValueError, match="cool"):
        build(x, tmp_path / "none.json", dry, fake_git(), root=root, files=files, cool_log=None)
    rec = attempt("ok", mx=85.0)
    assert rec["dryrun"]["max_temp_c"] == 85.0 and rec["dryrun"]["cool_log_sha256"] == x._sha(tmp_path / "ok.log")
    with pytest.raises(ValueError, match="85"):
        attempt("hot", mx=85.1)
    for name, kw in (("other_dir", {"dry": tmp_path / "other"}), ("workers2", {"workers": 2}),
                     ("pause", {"pause": 70}), ("resume", {"resume": 60}), ("cpus", {"cpus": "0-19"}),
                     ("exit", {"code": 1}), ("nocmd", {"cmd": "venv/bin/python something.py"}),
                     ("extra_start", {"extra": "2026 START cpus=12-19 pause_c=75 resume_c=65 cmd=x\n"}),
                     ("extra_end", {"extra": "2026 END exit_code=0 max_temp_c=1.0\n"})):
        with pytest.raises(ValueError):
            attempt(name, **kw)
    (tmp_path / "bad.log").write_text("nothing\n")
    with pytest.raises(ValueError):
        build(x, tmp_path / "bad.json", dry, fake_git(), root=root, files=files, cool_log=tmp_path / "bad.log")
    # a relative path of the dry-run folder is accepted when it resolves to the folder
    rel = write_cool_log(tmp_path / "rel.log", d, cmd=f"python scripts/r1_u_test.py dryrun --out {d} --workers 4")
    build(x, tmp_path / "rel.json", dry, fake_git(), root=root, files=files, cool_log=rel)
    # the record keeps the log: changing it afterwards breaks verification
    x.verify_record(tmp_path / "ok.json", fake_git(), root=root, files=files)
    (tmp_path / "ok.log").write_text((tmp_path / "ok.log").read_text() + "\n")
    with pytest.raises(ValueError):
        x.verify_record(tmp_path / "ok.json", fake_git(), root=root, files=files)


def test_dryrun_is_bound_to_the_code(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path)
    man = json.loads((dry / "manifest.json").read_text())
    assert man["git_commit"] == "abc" and man["git_clean"] is True and set(man["files_sha256"]) == set(files)
    assert man["files_sha256"]["a.txt"] == x._sha(root / "a.txt")
    dirty = make_dry(x, tmp_path, "dirty", git=fake_git(dirty=" M f"))
    assert json.loads((dirty / "manifest.json").read_text())["git_clean"] is False
    with pytest.raises(ValueError, match="dry run"):
        build(x, tmp_path / "d.json", dirty, fake_git(), root=root, files=files)
    with pytest.raises(ValueError, match="git_commit"):  # HEAD moved since the dry run
        build(x, tmp_path / "h.json", dry, fake_git(head="zzz", tag="zzz"), root=root, files=files)
    (root / "a.txt").write_text("changed")
    with pytest.raises(ValueError, match="a.txt"):
        build(x, tmp_path / "f.json", dry, fake_git(), root=root, files=files)


def test_default_file_list_hashes_all_of_src(x):
    src = {str(p.relative_to(ROOT)) for p in (ROOT / "src" / "uavmec").rglob("*.py")}
    assert src and src <= set(x.FILES)
    assert not [f for f in x.FILES if "__pycache__" in f]


def test_default_file_list_has_required_inputs(x):
    f = set(x.FILES)
    for i in range(3):
        for d in ("results/r1_m3_train_2026-12-14/seed", "results/r1_ext_train_2026-12-15/unbounded_seed",
                  "results/r1_ext_train_2026-12-15/mappo_gru_seed", "results/f2_runs_2026-12-02/fast_loop_gru_seed"):
            assert f"{d}{i}/final.pt" in f and f"{d}{i}/manifest.json" in f
        assert f"results/f2_eval_2026-12-02/eval_fast_loop_gru_seed{i}.json" in f
    for p in ("scripts/r1_u_test.py", "scripts/run_cool.sh", "scripts/r1_ext_val.py", "scripts/r1_test.py",
              "scripts/r1_analyse.py", "scripts/f3_analyse.py", "configs/lin2025_v3_3.yaml",
              "results/r1_supp_compare_2026-12-15/per_episode.csv",
              "results/r1_ext_ablation_2026-12-15/per_episode.csv",
              "results/r1_ext_lyapunov_2026-12-15/per_episode.csv", "src/uavmec/agents/res_ablation.py",
              "src/uavmec/baselines/lyapunov.py"):
        assert p in f, p
    assert all((ROOT / p).is_file() for p in f)
    assert len(f) == len(x.FILES)


# ------------------------------------------------------------------------------------------------ run
@pytest.fixture
def ready(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path)
    fz = tmp_path / "frozen" / "frozen.json"
    build(x, fz, dry, fake_git(), root=root, files=files)
    return {"fz": fz, "root": root, "files": files, "marker": tmp_path / "marker" / "OPENED.json",
            "out": tmp_path / "out"}


def go(x, r, **kw):
    a = {"out": r["out"], "seeds": TEST, "final_test": True, "frozen": r["fz"], "runner": make_fake(),
         "git": fake_git(), "root": r["root"], "files": r["files"], "marker": r["marker"]}
    a.update(kw)
    return x.run(**a)


def test_final_run_ok_marker_first_and_outputs(x, ready):
    seen = []
    base = make_fake()

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            seen.append((ready["marker"].is_file(), len(list((ready["out"] / "jobs").glob("*.csv")))))
        return base(arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    assert res["completed"]
    assert len(seen) == 60 and all(m for m, _n in seen)  # marker exists before the first episode
    assert [n for _m, n in seen[:3]] == [0, 1, 2]  # one job file per finished job
    df = pd.read_csv(ready["out"] / "per_episode.csv")
    assert len(df) == 6000 and list(df.columns) == COLS and set(df["arm"]) == set(ARMS)
    assert sorted(df["seed"].unique()) == TEST
    assert list(df["arm"].map(ARMS.index)) == sorted(df["arm"].map(ARMS.index))  # job order
    cnt = pd.read_csv(ready["out"] / "counters.csv")
    assert len(cnt) == 24 and set(cnt["arm"]) == {M3, M3U}
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["completed"] and man["final_test"] and man["V"] == 0.01 and man["llm_client"] == "none"
    assert man["arms"] == list(ARMS) and man["seeds"] == TEST and man["n_rows"] == 6000
    assert man["workers"] == 4 and man["voided"] is False and man["record_sha256"] and man["git_commit"] == "abc"
    mk = json.loads(ready["marker"].read_text())
    assert mk["out"] == str(ready["out"].resolve()) and mk["voided"] is False and mk["completed"] is True
    assert not ready["marker"].is_relative_to(ready["out"])
    assert not list(ready["out"].glob("*.tmp"))


def test_marker_makes_second_run_impossible(x, ready, tmp_path):
    go(x, ready)
    with pytest.raises(FileExistsError, match="marker|opened"):
        go(x, ready, out=tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_each_guard_refuses_before_marker(x, ready):
    cases = [{"seeds": TEST[:-1]}, {"seeds": [2000]}, {"seeds": [9000, *TEST[1:]]}, {"git": fake_git(tag=None)},
             {"git": fake_git(dirty=" M f")}, {"git": fake_git(head="abc", tag="def")}, {"final_test": False},
             {"frozen": None}]
    for kw in cases:
        with pytest.raises(ValueError):
            go(x, ready, **kw)
        assert not ready["marker"].exists() and not ready["out"].exists(), kw


def test_record_mismatch_refuses_before_marker(x, ready):
    (ready["root"] / "a.txt").write_text("changed after freeze")
    with pytest.raises(ValueError):
        go(x, ready)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_existing_output_dir_and_marker(x, ready):
    ready["out"].mkdir()
    with pytest.raises(FileExistsError):
        go(x, ready)
    assert not ready["marker"].exists()
    ready["out"].rmdir()
    ready["marker"].parent.mkdir(parents=True)
    ready["marker"].write_text('{"old": true}')
    with pytest.raises(FileExistsError):
        go(x, ready)
    assert json.loads(ready["marker"].read_text()) == {"old": True} and not ready["out"].exists()


def test_probe_runs_every_job_on_seed_1000_before_marker(x, ready):
    seen, base = [], make_fake()

    def runner(arm, mode, seeds, ck):
        seen.append((arm, mode, ck, list(seeds), ready["marker"].exists(), ready["out"].exists()))
        return base(arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    probe = [s for s in seen if s[3] == [1000]]
    assert len(probe) == 60 and [p[:3] for p in probe] == x.plan(x.ARMS, x.MODES)
    assert not any(p[4] or p[5] for p in probe) and seen[:60] == probe


def test_probe_failures_stop_before_marker(x, ready):
    base = make_fake()

    def boom(arm, mode, seeds, ck):
        if (arm, mode) == (LYAP, "O2"):
            raise RuntimeError("cannot build")
        return base(arm, mode, seeds, ck)

    def win(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        if arm == PD and mode == "O1":
            df.loc[0, "window_n_E"] = 7
        return df, c

    def nan(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        df.loc[0, "ws"] = float("nan")
        return df, c

    def noseed(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        return df.iloc[:0], c

    def nocnt(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        return df, (None if arm == M3U else c)

    for runner, exc in ((boom, RuntimeError), (win, ValueError), (nan, ValueError), (noseed, ValueError),
                        (nocnt, ValueError)):
        with pytest.raises(exc):
            go(x, ready, runner=runner)
        assert not ready["marker"].exists() and not ready["out"].exists()


def test_disk_and_probe_file_checks(x, ready, monkeypatch):
    monkeypatch.setattr(x, "MIN_FREE_BYTES", 1 << 62)
    with pytest.raises(OSError, match="disk"):
        go(x, ready)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_voided_from_the_start_and_cleared_on_completion(x, ready):
    base, states = make_fake(), []

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST and not states:
            states.append((json.loads((ready["out"] / "manifest.json").read_text()),
                           json.loads(ready["marker"].read_text())))
        return base(arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    man, mk = states[0]
    assert man["voided"] is True and man["completed"] is False and mk["voided"] is True and mk["completed"] is False
    assert json.loads((ready["out"] / "manifest.json").read_text())["voided"] is False


def test_crash_after_marker_voids_the_run(x, ready, tmp_path):
    base, n = make_fake(), {"i": 0}

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            n["i"] += 1
            if n["i"] == 4:
                raise RuntimeError("boom")
        return base(arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    assert res["completed"] is False
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["completed"] is False and man["voided"] is True
    assert "boom" in (ready["out"] / "errors.txt").read_text()
    assert len(list((ready["out"] / "jobs").glob("*.csv"))) == 3
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and "boom" in mk["error"]
    with pytest.raises(FileExistsError):
        go(x, ready, out=tmp_path / "again")


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_is_recorded_and_reraised(x, ready, exc):
    base, n = make_fake(), {"i": 0}

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            n["i"] += 1
            if n["i"] == 3:
                raise exc()
        return base(arm, mode, seeds, ck)

    with pytest.raises(exc):
        go(x, ready, runner=runner)
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["voided"] is True and man["completed"] is False
    assert json.loads(ready["marker"].read_text())["voided"] is True
    assert (ready["out"] / "errors.txt").is_file()


def test_sigterm_becomes_systemexit_during_run(x, ready):
    base, n = make_fake(), {"i": 0}

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST:
            n["i"] += 1
            if n["i"] == 2:
                os.kill(os.getpid(), signal.SIGTERM)
        return base(arm, mode, seeds, ck)

    old = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit):
        go(x, ready, runner=runner)
    assert signal.getsignal(signal.SIGTERM) == old
    assert json.loads(ready["marker"].read_text())["voided"] is True


@pytest.mark.parametrize("fail_on", ["manifest", "marker"])
def test_failure_in_completion_voids_both_files(x, ready, monkeypatch, fail_on):
    real, n = x._atomic_write, {"manifest": 0, "marker": 0}

    def flaky(path, text):
        key = "manifest" if Path(path).name == "manifest.json" else "marker"
        n[key] += 1
        if key == fail_on and "\"completed\": true" in text:
            raise OSError("disk full")
        return real(path, text)

    monkeypatch.setattr(x, "_atomic_write", flaky)
    res = go(x, ready)
    assert res["completed"] is False
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and mk["completed"] is False
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["voided"] is True and man["completed"] is False


def test_marker_open_failure_and_relative_out(x, ready, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    res = go(x, ready, out=Path("rel_out"))
    assert res["completed"]
    mk = json.loads(ready["marker"].read_text())
    assert Path(mk["out"]).is_absolute() and mk["out"] == str((tmp_path / "rel_out").resolve())
    assert Path(json.loads((tmp_path / "rel_out" / "manifest.json").read_text())["out"]).is_absolute()


def test_atomic_write_keeps_old_content_on_failure(x, tmp_path, monkeypatch):
    p = tmp_path / "f.json"
    p.write_text("old")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(OSError):
        x._atomic_write(p, "new")
    assert p.read_text() == "old"


# ------------------------------------------------------------------------------------------------ analysis
def finished(x, ready, **fake_kw):
    res = go(x, ready, runner=make_fake(**fake_kw))
    assert res["completed"]
    return ready["out"]


def analyse(x, ready, tmp_path, name="an"):
    return x.analyse_run(ready["out"], tmp_path / name, marker=ready["marker"])


def true_diff(arm_a, arm_b, off, which, modes, window=False):
    d = []
    for m in modes:
        for s in TEST:
            if window and m != "nominal" and s % 10 == 0:
                continue
            d.append(_gen(arm_a, m, s, off, which) - _gen(arm_b, m, s, off, which))
    return float(np.mean(d))


OFF_PASS = {M3U: {"ws": 0.06, "E": 0.04}, M3: {"ws": 0.02, "E": 0.02}, PACED: {"ws": 0.0, "E": 0.0},
            M2: {"ws": 0.0, "E": 0.03}, MG: {"ws": 0.0, "E": 0.0}, PD: {"ws": 0.0, "E": 0.0}, LYAP: {"ws": 0.0, "E": 0.0}}


def test_analyse_known_answer_all_pass(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    rep = analyse(x, ready, tmp_path)
    assert rep["hypotheses"]["order"] == ["H-U1", "H-U2", "H-U3"]
    h = rep["hypotheses"]
    assert [h[k]["claimed"] for k in h["order"]] == [True, True, True]
    assert h["H-U1"]["ws"]["mean"] == pytest.approx(true_diff(M3U, M2, OFF_PASS, "ws", ["nominal"]), abs=1e-12)
    assert h["H-U1"]["emergency"]["mean"] == pytest.approx(true_diff(M3U, M2, OFF_PASS, "E", ["nominal"]), abs=1e-12)
    assert h["H-U2"]["ws"]["mean"] == pytest.approx(true_diff(M3U, M3, OFF_PASS, "ws", ["nominal"]), abs=1e-12)
    assert h["H-U3"]["ws"]["mean"] == pytest.approx(true_diff(M3U, PACED, OFF_PASS, "ws", ["nominal"]), abs=1e-12)
    assert rep["safety_gate"]["ok"] is True
    assert any("main method" in t for t in rep["consequences"])
    assert (tmp_path / "an" / "report.json").is_file()
    again = json.loads((tmp_path / "an" / "report.json").read_text())
    assert again["hypotheses"]["H-U1"]["claimed"] is True


def test_analyse_thirty_differences_and_pooled_values(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    rep = analyse(x, ready, tmp_path)
    diffs = rep["differences"]
    assert rep["n_differences"] == 30 and set(diffs) == set(ARMS) - {M3U}
    for arm, d in diffs.items():
        assert set(d) == {"ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood", "window_success_E_ood"}
        assert d["ws_ood"]["n"] == 300
        assert d["ws_ood"]["mean"] == pytest.approx(true_diff(M3U, arm, OFF_PASS, "ws", ["O1", "O2", "O3"]), abs=1e-12)
        assert d["window_success_E_ood"]["mean"] == pytest.approx(
            true_diff(M3U, arm, OFF_PASS, "E", ["O1", "O2", "O3"], window=True), abs=1e-12)
        assert d["window_success_E_ood"]["n_dropped"] == 30  # seeds with s % 10 == 0 in 3 modes
        assert {"ws_ood", "success_E_ood", "window_success_E_ood"} == set(rep["seed_bootstrap"][arm])
    assert "dropped" in rep["pooling_note"]


def test_seed_bootstrap_resamples_whole_seeds(x):
    seeds = list(range(50))
    rows = []
    for arm, scale in (("a", 1.0), ("b", 0.0)):
        for m in ("O1", "O2", "O3"):
            for s in seeds:  # the same per-seed difference in the three modes: whole seeds are correlated
                rows.append([arm, m, "c0", s, scale * np.sin(s), 0.0, 0.0, 4, 0, 0, 0, 0, 0])
    per = pd.DataFrame(rows, columns=COLS)
    sb = x.seed_bootstrap(per, "a", "b", "ws", ["O1", "O2", "O3"], False)
    pooled = x.ra._diff(per, "a", "b", "ws", ["O1", "O2", "O3"], False)
    assert sb["mean"] == pytest.approx(pooled["mean"], abs=1e-12) and sb["n_seeds"] == 50
    assert sb["ci_hi"] - sb["ci_lo"] > 1.4 * (pooled["ci_hi"] - pooled["ci_lo"])
    d = np.array([np.sin(s) for s in seeds])
    idx = np.random.default_rng(0).integers(0, 50, size=(10000, 50))
    lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    assert sb["ci_lo"] == pytest.approx(lo, abs=1e-12) and sb["ci_hi"] == pytest.approx(hi, abs=1e-12)


def test_analyse_claim_chain_h_u1_fails(x, ready, tmp_path):
    off = {**OFF_PASS, M3U: {"ws": 0.03, "E": 0.04}, M3: {"ws": 0.0, "E": 0.0}, M2: {"ws": 0.0, "E": 0.0}}
    off[M3U] = {"ws": 0.01, "E": 0.04}  # +1 pp over M3' and M2: H-U1 fails (< 2.5), H-U2 passes
    finished(x, ready, off=off)
    rep = analyse(x, ready, tmp_path)
    h = rep["hypotheses"]
    assert h["H-U1"]["passes"] is False and h["H-U2"]["passes"] is True
    assert [h[k]["claimed"] for k in h["order"]] == [False, False, False]
    assert any("M3' stays the main method" in t for t in rep["consequences"])


def test_analyse_unsafe_arm_claims_nothing(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS, viol={M3U: 1})
    rep = analyse(x, ready, tmp_path)
    assert rep["safety_gate"]["ok"] is False and M3U in rep["safety_gate"]["unsafe_arms"]
    assert [rep["hypotheses"][k]["passes"] for k in rep["hypotheses"]["order"]] == [True, True, True]
    assert [rep["hypotheses"][k]["claimed"] for k in rep["hypotheses"]["order"]] == [False, False, False]
    assert any("unsafe" in t for t in rep["consequences"])


def test_analyse_nan_counter_is_error(x, ready, tmp_path):
    base = make_fake(off=OFF_PASS)

    def runner(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        if arm == M3 and mode == "O3" and list(seeds) == TEST:
            df.loc[2, "reserved_violations"] = float("nan")
        return df, c

    assert go(x, ready, runner=runner)["completed"]
    with pytest.raises(ValueError, match="NaN"):
        analyse(x, ready, tmp_path)
    assert not (tmp_path / "an").exists() or not (tmp_path / "an" / "report.json").exists()


def test_recurrent_statement(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    rep = analyse(x, ready, tmp_path)
    r = rep["recurrent_statement"]
    assert r["holds"] is True and "not explained by a recurrent network or a longer training" in r["text"]
    assert set(r["per_arm"]) == {MG, PD}
    off = {**OFF_PASS, MG: {"ws": 0.07, "E": 0.0}}  # MAPPO-GRU as good as the main method in WS
    ready2 = {**ready, "out": tmp_path / "out_b", "marker": tmp_path / "m2" / "o.json"}
    go(x, ready2, runner=make_fake(off=off))
    rep2 = x.analyse_run(ready2["out"], tmp_path / "an2", marker=ready2["marker"])
    assert rep2["recurrent_statement"]["holds"] is False
    assert "NOT written" in rep2["recurrent_statement"]["text"]


def test_per_checkpoint_means_and_shield_counts(x, ready, tmp_path):
    base = make_fake(off=OFF_PASS)

    def runner(arm, mode, seeds, ck):
        df, c = base(arm, mode, seeds, ck)
        if c is not None and mode == "O2":
            c = {**c, "n_shield_changed": int(ck[-1]) + 1, "n_above_cap": 2}
        return df, c

    go(x, ready, runner=runner)
    rep = analyse(x, ready, tmp_path)
    pc = rep["per_checkpoint"]
    cell = pc[M3U]["O1"]["results/r1_ext_train_2026-12-15/unbounded_seed1"]
    assert cell["ws"] == pytest.approx(np.mean([_gen(M3U, "O1", s, OFF_PASS, "ws") for s in TEST]), abs=1e-12)
    assert set(pc[M2]["nominal"]) == {"-"} and len(pc[MG]["O3"]) == 3
    sc = rep["shield_counts"]
    assert set(sc) == {M3, M3U} and set(sc[M3]) == set(MODES)
    assert sc[M3U]["O2"]["results/r1_ext_train_2026-12-15/unbounded_seed2"]["n_shield_changed"] == 3
    assert sc[M3U]["nominal"]["results/r1_ext_train_2026-12-15/unbounded_seed0"] == {
        "n_actions": 10, "n_shield_changed": 0, "n_above_cap": 0}
    assert rep["shield_totals"][M3U]["O2"]["n_shield_changed"] == 1 + 2 + 3
    assert rep["shield_totals"][M3]["nominal"]["n_actions"] == 30


def test_analyse_refuses_partial_or_wrong_data(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    pe = ready["out"] / "per_episode.csv"
    good = pd.read_csv(pe)
    for name, bad in (("seeds", good[good["seed"] != 9150]), ("arm", good[good["arm"] != PD]),
                      ("ck", good[~((good["arm"] == MG) & good["checkpoint"].str.endswith("seed2"))]),
                      ("dup", pd.concat([good, good.iloc[:1]]))):
        bad.to_csv(pe, index=False)
        with pytest.raises(ValueError):
            analyse(x, ready, tmp_path, name)
        assert not (tmp_path / name).exists()
    seeded = good.copy()
    seeded.loc[0, "seed"] = 9000
    seeded.to_csv(pe, index=False)
    with pytest.raises(ValueError):
        analyse(x, ready, tmp_path, "s2")
    good.to_csv(pe, index=False)
    analyse(x, ready, tmp_path, "ok")
    with pytest.raises(FileExistsError):
        analyse(x, ready, tmp_path, "ok")


def test_analyse_needs_complete_unvoided_run_and_matching_marker(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    man_p, mk_p = ready["out"] / "manifest.json", ready["marker"]
    man, mk = json.loads(man_p.read_text()), json.loads(mk_p.read_text())

    def put(m=None, k=None):
        man_p.write_text(json.dumps(m if m is not None else man))
        mk_p.write_text(json.dumps(k if k is not None else mk))

    cases = {"man_void": ({**man, "voided": True}, None), "man_incomplete": ({**man, "completed": False}, None),
             "mk_void": (None, {**mk, "voided": True}), "mk_incomplete": (None, {**mk, "completed": False}),
             "mk_other_out": (None, {**mk, "out": "/somewhere/else"}),
             "mk_other_record": (None, {**mk, "record_sha256": "0" * 64}),
             "smoke": ({**man, "final_test": False}, None)}
    for name, (m, k) in cases.items():
        put(m, k)
        with pytest.raises(ValueError):
            analyse(x, ready, tmp_path, name)
    put()
    mk_p.unlink()
    with pytest.raises(ValueError):
        analyse(x, ready, tmp_path, "nomk")
    mk_p.write_text("not json")
    with pytest.raises(ValueError):
        analyse(x, ready, tmp_path, "badmk")
    put()
    analyse(x, ready, tmp_path, "fine")


# ------------------------------------------------------------------------------------------------ real code (small)
def test_parallel_equals_serial_and_child_failure_voids(x, tmp_path):
    jobs = [(M2, "nominal", "-"), (PACED, "O1", "-"), (LYAP, "nominal", "-")]
    seeds = [2000, 2001]

    def collect(workers, **kw):
        got = {}
        x.execute(jobs, seeds, "dryrun", workers, lambda i, df, c: got.__setitem__(i, (df, c)), **kw)
        return got

    serial, par = collect(1), collect(2)
    assert sorted(serial) == sorted(par) == [0, 1, 2]
    for i in range(3):
        pd.testing.assert_frame_equal(serial[i][0], par[i][0], check_exact=True)
        assert serial[i][1] == par[i][1] is None or serial[i][1] == par[i][1]
    assert list(serial[0][0].columns) == COLS and list(serial[0][0]["seed"]) == seeds
    with pytest.raises(RuntimeError, match="injected"):
        collect(2, fail_arm=PACED)
    with pytest.raises(RuntimeError, match="injected"):
        collect(1, fail_arm=PACED)
    with pytest.raises(ValueError):  # the child refuses the seeds, whatever the parent did
        x.execute(jobs[:1], [9100], "dryrun", 2, lambda *a: None)


def test_m3_counted_path_gives_the_stored_path_rows(x):
    """arm 2 is evaluated through the ablation class so that its shield counters exist: same rows as the stored path."""
    ck = x.rt.M3_RUNS[0]
    if not (ROOT / ck / "final.pt").is_file():
        pytest.skip("no M3' checkpoint")
    seeds = [1000, 1001]
    a, cnt = x._counted_rows(M3, "nominal", seeds, ck)
    idx = x.rt.load_selection(x.rt.SELECTION)
    b = pd.DataFrame([x.rt.normalise(r, M3, "nominal", ck)
                      for r in x.rt._residual_rows(M3, "nominal", seeds, ck, x.rt.THRESHOLDS, idx, ROOT)],
                     columns=list(x.rt.COLUMNS))
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert cnt["n_actions"] > 0 and cnt["n_shield_changed"] >= 0 and set(cnt) >= {"n_above_cap"}


def test_dryrun_real_smoke_two_seeds(x, tmp_path):
    """The real code path of the dry run for the cheap arms on 2000-2001 (no value printed or looked at)."""
    out = tmp_path / "smoke"
    x.dryrun(out, [2000, 2001], workers=2, arms=(M2, PACED, LYAP), modes=("nominal",))
    man = json.loads((out / "manifest.json").read_text())
    assert man["completed"] and man["reproduction_passed"] and man["full_dryrun"] is False
    assert man["reproduction"][M2]["rows"] == 2 and man["reproduction"][LYAP]["rows"] == 2
    assert not x.MARKER.exists()


# ------------------------------------------------------------------------------------------------ run_cool.sh
class Rig:
    """Fake sysfs and a launcher process. Temperatures in millidegrees, RAM in kB."""

    def __init__(self, tmp, mains=1, cap=80, temp=50000, mem=4_000_000):
        self.tmp = tmp
        self.th, self.pw, self.mem = tmp / "thermal", tmp / "power", tmp / "meminfo"
        for n, t in (("thermal_zone0", "acpitz"), ("thermal_zone1", "x86_pkg_temp"), ("thermal_zone2", "iwlwifi_1")):
            (self.th / n).mkdir(parents=True)
            (self.th / n / "type").write_text(t + "\n")
            (self.th / n / "temp").write_text("99000\n" if n != "thermal_zone1" else f"{temp}\n")
        for n, t in (("AC0", "Mains"), ("BAT0", "Battery"), ("usb", "USB")):
            (self.pw / n).mkdir(parents=True)
            (self.pw / n / "type").write_text(t + "\n")
        (self.pw / "AC0" / "online").write_text(f"{mains}\n")
        (self.pw / "usb" / "online").write_text("1\n")
        (self.pw / "BAT0" / "capacity").write_text(f"{cap}\n")
        self.set_mem(mem)
        self.log = tmp / "cool.log"
        self.env = {**os.environ, "COOL_THERMAL_ROOT": str(self.th), "COOL_POWER_ROOT": str(self.pw),
                    "COOL_MEMINFO": str(self.mem), "COOL_INTERVAL": "0.1"}
        self.proc = None

    def set_temp(self, milli):
        (self.th / "thermal_zone1" / "temp").write_text(f"{milli}\n")

    def set_mem(self, kb):
        self.mem.write_text(f"MemTotal: 16000000 kB\nMemFree: 1 kB\nMemAvailable: {kb} kB\n")

    def start(self, cmd, extra=(), **kw):
        self.proc = subprocess.Popen(["bash", str(COOL), "--log", str(self.log), *extra, "--", *cmd], env=self.env,
                                     stdout=open(self.tmp / "o.txt", "w"),  # noqa: SIM115
                                     stderr=open(self.tmp / "e.txt", "w"), **kw)  # noqa: SIM115  # files, not pipes: grandchildren would keep a pipe open
        return self.proc

    def run(self, cmd, extra=(), timeout=30):
        p = self.start(cmd, extra)
        p.wait(timeout=timeout)
        return p.returncode, (self.tmp / "o.txt").read_text(), (self.tmp / "e.txt").read_text()

    def logtext(self):
        return self.log.read_text() if self.log.exists() else ""


def wait_for(cond, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


def pids_file_cmd(path):
    """A command with a child and a grandchild; the pids are written to `path`."""
    return ["bash", "-c", f"sleep 60 & sleep 60 & echo $$ $(jobs -p) > {path}; wait"]


def read_pids(path):
    return [int(p) for p in Path(path).read_text().split()] if Path(path).exists() and Path(path).read_text() else []


def killall(pids):
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_cool_exists_and_exit_code_and_log(tmp_path):
    assert COOL.is_file() and os.access(COOL, os.R_OK)
    r = Rig(tmp_path)
    code, _o, _e = r.run(["bash", "-c", "exit 7"])
    assert code == 7
    code, _o, _e = r.run(["true"])
    assert code == 0
    txt = r.logtext()
    assert txt.count("START") == 2 and "END exit_code=7" in txt and "END exit_code=0" in txt
    assert re.search(r"max_temp_c=50(\.0)?", txt)  # 50 C zone x86_pkg_temp, not the 99 C of the other zones
    assert "cpus=12-19" in txt and "pause_c=75" in txt and "resume_c=65" in txt and "min_ram_mb=300" in txt


def test_cool_pins_cores_nice_and_single_thread(tmp_path):
    r = Rig(tmp_path)
    out = tmp_path / "env.txt"
    script = (f"grep Cpus_allowed_list /proc/self/status > {out}; nice >> {out}; "
              f"echo $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS >> {out}")
    code, _o, _e = r.run(["bash", "-c", script])
    assert code == 0
    lines = out.read_text().split("\n")
    assert lines[0].split()[-1] == "12-19" and lines[1].strip() == "10" and lines[2].split() == ["1", "1", "1"]


def test_cool_refuses_without_mains_and_battery_only_for_dryrun(tmp_path):
    r = Rig(tmp_path, mains=0)
    code, _o, _e = r.run(["true"])
    assert code == 3 and "mains" in (r.logtext() + _e).lower()
    for cmd in (["true", "run", "--final-test"], ["true", "run"], ["true"], ["true", "dryrun", "run"]):
        code, _o, _e = r.run(cmd, extra=("--allow-battery",))
        assert code != 0, cmd
    marker = tmp_path / "ran.txt"
    code, _o, _e = r.run(["bash", "-c", f"echo ok > {marker}", "dryrun"], extra=("--allow-battery",))
    assert code == 0 and marker.read_text().strip() == "ok"


def test_cool_refuses_when_no_package_sensor(tmp_path):
    r = Rig(tmp_path)
    (r.th / "thermal_zone1" / "type").write_text("other\n")
    code, _o, _e = r.run(["true"])
    assert code == 4


def test_cool_pauses_at_75_resumes_at_65_with_hysteresis_and_whole_tree(tmp_path):
    r = Rig(tmp_path)
    pidf, other = tmp_path / "pids", subprocess.Popen(["sleep", "60"])
    try:
        p = r.start(pids_file_cmd(pidf))
        assert wait_for(lambda: len(read_pids(pidf)) == 3)
        tree = read_pids(pidf)
        r.set_temp(74000)
        time.sleep(0.5)
        assert all(state(t) != "T" for t in tree)
        r.set_temp(75000)  # exactly 75 pauses
        assert wait_for(lambda: all(state(t) == "T" for t in tree))
        assert state(other.pid) != "T"  # only the own process tree is touched
        r.set_temp(70000)
        time.sleep(0.6)
        assert all(state(t) == "T" for t in tree)  # hysteresis: still paused at 70
        r.set_temp(66000)
        time.sleep(0.4)
        assert all(state(t) == "T" for t in tree)
        r.set_temp(65000)  # exactly 65 resumes
        assert wait_for(lambda: all(state(t) != "T" for t in tree))
        r.set_temp(80000)
        assert wait_for(lambda: all(state(t) == "T" for t in tree))
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=20)
        txt = r.logtext()
        assert txt.count("PAUSE") == 2 and txt.count("RESUME") == 1 and "reason=temp" in txt
        assert re.search(r"max_temp_c=80", txt)
        assert wait_for(lambda: all(state(t) in (None, "Z") for t in tree), 10)  # nothing left behind, stopped or not
    finally:
        killall(read_pids(pidf) + [other.pid])
        other.wait()


def test_cool_pauses_at_10_percent_battery_without_mains(tmp_path):
    r = Rig(tmp_path, mains=0, cap=50)
    pidf = tmp_path / "pids"
    try:
        p = r.start(pids_file_cmd(pidf), extra=("--allow-battery",))
        # not a dryrun command: refused; start again as a dryrun command
        p.wait(timeout=10)
        assert p.returncode != 0
        p = r.start(["bash", "-c", f"sleep 60 & sleep 60 & echo $$ $(jobs -p) > {pidf}; wait", "dryrun"],
                    extra=("--allow-battery",))
        assert wait_for(lambda: len(read_pids(pidf)) == 3)
        tree = read_pids(pidf)
        (r.pw / "BAT0" / "capacity").write_text("11\n")
        time.sleep(0.5)
        assert all(state(t) != "T" for t in tree)
        (r.pw / "BAT0" / "capacity").write_text("10\n")
        assert wait_for(lambda: all(state(t) == "T" for t in tree))
        (r.pw / "AC0" / "online").write_text("1\n")  # mains back
        assert wait_for(lambda: all(state(t) != "T" for t in tree))
        (r.pw / "BAT0" / "capacity").write_text("5\n")  # with mains a low battery does not pause
        time.sleep(0.5)
        assert all(state(t) != "T" for t in tree)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=20)
        assert "reason=battery" in r.logtext()
    finally:
        killall(read_pids(pidf))


def test_cool_terminates_below_300_mb_and_returns_command_code(tmp_path):
    r = Rig(tmp_path)
    pidf = tmp_path / "pids"
    try:
        p = r.start(pids_file_cmd(pidf))
        assert wait_for(lambda: len(read_pids(pidf)) == 3)
        tree = read_pids(pidf)
        r.set_mem(300 * 1024)  # exactly 300 MB is not below
        time.sleep(0.5)
        assert p.poll() is None
        r.set_mem(300 * 1024 - 1)
        p.wait(timeout=30)
        assert p.returncode != 0
        assert "RAM" in r.logtext() and "END exit_code=" in r.logtext()
        assert wait_for(lambda: all(state(t) in (None, "Z") for t in tree), 10)
    finally:
        killall(read_pids(pidf))


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_cool_interrupt_leaves_no_paused_process(tmp_path, sig):
    r = Rig(tmp_path, temp=50000)
    pidf = tmp_path / "pids"
    try:
        p = r.start(pids_file_cmd(pidf), start_new_session=True)
        assert wait_for(lambda: len(read_pids(pidf)) == 3)
        tree = read_pids(pidf)
        r.set_temp(80000)
        assert wait_for(lambda: all(state(t) == "T" for t in tree))
        p.send_signal(sig)
        p.wait(timeout=30)
        assert wait_for(lambda: all(state(t) in (None, "Z") for t in tree), 10), [state(t) for t in tree]
        assert "END exit_code=" in r.logtext()
    finally:
        killall(read_pids(pidf))


def test_cool_killed_launcher_does_not_leave_a_paused_tree(tmp_path):
    r = Rig(tmp_path)
    pidf = tmp_path / "pids"
    try:
        p = r.start(pids_file_cmd(pidf), start_new_session=True)
        assert wait_for(lambda: len(read_pids(pidf)) == 3)
        tree = read_pids(pidf)
        r.set_temp(80000)
        assert wait_for(lambda: all(state(t) == "T" for t in tree))
        p.kill()  # SIGKILL cannot be trapped: the guard process must resume the tree
        p.wait(timeout=10)
        assert wait_for(lambda: all(state(t) != "T" for t in tree), 10), [state(t) for t in tree]
    finally:
        killall(read_pids(pidf))


def test_cool_usage_errors(tmp_path):
    r = Rig(tmp_path)
    for args in ([], ["--log", str(r.log)], ["--", "true"], ["--log", str(r.log), "--"]):
        p = subprocess.run(["bash", str(COOL), *args], check=False, env=r.env, capture_output=True, text=True,
                           timeout=10)
        assert p.returncode == 2, args


# ------------------------------------------------------------------------------------------------ review round
CHECKER = ROOT / "results" / "r1u_recompute_2026-12-16" / "recompute_u.py"


def test_manifests_hold_the_full_seed_list(x, ready):
    go(x, ready)
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["seeds"] == TEST and man["n_seeds"] == 100
    dry = json.loads((Path(json.loads(ready["fz"].read_text())["dryrun"]["dir"]) / "manifest.json").read_text())
    assert dry["seeds"] == DRY


@pytest.mark.skipif(not CHECKER.is_file(), reason="independent checker not present")
def test_independent_checker_accepts_the_final_folder_and_agrees(x, ready, tmp_path):
    finished(x, ready, off=OFF_PASS)
    rep = analyse(x, ready, tmp_path)
    res = tmp_path / "chk.json"
    p = subprocess.run([sys.executable, "-I", str(CHECKER), str(ready["out"]), "--out", str(res)], check=False,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "integrity OK" in p.stdout and "REFUSED" not in p.stdout
    chk = json.loads(res.read_text())
    h = rep["hypotheses"]
    assert {k: v for k, v in chk["claimed"].items()} == {k: h[k]["claimed"] for k in h["order"]}
    for k in h["order"]:
        for mine, theirs in ((h[k]["ws"], chk["hypotheses"][k]["ws"]), (h[k]["emergency"],
                                                                         chk["hypotheses"][k]["emergency"])):
            for key in ("mean", "ci_lo", "ci_hi"):
                assert mine[key] == pytest.approx(theirs[key], abs=1e-9)
    arm_no = {M2: 1, M3: 2, PACED: 4, LYAP: 5, MG: 6, PD: 7}
    for arm, n in arm_no.items():
        for m in ("ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood", "window_success_E_ood"):
            assert rep["differences"][arm][m]["mean"] == pytest.approx(chk["descriptive"][f"{n}:{m}"]["mean"], abs=1e-9)
            assert rep["differences"][arm][m]["ci_lo"] == pytest.approx(chk["descriptive"][f"{n}:{m}"]["ci_lo"], abs=1e-9)
        for m in ("ws_ood", "success_E_ood", "window_success_E_ood"):
            sb, d = rep["seed_bootstrap"][arm][m], chk["descriptive"][f"{n}:{m}"]
            assert sb["ci_lo"] == pytest.approx(d["seed_ci_lo"], abs=1e-9)
            assert sb["ci_hi"] == pytest.approx(d["seed_ci_hi"], abs=1e-9)


def test_probe_and_run_go_through_execute_with_the_recorded_workers(x, ready, monkeypatch):
    calls, real = [], x.execute

    def spy(jobs, seeds, kind, workers, on_done, *a, **k):
        calls.append((kind, workers, len(jobs), list(seeds), k.get("guard")))
        return real(jobs, seeds, kind, workers, on_done, *a, **k)

    monkeypatch.setattr(x, "execute", spy)
    go(x, ready)
    assert [c[:3] for c in calls] == [("probe", 4, 60), ("final", 4, 60)]
    assert calls[0][3] == [1000] and calls[1][3] == TEST and calls[0][4] is None
    assert calls[1][4] == {"marker": str(ready["marker"]), "out": str(ready["out"].resolve())}
    assert len(list((ready["out"] / "jobs").glob("*.csv"))) == 60  # probe rows were discarded


def test_pool_failure_in_the_probe_leaves_no_marker(x, world, tmp_path, monkeypatch):
    root, files = world
    dry = make_dry(x, tmp_path, workers=2)
    fz = tmp_path / "frozen" / "frozen.json"
    build(x, fz, dry, fake_git(), root=root, files=files)
    monkeypatch.setattr(x, "_preflight_files", lambda *a, **k: None)  # the real files are not needed here
    marker, out = tmp_path / "marker" / "OPENED.json", tmp_path / "out"
    with pytest.raises(RuntimeError, match="injected"):  # a real spawned pool of 2 workers; a job fails in a child
        x.run(out, TEST, True, fz, runner=None, git=fake_git(), root=root, files=files, marker=marker,
              _fail_arm=PACED)
    assert not marker.exists() and not out.exists()


def test_final_child_checks_the_marker_itself(x, tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    mk = tmp_path / "m.json"
    g = {"marker": str(mk), "out": str(out)}
    base = {"out": str(out), "voided": True, "completed": False}

    def refused(guard):
        with pytest.raises(ValueError):
            x._run_job(M2, "nominal", "-", TEST, "final", None, guard)  # refuses before any episode

    refused(None)
    refused(g)  # no marker file
    for bad in ({**base, "completed": True}, {**base, "voided": False}, {**base, "out": str(tmp_path / "x")},
                {k: v for k, v in base.items() if k != "out"}):
        mk.write_text(json.dumps(bad))
        refused(g)
        with pytest.raises(ValueError):
            x._worker(0, M2, "nominal", "-", TEST, "final", None, g)
    mk.write_text("not json")
    refused(g)
    mk.write_text(json.dumps(base))
    x._check_final_guard(g)  # the good state passes (no episode is run here)
    with pytest.raises(ValueError):
        x._check_final_guard({**g, "out": str(tmp_path / "other")})


def test_gate_reports_gamma_but_does_not_gate_on_it(x):
    f = _gate_frame()
    f["gamma_violations"] = 5.0
    g = x.safety_gate(f)
    assert g["ok"] is True and g["counters"] == ["violations", "cap_violations", "reserved_violations"]
    assert g["gamma_reported"][M3]["O1"] == 5 * 6  # 6 rows of 3 checkpoints x 2 seeds, 5 each
    f["reserved_violations"] = 0.0
    f.loc[0, "reserved_violations"] = 1.0
    assert x.safety_gate(f)["ok"] is False


def test_write_order_marker_and_manifest_voided_before_first_job(x, ready):
    order, base = [], make_fake()

    def runner(arm, mode, seeds, ck):
        if list(seeds) == TEST and not order:
            order.append((ready["marker"].is_file(), (ready["out"] / "manifest.json").is_file()))
        return base(arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    assert order == [(True, True)]
