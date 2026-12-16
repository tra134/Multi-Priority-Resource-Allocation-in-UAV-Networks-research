"""S-G5 (spec 20.12): scripts/r1_s_test.py, the configs of N = 16 and 24, and the training command. Written before the code.

No seed of 5000-9399 is simulated here: the seed lists of the module are monkeypatched where a real simulation is needed
(1000-1001, 2000-2009), and everything on 9200-9319 uses fake runners and synthetic rows. Real simulations are a few
two-episode runs. Tiny throwaway checkpoints at N = 16 are trained in tmp folders (episodes 2, training seeds 0-2)."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
TEST = list(range(9200, 9300))
DRY = list(range(9300, 9320))
EQ10 = list(range(2000, 2010))
SIZES = (16, 24)
MODES = ("nominal", "O1", "O2", "O3")
M2, M3, M3U, PACED, LYAP = ("M2", "M2+M3'", "M2+M3'-U", "DecOppPaced", "Lyapunov")
ARMS = (M2, M3, M3U, PACED, LYAP)
COLS = ["N", "arm", "mode", "checkpoint", "seed", "ws", "success_E", "success_I", "success_N", "energy",
        "window_success_E", "window_n_E", "violations", "cap_violations", "reserved_violations", "gamma_violations",
        "n_triggers"]
TD = "results/fake_train"
F1 = ROOT / "results/f1_sweep_2026-12-02_val/per_episode.csv"
TRAIN = str(ROOT / "scripts" / "train.py")


@pytest.fixture(scope="module")
def x():
    spec = importlib.util.spec_from_file_location("r1_s_test", ROOT / "scripts" / "r1_s_test.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r1_s_test"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _restore_config_globals():
    """The module switches e2_tune.CONFIG and r1_baselines.CONFIG per job; no test may leave them changed."""
    import e2_tune
    import r1_baselines

    before = (e2_tune.CONFIG, r1_baselines.CONFIG)
    yield
    assert (e2_tune.CONFIG, r1_baselines.CONFIG) == before, "a job left the config switched"
    e2_tune.CONFIG, r1_baselines.CONFIG = before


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


# ------------------------------------------------------------------------------------------------ configs, command
def test_configs_differ_from_v33_in_exactly_two_values():
    base = yaml.safe_load((ROOT / "configs/lin2025_v3_3.yaml").read_text())
    f_c8 = 3037877644.5754967
    for n, hz in ((16, 6075755289.150993), (24, 9113632933.72649)):
        cfg = yaml.safe_load((ROOT / f"configs/lin2025_v3_3_n{n}.yaml").read_text())
        assert cfg.keys() == base.keys()
        assert {k for k in cfg if cfg[k] != base[k]} == {"n_sensors", "uav_compute_hz"}
        assert cfg["n_sensors"] == n and cfg["uav_compute_hz"] == hz == f_c8 * n / 8.0
        assert "A-99" in (ROOT / f"configs/lin2025_v3_3_n{n}.yaml").read_text().splitlines()[0]


@pytest.mark.parametrize("n", SIZES)
def test_config_with_the_n_sensors_flag_equals_the_f1_cell(n):
    from f1_sweep import make_config

    from uavmec.config import load_config

    got = load_config(ROOT / f"configs/lin2025_v3_3_n{n}.yaml", n_sensors=n)
    assert got == make_config(n, 0.05)
    assert got.n_sensors == n and got.uav_compute_hz == 3037877644.5754967 * n / 8.0
    # the trap: train.py's default --n-sensors 8 overrides the file
    assert load_config(ROOT / f"configs/lin2025_v3_3_n{n}.yaml", n_sensors=8).n_sensors == 8


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("kind", ("bounded", "unbounded"))
def test_training_command_passes_n_sensors_and_gives_the_f1_config(x, n, kind):
    sys.path.insert(0, str(ROOT / "scripts"))
    import train
    from f1_sweep import make_config

    from uavmec.config import load_config

    cmd = x.train_command(n, kind, 1, "results/r1s_train_2026-12-17")
    args = train.build_parser().parse_args(cmd[2:])
    assert cmd[:2] == ["venv/bin/python", "scripts/train.py"]
    assert args.n_sensors == n and args.seed == 1 and args.resume is True
    assert args.out == f"results/r1s_train_2026-12-17/n{n}/{kind}_seed1"
    assert args.env_config == f"configs/lin2025_v3_3_n{n}.yaml"
    assert (args.algo, args.train_config) == (("res_gru", "configs/train_residual.yaml") if kind == "bounded"
                                              else ("res_abl", "configs/train_res_abl_unbounded.yaml"))
    assert load_config(args.env_config, n_sensors=args.n_sensors) == make_config(n, 0.05)
    assert args.mode == "POS" and args.sic is True and args.episodes is None and args.set == []


# ------------------------------------------------------------------------------------------------ constants, plan
def test_constants_and_plan(x):
    assert x.ARMS == ARMS and x.MODES == MODES and x.SIZES == SIZES and x.TEST_SEEDS == TEST and x.DRY_SEEDS == DRY
    assert x.TAG == "r1s-frozen" and x.V == 0.01 and x.A_IDS == ["A-99", "A-100", "A-101", "A-102", "A-103", "A-104"]
    assert x.MARKER == ROOT / "results" / "R1S_TEST_OPENED.json" and x.EQ_SEEDS == list(range(2000, 2100))
    jobs = x.plan(SIZES, ARMS, MODES, TD)
    assert len(jobs) == 2 * 4 * 9 == 72
    assert [j[0] for j in jobs] == [16] * 36 + [24] * 36
    assert jobs[0] == (16, M2, "nominal", "-")
    cks = x.checkpoints(24, TD)
    assert cks[M3] == tuple(f"{TD}/n24/bounded_seed{i}" for i in range(3))
    assert cks[M3U] == tuple(f"{TD}/n24/unbounded_seed{i}" for i in range(3))
    assert [j for j in jobs if j[:2] == (24, M3U) and j[2] == "O2"] == [(24, M3U, "O2", c) for c in cks[M3U]]
    assert x.expected_dims(16) == {"n_actors": 16, "critic_input": 158, "uav_compute_hz": 6075755289.150993}
    assert x.expected_dims(24)["critic_input"] == 230 and x.expected_dims(8)["critic_input"] == 86


# ------------------------------------------------------------------------------------------------ seeds
def test_seed_ranges_per_kind(x):
    assert x.check_seed_range(range(2000, 2100), "equality") == list(range(2000, 2100))
    assert x.check_seed_range([2003, 2007], "equality") == [2003, 2007]
    assert x.check_seed_range([1000], "probe") == [1000]
    assert x.check_seed_range(DRY, "dryrun") == DRY
    assert x.check_seed_range(TEST, "final") == TEST
    for bad, kind in (([1000], "equality"), ([2100], "equality"), ([1001], "probe"), ([1000, 1001], "probe"),
                      (DRY[:-1], "dryrun"), (list(range(2000, 2020)), "dryrun"), (TEST[:-1], "final"),
                      ([2000], "final"), (DRY, "final"), (TEST, "dryrun"), ([], "equality")):
        with pytest.raises(ValueError):
            x.check_seed_range(bad, kind)
    with pytest.raises(ValueError, match="kind"):
        x.check_seed_range([2000], "other")
    for bad in ([2001, 2000], [2000, 2000]):
        with pytest.raises(ValueError, match="ascending"):
            x.check_seed_range(bad, "equality")


def test_5000_to_9199_always_refused_9200_only_final_9300_only_dryrun(x):
    kinds = ("equality", "probe", "dryrun", "final")
    for s in (5000, 6000, 7099, 8000, 9000, 9099, 9100, 9150, 9199, 9320, 9399):
        for kind in kinds:
            with pytest.raises(ValueError, match="closed|5000"):
                x.check_seed_range([s], kind)
    for s in (9200, 9250, 9299):
        for kind in ("equality", "probe", "dryrun"):
            with pytest.raises(ValueError):
                x.check_seed_range([s], kind)
    for s in (9300, 9319):
        for kind in ("equality", "probe", "final"):
            with pytest.raises(ValueError):
                x.check_seed_range([s], kind)
    # the equality command takes validation seeds only, whatever else is in the list
    with pytest.raises(ValueError):
        x.check_seed_range([2099, 9200], "equality")


def test_final_git_guards(x):
    assert x.check_seeds(TEST, "final", fake_git()) == TEST
    for git in (fake_git(tag=None), fake_git(head="abc", tag="def"), fake_git(dirty=" M f")):
        with pytest.raises(ValueError):
            x.check_seeds(TEST, "final", git)
    assert x.check_seeds(DRY, "dryrun", fake_git(tag=None, dirty=" M f")) == DRY  # the dry run needs no tag


def test_child_process_checks_seeds_itself(x):
    for seeds, kind in (([9200], "equality"), ([9100], "dryrun"), ([5000], "probe"), ([9300], "final"),
                        ([9250], "dryrun"), ([9299], "equality")):
        with pytest.raises(ValueError):
            x._worker(0, 16, M2, "nominal", "-", seeds, kind, None)
    with pytest.raises(ValueError, match="marker"):  # kind final without the once-only guard
        x._worker(0, 16, M2, "nominal", "-", TEST, "final", None, None)
    with pytest.raises(ValueError):  # a size other than 16 and 24 is refused outside the equality command
        x._run_job(8, M2, "nominal", "-", [1000], "probe")


# ------------------------------------------------------------------------------------------------ hypotheses
def st(mean, lo=None, hi=None):
    lo = mean - 0.01 if lo is None else lo
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi if hi is not None else mean + 0.01, "n": 100}


def stats(**kw):
    base = {"s1_ws": st(0.04), "s1_e": st(0.0), "s2_ws": st(0.04), "s2_e": st(0.0), "s3_ws": st(0.01, 0.002),
            "s3_e": st(0.1, 0.05), "s4_ws": st(0.01, 0.002), "s4_e": st(0.1, 0.05)}
    base.update(kw)
    return base


OK = {16: True, 24: True}
ORDER = ["H-S1", "H-S2", "H-S3", "H-S4"]


def claimed(h):
    return [h[k]["claimed"] for k in ORDER]


def passes(h):
    return [h[k]["passes"] for k in ORDER]


def test_all_pass_and_fixed_order(x):
    h = x.evaluate(stats(), OK)
    assert h["order"] == ORDER and claimed(h) == [True] * 4 and passes(h) == [True] * 4
    assert (h["H-S1"]["size"], h["H-S2"]["size"], h["H-S3"]["size"], h["H-S4"]["size"]) == (16, 24, 16, 24)
    assert (h["H-S1"]["against"], h["H-S2"]["against"], h["H-S3"]["against"], h["H-S4"]["against"]) == \
        (M2, M2, PACED, PACED)


@pytest.mark.parametrize(("val", "ok"), [(0.025, True), (0.025 - 5e-10, True), (0.025 - 2e-9, False), (0.0249, False),
                                         (0.03, True)])
def test_h_s1_and_h_s2_threshold_boundary_plus_2_5_pp(x, val, ok):
    assert x.evaluate(stats(s1_ws=st(val, 0.001)), OK)["H-S1"]["passes"] is ok
    assert x.evaluate(stats(s2_ws=st(val, 0.001)), OK)["H-S2"]["passes"] is ok


@pytest.mark.parametrize(("val", "ok"), [(-0.01, True), (-0.01 - 5e-10, True), (-0.01 - 2e-9, False), (-0.011, False),
                                         (0.0, True)])
def test_emergency_condition_is_mean_only_minus_1_pp(x, val, ok):
    for key, hk in (("s1_e", "H-S1"), ("s2_e", "H-S2")):
        # an interval that lies far below 0 does not matter: the mean alone decides
        assert x.evaluate(stats(**{key: st(val, -0.5, 0.5)}), OK)[hk]["passes"] is ok


def test_ci_lower_bound_exactly_zero_fails(x):
    assert x.evaluate(stats(s1_ws=st(0.05, 0.0)), OK)["H-S1"]["passes"] is False
    assert x.evaluate(stats(s1_ws=st(0.05, 1e-12)), OK)["H-S1"]["passes"] is True
    assert x.evaluate(stats(s2_ws=st(0.05, 0.0)), OK)["H-S2"]["passes"] is False
    assert x.evaluate(stats(s3_ws=st(0.05, 0.0)), OK)["H-S3"]["passes"] is False
    assert x.evaluate(stats(s3_e=st(0.5, 0.0)), OK)["H-S3"]["passes"] is False
    assert x.evaluate(stats(s4_ws=st(0.05, 0.0)), OK)["H-S4"]["passes"] is False
    assert x.evaluate(stats(s4_e=st(0.5, 0.0)), OK)["H-S4"]["passes"] is False


def test_h_s3_and_h_s4_need_both_lower_bounds_and_no_minimum_size(x):
    h = x.evaluate(stats(s3_ws=st(0.0001, 1e-9), s3_e=st(0.0001, 1e-9)), OK)
    assert h["H-S3"]["passes"] is True  # no minimum size
    for k in ("s3_ws", "s3_e"):
        assert x.evaluate(stats(**{k: st(0.2, -0.001)}), OK)["H-S3"]["passes"] is False
    for k in ("s4_ws", "s4_e"):
        assert x.evaluate(stats(**{k: st(0.2, -0.001)}), OK)["H-S4"]["passes"] is False


def test_order_stop_later_hypotheses_are_not_claimed(x):
    h = x.evaluate(stats(s1_ws=st(0.01, 0.001)), OK)  # H-S1 fails (WS below +2.5 pp)
    assert passes(h) == [False, True, True, True] and claimed(h) == [False] * 4
    h = x.evaluate(stats(s2_ws=st(0.01, 0.001)), OK)  # H-S2 fails: S3 and S4 are descriptive
    assert passes(h) == [True, False, True, True] and claimed(h) == [True, False, False, False]
    h = x.evaluate(stats(s3_e=st(0.1, -0.01)), OK)  # H-S3 fails: S4 is descriptive
    assert passes(h) == [True, True, False, True] and claimed(h) == [True, True, False, False]
    h = x.evaluate(stats(s4_ws=st(0.01, -0.01)), OK)
    assert claimed(h) == [True, True, True, False]


def test_gate_failure_in_one_size_makes_that_sizes_hypotheses_not_passed(x):
    h = x.evaluate(stats(), {16: False, 24: True})
    assert passes(h) == [False, True, False, True] and claimed(h) == [False] * 4
    assert h["H-S1"]["rule_ok"] is True and h["H-S1"]["gate_ok"] is False
    h = x.evaluate(stats(), {16: True, 24: False})
    assert passes(h) == [True, False, True, False] and claimed(h) == [True, False, False, False]
    h = x.evaluate(stats(), {16: False, 24: False})
    assert passes(h) == [False] * 4 and claimed(h) == [False] * 4


# ------------------------------------------------------------------------------------------------ gate, consequences
def gate_frame(viol=0.0, arm_v=M3, n_v=16, col="cap_violations"):
    rows = []
    for n in SIZES:
        for arm in (M3, M3U):
            for m in MODES:
                for c in range(3):
                    for s in (9200, 9201):
                        v = viol if (arm, n) == (arm_v, n_v) and (m, c, s) == ("O2", 1, 9201) else 0.0
                        r = dict(zip(COLS, [n, arm, m, f"c{c}", s, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 4, 0.0, 0.0, 0.0, 0.0,
                                            0], strict=True))
                        r[col] = v
                        rows.append(r)
    return pd.DataFrame(rows, columns=COLS)


def test_safety_gate_is_per_size_over_arms_2_and_3(x):
    g = x.gate_by_size(gate_frame())
    assert set(g) == set(SIZES) and all(g[n]["ok"] for n in SIZES)
    for arm in (M3, M3U):
        for col in ("violations", "cap_violations", "reserved_violations"):
            g = x.gate_by_size(gate_frame(1.0, arm, 16, col))
            assert g[16]["ok"] is False and g[24]["ok"] is True and arm in g[16]["unsafe_arms"]
            assert g[16]["totals"][arm]["O2"][col] == 1
    g = x.gate_by_size(gate_frame(1.0, M3, 24))
    assert g[24]["ok"] is False and g[16]["ok"] is True
    f = gate_frame()
    f.loc[3, "gamma_violations"] = 5.0  # reported, not part of the gate
    assert x.gate_by_size(f)[16]["ok"] is True
    f = gate_frame()
    f.loc[3, "cap_violations"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        x.gate_by_size(f)


def test_consequences_text(x):
    def text(st_, gate=OK):
        return " ".join(x.consequences(x.evaluate(st_, gate), gate))

    both = text(stats())
    assert "H-S1 and H-S2 pass" in both and "8, 16 and 24 sensors under this scaling rule" in both
    only1 = text(stats(s2_ws=st(0.0, -0.01)))
    assert "Only H-S1 passes" in only1 and "stops at 16" in only1
    fail1 = text(stats(s1_ws=st(0.0, -0.01)))
    assert "H-S1 fails" in fail1 and "stays at N = 8" in fail1 and "negative result is reported" in fail1
    unsafe = text(stats(), {16: False, 24: True})
    assert "N = 16" in unsafe and "unsafe" in unsafe and "not passed" in unsafe
    for t in (both, only1, fail1, unsafe):
        assert "main method of the paper does not change" in t and "No second run" in t
        assert "with this budget" in t and "descriptive" in t
    assert "H-S3 passes" in both and "H-S4 passes" in both
    assert "H-S3 is not claimed" in text(stats(s3_e=st(0.1, -0.01)))


# ------------------------------------------------------------------------------------------------ fake data
def _gen(n, arm, mode, s, off, which):
    i = ARMS.index(arm) + (3 if n == 24 else 0)
    base = {"ws": 0.5 + 0.1 * np.sin(0.37 * s), "E": 0.3 + 0.1 * np.cos(0.21 * s)}[which]
    base += 0.03 if mode != "nominal" else 0.0
    return float(base + off.get((n, arm), {}).get(which, 0.0) + 0.02 * np.sin(1.3 * s * (i + 1) + (which == "E")))


def make_fake(off=None, viol=None, shield=(10, 0, 0), per_ck=None):
    """runner(N, arm, mode, seeds, ck) -> (frame, counters). off {(N, arm): {"ws": d, "E": d}}; viol {(N, arm): value}."""
    off, viol = off or {}, viol or {}

    def runner(n, arm, mode, seeds, ck):
        rows = []
        for s in seeds:
            ood = mode != "nominal"
            n_e = 0 if (ood and s % 10 == 0) else (4 if ood else 0)
            e = _gen(n, arm, mode, s, off, "E")
            c = float(viol.get((n, arm), 0)) if arm in (M3, M3U) else float("nan")
            rows.append([n, arm, mode, ck, s, _gen(n, arm, mode, s, off, "ws"), e, 0.4 + 0.01 * (s % 7), 0.6, 1.5 + n,
                         e if n_e else float("nan"), n_e, 0, c, 0 if arm in (M3, M3U) else float("nan"), c, 0])
        cnt = None
        if arm in (M3, M3U):
            sh = per_ck(n, arm, mode, ck) if per_ck else shield
            cnt = {"N": n, "arm": arm, "mode": mode, "checkpoint": ck, "n_actions": sh[0], "n_shield_changed": sh[1],
                   "n_above_cap": sh[2]}
        return pd.DataFrame(rows, columns=COLS), cnt

    return runner


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for n in ("a.txt", "b.txt"):
        (root / n).write_text(n)
    return root, ["a.txt", "b.txt"]


def make_dry(x, tmp_path, world_, name="dry", git=None, **kw):
    root, files = world_
    a = {"runner": make_fake(), "workers": 2, "root": root, "files": files, "git": git or fake_git()}
    a.update(kw)
    out = tmp_path / name
    x.dryrun(out, TD, DRY, **a)
    return out


def write_cool_log(path, dry, workers=2, mx=60.0, cmd=None, extra="", pause=75, resume=65, cpus="12-19", code=0):
    cmd = cmd or f"venv/bin/python scripts/r1_s_test.py dryrun --out {dry} --train-dir {TD} --workers {workers}"
    Path(path).write_text(f"2026-12-17T10:00:00Z START cpus={cpus} pause_c={pause} resume_c={resume} "
                          f"battery_pause_pct=10 min_ram_mb=300 interval_s=1 zone=z temp_c=50.0 mains=1 "
                          f"battery_pct=50 cmd={cmd}\n{extra}2026-12-17T11:00:00Z END exit_code={code} "
                          f"max_temp_c={mx} pauses=1 ram_stop=0 signal=none\n")
    return Path(path)


def build(x, out, dry, git=None, root=None, files=None, cool_log="auto", train_dir=TD, **kw):
    if cool_log == "auto":
        w = json.loads((Path(dry) / "manifest.json").read_text()).get("workers", 2)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cool_log = write_cool_log(Path(out).parent / (Path(out).name + ".cool.log"), Path(dry).resolve(), w)
    return x.build_record(out, dry, train_dir, git, root=root, files=files, cool_log=cool_log, **kw)


# ------------------------------------------------------------------------------------------------ dry run
def test_dryrun_manifest_rows_hidden_and_no_success_value_shown(x, tmp_path, world, capsys):
    out = make_dry(x, tmp_path, world)
    shown = capsys.readouterr().out
    man = json.loads((out / "manifest.json").read_text())
    assert man["completed"] is True and man["failed"] is False and man["full_dryrun"] is True
    assert man["seeds"] == DRY and man["n_jobs"] == 72 and man["sizes"] == [16, 24] and man["train_dir"] == TD
    assert man["script_sha256"] == x._sha(ROOT / "scripts" / "r1_s_test.py") and man["workers"] == 2
    assert "do_not_inspect" in man["hidden_dir"].lower() and (out / man["hidden_dir"] / "per_episode.csv").is_file()
    rows = pd.read_csv(out / man["hidden_dir"] / "per_episode.csv")
    assert len(rows) == 72 * 20 and list(rows.columns) == COLS and set(rows["N"]) == {16, 24}
    summ = json.loads((out / "summary.json").read_text())
    assert summ["technical_ok"] is True and summ["n_jobs"] == 72 and summ["episodes_per_job"] == 20
    assert summ["seeds"] == "9300-9319"
    # no success value anywhere in the folder outside the rows folder, nor on the screen
    outside = [p for p in out.rglob("*") if p.is_file() and (out / man["hidden_dir"]) not in p.parents]
    assert {p.name for p in outside} >= {"manifest.json", "summary.json", "counters.csv"}
    texts = shown + "".join(p.read_text(errors="ignore") for p in outside)
    for key in ("success", '"ws"', "ws_", "window_success"):
        assert key not in texts.replace("n_nan_success_cells", "").replace("technical_ok", "")
    for v in rows["ws"].head(40):
        assert f"{v:.6f}" not in texts and repr(float(v)) not in texts
    for v in rows["success_E"].dropna().head(40):
        assert repr(float(v)) not in texts
    assert "seconds" in json.dumps(summ) and "shield" in json.dumps(summ)
    cnt = pd.read_csv(out / "counters.csv")
    assert len(cnt) == 2 * 2 * 4 * 3 and set(cnt["arm"]) == {M3, M3U} and set(cnt["N"]) == {16, 24}


def test_dryrun_summary_is_technical_only(x, tmp_path, world):
    out = make_dry(x, tmp_path, world, runner=make_fake(shield=(320, 2, 3)))
    s = json.loads((out / "summary.json").read_text())
    flat = json.dumps(s)
    assert s["per_size"]["16"]["n_actors"] == 16 and s["per_size"]["24"]["critic_input"] == 230
    assert s["per_size"]["16"]["uav_compute_hz"] == 6075755289.150993
    assert s["shield_totals"]["16"][M3]["nominal"] == {"n_actions": 3 * 320, "n_shield_changed": 6, "n_above_cap": 9}
    assert s["violation_totals"]["24"][M3U]["O1"] == {"violations": 0, "cap_violations": 0, "reserved_violations": 0}
    assert s["n_nan_success_cells"] == 0 and s["all_finite"] is True
    assert re.search(r"ws|success_E|success_I|success_N", flat) is None or "n_nan_success_cells" in flat
    assert not re.search(r'"(ws|success_[ENI]|window_success_E)"', flat)


def test_dryrun_technical_failures_are_errors(x, tmp_path, world):
    base = make_fake()

    def nan_ws(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        df.loc[0, "ws"] = float("nan")
        return df, c

    def short(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        return df.iloc[:-1], c

    def nocnt(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        return df, (None if arm == M3U else c)

    def wrong_n(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        df["N"] = 8
        return df, c

    def inf_energy(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        df.loc[1, "energy"] = float("inf")
        return df, c

    for i, runner in enumerate((nan_ws, short, nocnt, wrong_n, inf_energy)):
        out = tmp_path / f"bad{i}"
        with pytest.raises(ValueError):
            x.dryrun(out, TD, DRY, runner=runner, workers=2, root=world[0], files=world[1], git=fake_git())
        man = json.loads((out / "manifest.json").read_text())
        assert man["failed"] is True and man["completed"] is False


def test_dryrun_partial_is_not_full_and_existing_folder_refused(x, tmp_path, world):
    root, files = world
    out = tmp_path / "part"
    x.dryrun(out, TD, DRY, runner=make_fake(), workers=2, root=root, files=files, git=fake_git(), sizes=(16,),
             modes=("nominal",))
    man = json.loads((out / "manifest.json").read_text())
    assert man["full_dryrun"] is False and man["n_jobs"] == 9
    with pytest.raises(FileExistsError):
        x.dryrun(out, TD, DRY, runner=make_fake(), workers=2, root=root, files=files, git=fake_git())
    for seeds in (TEST, [2000], list(range(9300, 9321))):
        with pytest.raises(ValueError):
            x.dryrun(tmp_path / "s", TD, seeds, runner=make_fake(), workers=2, root=root, files=files, git=fake_git())
        assert not (tmp_path / "s").exists()


# ------------------------------------------------------------------------------------------------ record
def test_record_roundtrip_and_refusals(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path, world)
    fz = tmp_path / "frozen" / "frozen.json"
    rec = build(x, fz, dry, fake_git(), root=root, files=files)
    assert rec["git_commit"] == "abc" and rec["arms"] == list(ARMS) and rec["sizes"] == [16, 24]
    assert rec["train_dir"] == TD and rec["test_seeds"] == [9200, 9299] and rec["V"] == 0.01 and rec["workers"] == 2
    assert rec["dryrun"]["max_temp_c"] == 60.0 and set(rec["files_sha256"]) == set(files)
    assert x.verify_record(fz, fake_git(), root=root, files=files) == json.loads(fz.read_text())
    with pytest.raises(FileExistsError):
        build(x, fz, dry, fake_git(), root=root, files=files)
    with pytest.raises(ValueError, match="modified"):
        build(x, tmp_path / "f2" / "f.json", dry, fake_git(dirty=" M f"), root=root, files=files)
    with pytest.raises(ValueError, match="train"):  # another training folder than the dry run used
        build(x, tmp_path / "f3" / "f.json", dry, fake_git(), root=root, files=files, train_dir="results/other")
    (root / "a.txt").write_text("changed")
    with pytest.raises(ValueError):
        x.verify_record(fz, fake_git(), root=root, files=files)
    (root / "a.txt").write_text("a.txt")
    x.verify_record(fz, fake_git(), root=root, files=files)
    with pytest.raises(ValueError, match="commit"):
        x.verify_record(fz, fake_git(head="zzz"), root=root, files=files)


def test_record_refuses_bad_dryruns(x, world, tmp_path):
    root, files = world

    def edit(dry, **kw):
        p = dry / "manifest.json"
        m = json.loads(p.read_text())
        m.update(kw)
        p.write_text(json.dumps(m))

    cases = {"failed": {"failed": True}, "incomplete": {"completed": False}, "partial": {"full_dryrun": False},
             "seeds": {"seeds": list(range(9300, 9319))}, "script": {"script_sha256": "0" * 64},
             "workers": {"workers": 3}, "arms": {"arms": ["M2"]}, "dirty": {"git_clean": False},
             "commit": {"git_commit": "zzz"}, "sizes": {"sizes": [16]}}
    for i, (name, kw) in enumerate(cases.items()):
        dry = make_dry(x, tmp_path, world, name=f"d{i}")
        edit(dry, **kw)
        with pytest.raises(ValueError):
            build(x, tmp_path / f"fz{i}" / "f.json", dry, fake_git(), root=root, files=files)
    dry = make_dry(x, tmp_path, world, name="dh")
    (dry / "summary.json").write_text("{}")  # the summary must say technical_ok
    with pytest.raises(ValueError):
        build(x, tmp_path / "fzh" / "f.json", dry, fake_git(), root=root, files=files)
    dry = make_dry(x, tmp_path, world, name="dh2")
    (root / "b.txt").write_text("other")
    with pytest.raises(ValueError, match="another version"):
        build(x, tmp_path / "fzh2" / "f.json", dry, fake_git(), root=root, files=files)
    (root / "b.txt").write_text("b.txt")


def test_cool_log_is_required_and_checked(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path, world)
    with pytest.raises(ValueError, match="cool log"):
        x.build_record(tmp_path / "f0" / "f.json", dry, TD, fake_git(), root=root, files=files, cool_log=None)
    ok = {"workers": 2, "mx": 84.9}
    bad = [{"mx": 85.1}, {"code": 1}, {"pause": 80}, {"resume": 60}, {"cpus": "0-7"}, {"workers": 4},
           {"cmd": f"venv/bin/python scripts/r1_u_test.py dryrun --out {dry} --workers 2"},
           {"cmd": "venv/bin/python scripts/r1_s_test.py dryrun --out /somewhere/else --workers 2"},
           {"cmd": f"venv/bin/python scripts/r1_s_test.py run --out {dry} --workers 2"}]
    for i, kw in enumerate(bad):
        log = write_cool_log(tmp_path / f"c{i}.log", dry.resolve(), **{**ok, **kw})
        with pytest.raises(ValueError):
            x.build_record(tmp_path / f"fb{i}" / "f.json", dry, TD, fake_git(), root=root, files=files, cool_log=log)
    log = write_cool_log(tmp_path / "good.log", dry.resolve(), **ok)
    rec = x.build_record(tmp_path / "fg" / "f.json", dry, TD, fake_git(), root=root, files=files, cool_log=log)
    assert rec["dryrun"]["max_temp_c"] == 84.9
    double = tmp_path / "double.log"
    double.write_text(log.read_text() * 2)
    with pytest.raises(ValueError, match="exactly one"):
        x.build_record(tmp_path / "fd" / "f.json", dry, TD, fake_git(), root=root, files=files, cool_log=double)


def test_default_file_list_hashes_src_checkpoints_configs_and_scripts(x):
    f = x.files_for(TD)
    for n in SIZES:
        for kind in ("bounded", "unbounded"):
            for i in range(3):
                assert f"{TD}/n{n}/{kind}_seed{i}/final.pt" in f and f"{TD}/n{n}/{kind}_seed{i}/manifest.json" in f
    for p in ("scripts/r1_s_test.py", "scripts/r1_u_test.py", "scripts/run_cool.sh", "scripts/r1_ext_val.py",
              "scripts/r1_test.py", "scripts/r1_baselines.py", "scripts/f3_test.py", "scripts/e2_tune.py",
              "scripts/train.py", "configs/lin2025_v3_3.yaml", "configs/lin2025_v3_3_n16.yaml",
              "configs/lin2025_v3_3_n24.yaml", "configs/train_residual.yaml", "configs/train_res_abl_unbounded.yaml",
              "src/uavmec/agents/res_ablation.py", "src/uavmec/baselines/lyapunov.py",
              "results/r1_ext_lyapunov_2026-12-15/selection.json"):
        assert p in f, p
    src = {str(q.relative_to(ROOT)) for q in (ROOT / "src" / "uavmec").rglob("*.py")}
    assert src <= set(f)
    assert len(f) == len(set(f)) and all((ROOT / p).is_file() for p in f if not p.startswith(TD))


# ------------------------------------------------------------------------------------------------ the final run
@pytest.fixture
def ready(x, world, tmp_path):
    root, files = world
    dry = make_dry(x, tmp_path, world)
    fz = tmp_path / "frozen" / "frozen.json"
    build(x, fz, dry, fake_git(), root=root, files=files)
    return {"fz": fz, "root": root, "files": files, "marker": tmp_path / "marker" / "OPENED.json",
            "out": tmp_path / "out"}


def go(x, r, **kw):
    a = {"out": r["out"], "seeds": TEST, "final_test": True, "frozen": r["fz"], "runner": make_fake(),
         "git": fake_git(), "root": r["root"], "files": r["files"], "marker": r["marker"]}
    a.update(kw)
    return x.run(**a)


def test_one_opening_runs_both_sizes_marker_first(x, ready):
    seen, base = [], make_fake()

    def runner(n, arm, mode, seeds, ck):
        if list(seeds) == TEST:
            seen.append((n, ready["marker"].is_file()))
        return base(n, arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    assert res["completed"]
    assert len(seen) == 72 and all(m for _n, m in seen) and {n for n, _m in seen} == {16, 24}
    df = pd.read_csv(ready["out"] / "per_episode.csv")
    assert len(df) == 7200 and list(df.columns) == COLS and set(df["N"]) == {16, 24} and set(df["arm"]) == set(ARMS)
    assert sorted(df["seed"].unique()) == TEST
    cnt = pd.read_csv(ready["out"] / "counters.csv")
    assert len(cnt) == 48 and set(cnt["N"]) == {16, 24}
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["completed"] and man["final_test"] and man["voided"] is False and man["sizes"] == [16, 24]
    assert man["train_dir"] == TD and man["seeds"] == TEST and man["n_rows"] == 7200 and man["workers"] == 2
    assert man["llm_client"] == "none" and man["V"] == 0.01 and man["record_sha256"]
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is False and mk["completed"] is True and mk["out"] == str(ready["out"].resolve())
    with pytest.raises(FileExistsError, match="marker|opened"):
        go(x, ready, out=ready["out"].parent / "out2")
    assert not (ready["out"].parent / "out2").exists()


def test_each_guard_refuses_before_marker(x, ready):
    cases = [{"seeds": TEST[:-1]}, {"seeds": [2000]}, {"seeds": DRY}, {"seeds": [9100, *TEST[1:]]},
             {"git": fake_git(tag=None)}, {"git": fake_git(dirty=" M f")}, {"git": fake_git(head="abc", tag="def")},
             {"final_test": False}, {"frozen": None}]
    for kw in cases:
        with pytest.raises(ValueError):
            go(x, ready, **kw)
        assert not ready["marker"].exists() and not ready["out"].exists(), kw
    (ready["root"] / "a.txt").write_text("changed after freeze")
    with pytest.raises(ValueError):
        go(x, ready)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_probe_runs_every_job_on_seed_1000_before_marker_and_failures_stop(x, ready):
    seen, base = [], make_fake()

    def runner(n, arm, mode, seeds, ck):
        seen.append((n, arm, mode, ck, list(seeds), ready["marker"].exists(), ready["out"].exists()))
        return base(n, arm, mode, seeds, ck)

    go(x, ready, runner=runner)
    probe = [s for s in seen if s[4] == [1000]]
    assert len(probe) == 72 and [p[:4] for p in probe] == x.plan(SIZES, ARMS, MODES, TD)
    assert not any(p[5] or p[6] for p in probe)

    def boom(n, arm, mode, seeds, ck):
        if (n, arm, mode) == (24, LYAP, "O2"):
            raise RuntimeError("cannot build")
        return base(n, arm, mode, seeds, ck)

    def win(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        if (n, arm, mode) == (24, M2, "O1"):
            df.loc[0, "window_n_E"] = 7
        return df, c

    def nan(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        df.loc[0, "energy"] = float("nan")
        return df, c

    def nocnt(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        return df, (None if arm == M3U else c)

    def wrong_n(n, arm, mode, seeds, ck):
        df, c = base(n, arm, mode, seeds, ck)
        if n == 24:
            df["N"] = 16
        return df, c

    import shutil

    shutil.rmtree(ready["out"])
    ready["marker"].unlink()
    for runner_, exc in ((boom, RuntimeError), (win, ValueError), (nan, ValueError), (nocnt, ValueError),
                         (wrong_n, ValueError)):
        with pytest.raises(exc):
            go(x, ready, runner=runner_)
        assert not ready["marker"].exists() and not ready["out"].exists()


def test_existing_output_marker_and_disk(x, ready, monkeypatch):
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
    ready["marker"].unlink()
    monkeypatch.setattr(x, "MIN_FREE_BYTES", 1 << 62)
    with pytest.raises(OSError, match="disk"):
        go(x, ready)
    assert not ready["marker"].exists() and not ready["out"].exists()


def test_voided_from_the_start_and_crash_voids_the_run(x, ready):
    base, states, n = make_fake(), [], {"i": 0}

    def runner(nn, arm, mode, seeds, ck):
        if list(seeds) == TEST:
            if not states:
                states.append((json.loads((ready["out"] / "manifest.json").read_text()),
                               json.loads(ready["marker"].read_text())))
            n["i"] += 1
            if n["i"] == 40:
                raise RuntimeError("boom")
        return base(nn, arm, mode, seeds, ck)

    res = go(x, ready, runner=runner)
    man0, mk0 = states[0]
    assert man0["voided"] is True and man0["completed"] is False and mk0["voided"] is True
    assert res["completed"] is False
    mk = json.loads(ready["marker"].read_text())
    assert mk["voided"] is True and mk["completed"] is False and "boom" in mk["error"]
    man = json.loads((ready["out"] / "manifest.json").read_text())
    assert man["voided"] is True and man["completed"] is False and (ready["out"] / "errors.txt").is_file()
    with pytest.raises(FileExistsError):
        go(x, ready, out=ready["out"].parent / "again")


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_is_recorded_and_reraised(x, ready, exc):
    base, n = make_fake(), {"i": 0}

    def runner(nn, arm, mode, seeds, ck):
        if list(seeds) == TEST:
            n["i"] += 1
            if n["i"] == 3:
                raise exc()
        return base(nn, arm, mode, seeds, ck)

    with pytest.raises(exc):
        go(x, ready, runner=runner)
    assert json.loads(ready["marker"].read_text())["voided"] is True
    assert json.loads((ready["out"] / "manifest.json").read_text())["voided"] is True


def test_final_child_checks_the_marker_itself(x, tmp_path):
    marker = tmp_path / "m.json"
    out = tmp_path / "o"
    guard = {"marker": str(marker), "out": str(out)}
    with pytest.raises(ValueError, match="marker"):
        x._run_job(16, M2, "nominal", "-", TEST, "final", None, guard)  # no marker file
    for state in ({"voided": False, "completed": True, "out": str(out)},
                  {"voided": True, "completed": False, "out": str(tmp_path / "other")}):
        marker.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="marker"):
            x._run_job(16, M2, "nominal", "-", TEST, "final", None, guard)


# ------------------------------------------------------------------------------------------------ analysis
def analyse_ready(x, ready, tmp_path, **kw):
    assert go(x, ready, runner=make_fake(**kw))["completed"]
    return x.analyse_run(ready["out"], tmp_path / "an", marker=ready["marker"])


PASS_OFF = {(n, M3U): {"ws": 0.06, "E": 0.05} for n in SIZES}


def test_analyse_known_answer_all_pass_and_forty_differences(x, ready, tmp_path):
    rep = analyse_ready(x, ready, tmp_path, off=PASS_OFF)
    h = rep["hypotheses"]
    assert h["order"] == ORDER and all(h[k]["claimed"] for k in ORDER)
    assert rep["safety_gate"]["16"]["ok"] and rep["safety_gate"]["24"]["ok"]
    assert rep["n_differences"] == 40
    for n in ("16", "24"):
        assert set(rep["differences"][n]) == {M2, M3, PACED, LYAP}
        for a in rep["differences"][n].values():
            assert set(a) == {"ws_nominal", "success_E_nominal", "ws_ood", "success_E_ood", "window_success_E_ood"}
    # the offsets of arm 3 over arm 4 are the known answer (same noise phase differs per arm: allow 0.03)
    assert abs(rep["differences"]["16"][PACED]["ws_nominal"]["mean"] - 0.06) < 0.03
    assert rep["differences"]["16"][M2]["ws_ood"]["n"] == 300
    assert rep["differences"]["16"][M2]["window_success_E_ood"]["n_dropped"] == 30
    assert set(rep["seed_bootstrap"]["24"][M2]) == {"ws_ood", "success_E_ood", "window_success_E_ood"}
    assert any("H-S1 and H-S2 pass" in c for c in rep["consequences"])
    assert (tmp_path / "an" / "report.json").is_file()
    assert set(rep["means"]["16"][M2]["nominal"]) >= {"ws", "success_E", "success_I", "success_N", "energy"}


def test_analyse_claim_chain_h_s1_fails(x, ready, tmp_path):
    off = {**PASS_OFF, (16, M3U): {"ws": 0.0, "E": 0.05}}
    rep = analyse_ready(x, ready, tmp_path, off=off)
    h = rep["hypotheses"]
    assert h["H-S1"]["passes"] is False and not any(h[k]["claimed"] for k in ORDER)
    assert any("H-S1 fails" in c for c in rep["consequences"])


def test_analyse_unsafe_size_claims_nothing_there(x, ready, tmp_path):
    rep = analyse_ready(x, ready, tmp_path, off=PASS_OFF, viol={(16, M3): 1})  # arm 2 only, at N = 16
    assert rep["safety_gate"]["16"]["ok"] is False and rep["safety_gate"]["24"]["ok"] is True
    assert rep["safety_gate"]["16"]["unsafe_arms"] == [M3]
    h = rep["hypotheses"]
    assert [h[k]["passes"] for k in ORDER] == [False, True, False, True] and not any(h[k]["claimed"] for k in ORDER)
    assert any("unsafe" in c for c in rep["consequences"])


def test_analyse_per_checkpoint_means_and_shield_counts(x, ready, tmp_path):
    def per_ck(n, arm, mode, ck):
        i = int(ck[-1])
        return (100 * n + i, i, 1 if (arm == M3U and mode == "O2") else 0)

    rep = analyse_ready(x, ready, tmp_path, off=PASS_OFF, per_ck=per_ck)
    ck = f"{TD}/n24/unbounded_seed1"
    assert set(rep["per_checkpoint"]["24"][M3U]["nominal"]) == {f"{TD}/n24/unbounded_seed{i}" for i in range(3)}
    assert rep["per_checkpoint"]["24"][M3U]["nominal"][ck]["ws"] is not None
    assert rep["shield_counts"]["16"][M3]["nominal"][f"{TD}/n16/bounded_seed2"] == \
        {"n_actions": 1602, "n_shield_changed": 2, "n_above_cap": 0}
    assert rep["shield_totals"]["24"][M3U]["O2"] == {"n_actions": 3 * 2400 + 3, "n_shield_changed": 3,
                                                       "n_above_cap": 3}


def test_analyse_refuses_partial_or_wrong_data(x, ready, tmp_path):
    assert go(x, ready)["completed"]
    per = pd.read_csv(ready["out"] / "per_episode.csv")
    p = ready["out"] / "per_episode.csv"
    keep = per.copy()
    for name, bad in (("dropped_size", per[per["N"] != 24]), ("dropped_seed", per[per["seed"] != 9250]),
                      ("dropped_ck", per[~((per["arm"] == M3U) & per["checkpoint"].str.endswith("seed2"))])):
        bad.to_csv(p, index=False)
        with pytest.raises(ValueError, match="partial|other"):
            x.analyse_run(ready["out"], tmp_path / name, marker=ready["marker"])
    nanned = keep.copy()
    nanned.loc[5, "ws"] = float("nan")
    nanned.to_csv(p, index=False)
    with pytest.raises(ValueError, match="partial"):
        x.analyse_run(ready["out"], tmp_path / "nan", marker=ready["marker"])
    keep.to_csv(p, index=False)
    x.analyse_run(ready["out"], tmp_path / "ok", marker=ready["marker"])
    with pytest.raises(FileExistsError):
        x.analyse_run(ready["out"], tmp_path / "ok", marker=ready["marker"])


def test_analyse_needs_complete_unvoided_run_and_matching_marker(x, ready, tmp_path):
    assert go(x, ready)["completed"]
    mk = json.loads(ready["marker"].read_text())
    for name, change in (("voided", {"voided": True}), ("notdone", {"completed": False}),
                         ("folder", {"out": str(tmp_path / "x")}), ("rec", {"record_sha256": "0" * 64})):
        ready["marker"].write_text(json.dumps({**mk, **change}))
        with pytest.raises(ValueError, match="marker|voided"):
            x.analyse_run(ready["out"], tmp_path / name, marker=ready["marker"])
    ready["marker"].write_text(json.dumps(mk))
    man = json.loads((ready["out"] / "manifest.json").read_text())
    (ready["out"] / "manifest.json").write_text(json.dumps({**man, "voided": True}))
    with pytest.raises(ValueError, match="complete|voided"):
        x.analyse_run(ready["out"], tmp_path / "mv", marker=ready["marker"])


def test_seed_bootstrap_is_the_20_11_function(x):
    import r1_u_test as ru

    assert x.ru is ru and x.seed_bootstrap is ru.seed_bootstrap


# ------------------------------------------------------------------------------------------------ real runs
def test_size_context_switches_and_restores_the_config(x):
    import e2_tune
    import f3_test as f3

    before = e2_tune.CONFIG
    with x.size_context(16):
        env = f3.make_env("nominal")
        assert env.cfg.n_sensors == 16 and env.n_agents == 16 and env.state_dim == 9 * 16 + 14
        x.check_env(env, 16)
        with pytest.raises(RuntimeError, match="sensors"):
            x.check_env(env, 24)
    assert e2_tune.CONFIG == before and f3.make_env("nominal").cfg.n_sensors == 8
    with pytest.raises(RuntimeError, match="sensors"):
        x.check_env(f3.make_env("nominal"), 16)  # an 8-sensor env is refused at N = 16
    with pytest.raises(ValueError), x.size_context(12):
        pass
    assert e2_tune.CONFIG == before


def test_check_env_catches_a_wrong_compute_rate(x):
    import f3_test as f3

    with x.size_context(24):
        env = f3.make_env("nominal")
        object.__setattr__(env.cfg, "uav_compute_hz", 3037877644.5754967)  # the N = 8 value at N = 24
        with pytest.raises(RuntimeError, match="uav_compute_hz"):
            x.check_env(env, 24)


def test_check_learner_refuses_an_eight_actor_learner_at_n16(x):
    import e2_tune as e2
    import f3_test as f3

    ck = ROOT / "results/r1_m3_train_2026-12-14/seed0"
    if not (ck / "final.pt").is_file():
        pytest.skip("stored N = 8 checkpoint not present")
    env8 = f3.make_env("nominal")
    lrn, _ = e2._learner(str(ck), env8)
    x.check_learner(lrn, 8)
    with pytest.raises(RuntimeError, match="actors"):
        x.check_learner(lrn, 16)
    rel = "results/r1_m3_train_2026-12-14/seed0"
    with pytest.raises(ValueError, match="n_sensors"):  # its manifest says 8 sensors
        x.check_checkpoint_meta(rel, 16, M3)
    x.check_checkpoint_meta(rel, 8, M3, allow_n8=True)
    with pytest.raises(ValueError):
        x._run_job(16, M3, "nominal", rel, [2000], "equality")


@pytest.mark.parametrize("n", (8, 16, 24))
def test_equality_with_f1_stored_rows_ten_seeds(x, n):
    if not F1.is_file():
        pytest.skip("stored F1 rows not present")
    res = x.equality([n], EQ10)
    assert res["max_diff"][n] <= 1e-9 and res["n_compared"][n] == 4 * len(EQ10)  # 2 arms x ws, success_E


def test_equality_detects_a_difference_and_refuses_other_seeds(x, tmp_path):
    if not F1.is_file():
        pytest.skip("stored F1 rows not present")
    df = pd.read_csv(F1)
    sel = (df["N"] == 16) & (df["policy"] == "DecOpportunisticPaced(m=2,k=2)") & (df["seed"] == 2003)
    assert sel.sum() >= 1
    df.loc[sel, "ws"] += 1e-6
    p = tmp_path / "per_episode.csv"
    df.to_csv(p, index=False)
    with pytest.raises(x.ReproductionError, match="ws"):
        x.equality([16], EQ10[:5], stored=p)
    for seeds in ([9200], [9300], [5000], [2100], [1000]):
        with pytest.raises(ValueError):
            x.equality([16], seeds)
    with pytest.raises(ValueError):
        x.equality([12], EQ10)
    with pytest.raises(ValueError, match="stored"):
        x.equality([16], [2000, 2001], stored=tmp_path / "missing.csv")


def test_rule_rows_equal_the_20_11_path_at_n16_and_have_energy(x):
    import f3_test as f3
    import r1_ext_val as ev
    import r1_test as rt

    seeds = [2000, 2001]
    for arm in (M2, PACED, LYAP):
        df, cnt = x._run_job(16, arm, "O1", "-", seeds, "equality")
        assert cnt is None and list(df.columns) == COLS and (df["N"] == 16).all() and (df["arm"] == arm).all()
        assert np.isfinite(df["energy"]).all() and (df["energy"] > 0).all() and (df["checkpoint"] == "-").all()
        with x.size_context(16):
            if arm == M2:
                ref = pd.DataFrame(rt.rb.default_runner("M2", "O1", seeds, None))
            elif arm == PACED:
                ref = pd.DataFrame(f3.run_reference("DecOppPaced", "O1", seeds))
            else:
                ref = ev._lyap_rows(0.01, "O1", seeds)
        for c in ("ws", "success_E", "success_I", "success_N", "window_success_E", "window_n_E"):
            if c not in ref:
                continue
            assert np.array_equal(df[c].to_numpy(float), ref[c].to_numpy(float), equal_nan=True), (arm, c)


def test_energy_is_the_sum_of_task_energies(x):
    import f3_test as f3

    with x.size_context(16):
        env = f3.make_env("nominal")
        tap = x.EnergyTap(env)
        env.reset(seed=2000)
        manual = 0.0
        pol = x.make_rule(M2)
        rng = np.random.default_rng(2000)
        obs = env.reset(seed=2000)[0]
        manual = 0.0
        for _ in range(env.cfg.n_slots):
            obs, _r, _t, _tr, inf = env.step(pol.act(env, obs, rng))
            manual += sum(o.energy_j for o in inf["outcomes"])
        assert tap.energy[2000] == pytest.approx(manual, rel=1e-12) and manual > 0


# ---- tiny throwaway checkpoints at N = 16 (training seeds 0-2, 2 episodes), end-to-end
def _train(args):
    r = subprocess.run([sys.executable, TRAIN, *args], check=False, capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "UAVMEC_TORCH_THREADS": "1"})
    assert r.returncode == 0, r.stderr


@pytest.fixture(scope="module")
def tiny(x, tmp_path_factory):
    td = tmp_path_factory.mktemp("sg5") / "r1s_train"
    for kind in ("bounded", "unbounded"):
        for i in range(3):
            cmd = x.train_command(16, kind, i, str(td))
            _train([*cmd[2:], "--episodes", "2", "--set", "eval_every=1000", "--set", "ckpt_every=2",
                    "--set", "rollout_episodes=1", "--set", "minibatch=20", "--set", "epochs=1"])
    return str(td)


def test_preflight_accepts_tiny_checkpoints_and_refuses_wrong_ones(x, tiny, tmp_path):
    x.preflight_files(tiny, ROOT, sizes=(16,), episodes=2, strict=False)
    with pytest.raises(ValueError, match="training config"):
        x.preflight_files(tiny, ROOT, sizes=(16,), episodes=2)  # tiny settings are not the registered config
    with pytest.raises(ValueError, match="episode"):
        x.preflight_files(tiny, ROOT, sizes=(16,), episodes=50000, strict=False)
    with pytest.raises(FileNotFoundError):
        x.preflight_files(tiny, ROOT, sizes=(24,), episodes=2, strict=False)  # no N = 24 checkpoints there
    # a folder whose n16 checkpoints were trained with --n-sensors 8: its manifest names 8 sensors
    bad = tmp_path / "bad"
    for kind in ("bounded", "unbounded"):
        for i in range(3):
            d = bad / "n16" / f"{kind}_seed{i}"
            d.mkdir(parents=True)
            for f in ("final.pt", "manifest.json"):
                (d / f).write_bytes((Path(tiny) / "n16" / f"{kind}_seed{i}" / f).read_bytes())
            m = json.loads((d / "manifest.json").read_text())
            m["cli_args"]["n_sensors"] = 8
            (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="n_sensors"):
        x.preflight_files(str(bad), ROOT, sizes=(16,), episodes=2, strict=False)


def test_real_jobs_at_n16_every_arm(x, tiny):
    seeds = [2000, 2001]
    cks = x.checkpoints(16, tiny)
    for arm in ARMS:
        for ck in cks.get(arm, ("-",)):
            df, cnt = x._run_job(16, arm, "nominal", ck, seeds, "equality")
            assert len(df) == 2 and (df["N"] == 16).all() and list(df.columns) == COLS
            assert np.isfinite(df["ws"]).all() and np.isfinite(df["energy"]).all()
            if arm in (M3, M3U):
                assert cnt["N"] == 16 and cnt["n_actions"] == 2 * 10 * 16  # seeds x slots x 16 sensors
                assert cnt["n_shield_changed"] >= 0 and cnt["n_above_cap"] >= 0
                assert (df["violations"] >= 0).all() and not df[["cap_violations", "reserved_violations"]].isna().any().any()
            else:
                assert cnt is None


def test_a_learner_with_the_wrong_bound_is_refused(x, tiny, monkeypatch):
    real, cks = x.ev._build_learner, x.checkpoints(16, tiny)
    monkeypatch.setattr(x, "check_checkpoint_meta", lambda *a, **k: None)  # the flag check itself, without other guards
    for arm, name, other in ((M3, "unbounded", M3U), (M3U, "fix_m", M3)):
        def wrong(_a, _ck, env, name=name, other=other):
            lrn = real(name, cks[other][0], env)
            if not hasattr(lrn, "set_active"):
                lrn.set_active = lambda _v: None
            return lrn
        monkeypatch.setattr(x.ev, "_build_learner", wrong)
        with pytest.raises(ValueError, match="bounded="):
            x._run_job(16, arm, "nominal", cks[arm][0], [2000], "equality")


def test_complete_refuses_a_nominal_episode_without_emergency_success(x, monkeypatch):
    monkeypatch.setattr(x, "SIZES", (16,))
    monkeypatch.setattr(x, "ARMS", (M2,))
    monkeypatch.setattr(x, "_cks", lambda n, arm, t: ("-",))
    df = pd.concat([pd.DataFrame({"N": 16, "arm": M2, "mode": m, "checkpoint": "-", "seed": x.TEST_SEEDS, "ws": 0.5,
                                  "window_n_E": 1, "energy": 1.0, "success_E": 0.5}) for m in x.MODES], ignore_index=True)
    x._complete(df, "unused")
    df.loc[(df["mode"] == "nominal") & (df["seed"] == x.TEST_SEEDS[3]), "success_E"] = np.nan
    with pytest.raises(ValueError, match="success_E"):
        x._complete(df, "unused")


def test_parallel_equals_serial_with_n_in_the_children(x, tiny):
    seeds = [2000, 2001]
    jobs = [(16, M2, "nominal", "-"), (24, PACED, "nominal", "-"), (16, LYAP, "O1", "-"),
            (16, M3U, "nominal", x.checkpoints(16, tiny)[M3U][0]), (24, M2, "O2", "-")]
    ser, par = {}, {}
    x.execute(jobs[:3] + jobs[4:], seeds, "equality", 1, lambda i, d, c: ser.__setitem__(i, d))
    x.execute(jobs[:3] + jobs[4:], seeds, "equality", 2, lambda i, d, c: par.__setitem__(i, d))
    assert sorted(ser) == sorted(par) == [0, 1, 2, 3]
    for i, frame in ser.items():
        pd.testing.assert_frame_equal(frame, par[i])
    assert {int(ser[1]["N"].iloc[0]), int(ser[0]["N"].iloc[0])} == {24, 16}
    cnts = {}
    x.execute([jobs[3]], seeds, "equality", 2, lambda i, d, c: cnts.__setitem__(i, c))
    assert cnts[0]["N"] == 16 and cnts[0]["n_actions"] == 320


def test_child_failure_stops_everything(x):
    jobs = [(16, M2, "nominal", "-"), (16, PACED, "nominal", "-"), (24, LYAP, "nominal", "-")]
    with pytest.raises(RuntimeError, match="injected"):
        x.execute(jobs, [2000], "equality", 2, lambda *a: None, fail_arm=PACED)


def test_real_dryrun_end_to_end_at_n16_tiny(x, tiny, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(x, "DRY_SEEDS", [1000, 1001])
    monkeypatch.setattr(x, "TEST_SEEDS", [1000, 1001])
    out = tmp_path / "dry"
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_text("a")
    x.dryrun(out, tiny, [1000, 1001], workers=1, root=ROOT, files=["configs/lin2025_v3_3.yaml"], git=fake_git(),
             sizes=(16,), modes=("nominal", "O3"), episodes=2, strict=False)
    shown = capsys.readouterr().out
    man = json.loads((out / "manifest.json").read_text())
    summ = json.loads((out / "summary.json").read_text())
    assert man["completed"] and man["full_dryrun"] is False and summ["technical_ok"] is True
    rows = pd.read_csv(out / man["hidden_dir"] / "per_episode.csv")
    assert len(rows) == 9 * 2 * 2 and set(rows["N"]) == {16}
    for v in rows["ws"]:
        assert repr(float(v)) not in shown + (out / "summary.json").read_text()
    assert summ["per_size"]["16"]["n_actors"] == 16
    # the probe-style job on the final-run path (kind final) needs the guard and runs the same code
    mk = tmp_path / "m.json"
    o2 = tmp_path / "o2"
    mk.write_text(json.dumps({"voided": True, "completed": False, "out": str(o2)}))
    df, cnt = x._run_job(16, M3U, "nominal", x.checkpoints(16, tiny)[M3U][1], [1000, 1001], "final", None,
                         {"marker": str(mk), "out": str(o2)})
    assert len(df) == 2 and cnt["n_actions"] == 320


def test_main_cli_refuses_closed_seeds_and_has_all_commands(x, capsys):
    with pytest.raises(SystemExit):
        x.main(["run", "--out", "/tmp/never", "--final-test", "--frozen", "/tmp/none.json", "--n", "16"])
    for cmd in ("equality", "dryrun", "freeze", "run", "analyse"):
        with pytest.raises(SystemExit) as e:
            x.main([cmd, "--help"])
        assert e.value.code == 0
    capsys.readouterr()
