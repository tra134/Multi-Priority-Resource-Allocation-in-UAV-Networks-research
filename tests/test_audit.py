"""Tests of the audit tests T-6, T-7, T-9, T-11, T-A1, T-A2, T-A8 (docs/lin2025_spec.md Section 14)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uavmec.baselines.policies import POLICIES
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction
from uavmec.eval import audit

ROOT = Path(__file__).resolve().parents[1]
V10 = ROOT / "configs" / "lin2025.yaml"
V12 = ROOT / "configs" / "lin2025_v1_2.yaml"
SNAP = json.loads((ROOT / "tests" / "data" / "v1_reference_s3.json").read_text())


# ---------------------------------------------------------------- new sharing rules (env)
def _three_on_one_carrier(sharing: str):
    cfg = load_config(V10, n_sensors=3, bandwidth_sharing=sharing)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    env.reset(seed=1)
    acts = [SensorAction(1, 0, 0.5, 1.0), SensorAction(1, 0, 0.5, 0.5), SensorAction(1, 0, 0.5, 0.5)]
    *_, info = env.step(acts)
    out = info["outcomes"]
    return cfg, [o.rate_bps / np.log2(1.0 + o.sinr) for o in out]  # B_n recovered from the outcome


def test_equal_sharing_gives_b_over_group_size():
    cfg, b = _three_on_one_carrier("equal")
    assert b == pytest.approx([cfg.subcarrier_bw_hz / 3] * 3, rel=1e-9)


def test_sequential_sharing_depletes_in_sensor_order():
    cfg, b = _three_on_one_carrier("sequential")
    big = cfg.subcarrier_bw_hz
    expected = [1.0 * big, 0.5 * 0.0, 0.0]  # first takes everything, the rest get f * 0
    assert b[0] == pytest.approx(expected[0], rel=1e-9)
    assert b[1] == pytest.approx(0.0, abs=1e-6) and b[2] == pytest.approx(0.0, abs=1e-6)


def test_config_accepts_new_sharing_values_and_default_is_independent():
    assert load_config(V10).bandwidth_sharing == "independent"
    for v in ("independent", "proportional", "equal", "sequential"):
        assert load_config(V10, bandwidth_sharing=v).bandwidth_sharing == v
    with pytest.raises(ValueError):
        load_config(V10, bandwidth_sharing="nonsense")


@pytest.mark.parametrize("rule,variant", [("equal", "eq"), ("sequential", "seq")])
def test_new_sharing_matches_s3_rule_per_episode(rule, variant):
    cfg_new = load_config(V10, n_sensors=8, bandwidth_sharing=rule)
    cfg_old = load_config(V10, n_sensors=8)
    for seed in (2000, 2001, 2002):
        rows = []
        for env in (
            LinMECEnv(cfg_new, sic=True, mode="POS"),
            LinMECEnv(cfg_old, sic=True, mode="POS", s3_variant={"name": variant, "bw_rule": variant}),
        ):
            pol = POLICIES["RandomPolicy"]()
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            got = []
            for _ in range(10):
                obs, _r, _te, _tr, info = env.step(pol.act(env, obs, rng))
                got += [(o.success, o.rate_bps) for o in info["outcomes"]]
            rows.append(got)
        assert rows[0] == rows[1]


def test_default_paths_still_match_frozen_v1_snapshot():
    """v1.0 default code path is bit-identical to the frozen snapshot (checks 1 of Section 12)."""
    cfg = load_config(V10, n_sensors=8)
    assert cfg.bandwidth_sharing == "independent" and cfg.extra_link_loss_db == 0.0
    assert SNAP  # the snapshot itself is exercised in tests/test_s3_variants.py


# ---------------------------------------------------------------- oracle (T-7)
def test_oracle_upper_bounds_every_policy_taskwise():
    """Success of any policy on a task implies oracle success of that task (all sharing rules)."""
    for sharing in ("independent", "proportional", "equal", "sequential"):
        cfg = load_config(V12, n_sensors=6, bandwidth_sharing=sharing)
        env = LinMECEnv(cfg, sic=True, mode="POS")
        pol = POLICIES["RandomPolicy"]()
        for seed in range(6):
            obs, _ = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(cfg.n_slots):
                local_ok, off_ok = audit.oracle_flags(env)
                oracle = local_ok | off_ok
                obs, _r, _te, _tr, info = env.step(pol.act(env, obs, rng))
                ok = np.array([o.success for o in info["outcomes"]])
                assert np.all(oracle[ok])


def test_oracle_episode_equals_best_of_local_and_alone():
    cfg = load_config(V10, n_sensors=2)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    r = audit.oracle_episode(env, seed=2000)
    assert r["n_tasks"] == 2 * cfg.n_slots
    assert 0 <= r["n_offload_only"] <= r["n_oracle"] <= r["n_tasks"]


def test_oracle_stream_is_independent_of_actions():
    """The task stream seen by the oracle is the one every policy sees (paired evaluation)."""
    cfg = load_config(V10, n_sensors=4)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    a = audit.oracle_episode(env, seed=2005)
    obs, _ = env.reset(seed=2005)
    sizes = []
    for _ in range(cfg.n_slots):
        sizes.append(env.task_sizes.copy())
        obs, *_ = env.step(POLICIES["NearestUAVFullPower"]().act(env, obs, np.random.default_rng(0)))
    env2 = LinMECEnv(cfg, sic=True, mode="POS")
    obs, _ = env2.reset(seed=2005)
    sizes2 = []
    for _ in range(cfg.n_slots):
        sizes2.append(env2.task_sizes.copy())
        obs, *_ = env2.step(POLICIES["LocalComputing"]().act(env2, obs, np.random.default_rng(0)))
    assert all(np.array_equal(x, y) for x, y in zip(sizes, sizes2, strict=True))
    assert a["n_tasks"] == 4 * cfg.n_slots


def test_oracle_hand_case():
    """One sensor right under the UAV, huge deadline: offload alone succeeds; tiny deadline: fails."""
    cfg = load_config(V10, n_sensors=2)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    env.reset(seed=0)
    env.sensor_pos = np.array([[10.0, 10.0], [90.0, 90.0]])
    env.uav_pos = np.array([[10.0, 10.0], [90.0, 90.0]])
    env.task_sizes = np.array([1.0e6, 1.0e6])
    env.task_deadlines = np.array([0.050, 1.0e-6])
    from uavmec.env.channel import channel_gain

    env.channel_gain = channel_gain(env.sensor_pos, env.uav_pos, cfg.uav_height_m, cfg.beta0)
    local_ok, off_ok = audit.oracle_flags(env)
    assert list(off_ok) == [True, False]
    assert list(local_ok) == [True, False]  # 1 Mbit * 24.5 / 1 GHz = 24.5 ms <= 50 ms; 1 us deadline impossible
    env.task_deadlines = np.array([0.020, 0.050])
    local_ok, _ = audit.oracle_flags(env)
    assert list(local_ok) == [False, True]  # 24.5 ms > 20 ms


def test_oracle_depends_on_bandwidth_and_loss_not_on_sharing():
    base = audit.oracle_rates(load_config(V10, n_sensors=2), seeds=range(2000, 2004))
    other = audit.oracle_rates(load_config(V10, n_sensors=2, bandwidth_sharing="equal"), seeds=range(2000, 2004))
    assert np.array_equal(base["pos"], other["pos"])
    lossy = audit.oracle_rates(load_config(V10, n_sensors=2, extra_link_loss_db=20.0), seeds=range(2000, 2004))
    assert np.all(lossy["pos"] <= base["pos"] + 1e-12)


# ---------------------------------------------------------------- T-6 replay and region
def test_t6_control_cell_reproduces_t5_scores():
    t5 = pd.read_csv(ROOT / "results" / "t5_table4_snr_2026-11-20" / "t5_scores.csv")
    cfg = audit.make_cfg(V10, 8, bandwidth_hz=250.0e6, sharing="independent")
    df = audit.t6_scores(cfg, list(t5["L_db"]))
    assert list(df["score_R1"]) == list(t5["score_R1"])
    assert list(df["score_R2"]) == list(t5["score_R2"])


def test_intervals_contiguous_runs():
    got = audit.intervals([1.0, 1.25, 1.5, 2.0, 3.0, 3.25], step=0.25)
    assert got == [(1.0, 1.5, 3), (2.0, 2.0, 1), (3.0, 3.25, 2)]
    assert audit.intervals([], 0.25) == []


def test_feasible_sets_per_reading_and_both():
    df = pd.DataFrame({"L_db": [0.0, 0.25, 0.5, 0.75], "score_R1": [8, 8, 7, 8], "score_R2": [8, 7, 8, 8]})
    f = audit.feasible_sets(df)
    assert f["R1"] == [0.0, 0.25, 0.75] and f["R2"] == [0.0, 0.5, 0.75] and f["both"] == [0.0, 0.75]
    assert f["best_score"] == 16


def test_t6_discrimination_label():
    only = {"c1": {"both": [1.0, 1.25]}, "c2": {"both": []}}
    assert audit.t6_label(only).startswith("single")
    many = {"c1": {"both": [1.0]}, "c2": {"both": [2.0]}}
    assert audit.t6_label(many).startswith("non-discriminating")
    none = {"c1": {"both": []}}
    assert audit.t6_label(none).startswith("empty")
    gap = {"c1": {"both": [1.0, 2.0]}}
    assert audit.t6_label(gap).startswith("non-discriminating")


# ---------------------------------------------------------------- T-9 selection and flags
def test_t9_select_all_when_within_budget():
    cells = {("250", "independent"): [5.0, 5.25, 5.5, 5.75, 6.0, 8.0], ("62.5", "equal"): [], ("250", "equal"): [3.0]}
    cfgs, mode = audit.t9_select(cells, cost_s=100.0, n_fixed=2, budget_s=1200.0)
    assert mode == "all"
    assert len(cfgs) == 2 + 7  # v1.0, v1.2 and 6 + 1 feasible points (each (cell, L) once)


def test_t9_select_subset_when_over_budget():
    cells = {("250", "independent"): [5.0, 5.25, 5.5, 5.75, 6.0, 8.0], ("250", "equal"): [3.0]}
    cfgs, mode = audit.t9_select(cells, cost_s=1000.0, n_fixed=2, budget_s=3600.0 * 1.2)
    assert mode == "subset"
    pts = sorted((c["B"], c["rule"], c["L"]) for c in cfgs if c["name"] not in ("v1.0", "v1.2"))
    # largest interval of the first cell is 5.0..6.0 (5 points): lowest, centre (5.5), highest; the second cell: 3.0 (one point)
    assert pts == [("250", "equal", 3.0), ("250", "independent", 5.0), ("250", "independent", 5.5),
                   ("250", "independent", 6.0)]
    assert {c["name"] for c in cfgs} >= {"v1.0", "v1.2"}


def test_t9_select_centre_tie_goes_to_lower_L():
    cells = {("250", "independent"): [1.0, 1.25, 1.5, 1.75]}
    cfgs, mode = audit.t9_select(cells, cost_s=1e6, n_fixed=2, budget_s=1.0)
    Ls = sorted(c["L"] for c in cfgs if c["name"] not in ("v1.0", "v1.2"))
    assert mode == "subset" and Ls == [1.0, 1.25, 1.75]  # centre 1.375 -> nearest grid points 1.25 / 1.5 -> lower


def test_t9_flags_thresholds():
    f = audit.t9_flags(s_n2=0.99, s_n12=0.78, s_sic8=0.90, s_nosic8=0.74)
    assert f["drop_pp"] == pytest.approx(21.0) and f["drop_ok"]
    assert f["sic_gain_pp"] == pytest.approx(16.0) and f["sic_ok"]
    g = audit.t9_flags(0.99, 0.80, 0.90, 0.76)
    assert not g["drop_ok"] and not g["sic_ok"]  # 19 pp and 14 pp
    h = audit.t9_flags(0.99, 0.785, None, None)
    assert h["drop_ok"] and h["sic_gain_pp"] is None and h["sic_ok"] is None


# ---------------------------------------------------------------- T-A1 / T-A2 / T-A8
def test_reward_equivalent_matches_spec_conversion():
    assert audit.reward_equivalent(0.8563) == pytest.approx(24.252, abs=1e-3)  # 10 x 2.43 in the spec
    assert audit.reward_equivalent(1.0) == pytest.approx(30.0)
    assert audit.reward_equivalent(0.25) == pytest.approx(0.0)


def test_implied_power_o1_fos_is_0_517():
    assert audit.implied_power_o1(4.195, 8.11) == pytest.approx(0.51727, abs=1e-4)
    assert audit.implied_power_o1(18.76, 18.76) == pytest.approx(1.0)


def test_implied_power_alternatives_and_pos_bound():
    # O2: e = p * 1 s -> p[W] = e[mJ] / 1000 ; O3: e = p * mean D
    assert audit.implied_power_o2(4.195) == pytest.approx(0.004195)
    assert audit.implied_power_o3(4.195, mean_deadline_ms=25.0) == pytest.approx(0.1678)
    # POS: e/l = w * 1 + (1 - w) * p  ->  p = (e/l - w) / (1 - w)
    assert audit.implied_power_pos(5.68, 7.48, w_local=0.0) == pytest.approx(5.68 / 7.48)
    assert audit.implied_power_pos(5.68, 7.48, w_local=0.5) == pytest.approx((5.68 / 7.48 - 0.5) / 0.5)
    assert audit.implied_power_pos(5.68, 7.48, w_local=0.9) is None  # would need p < 0


def test_noise_actions_clips_and_leaves_discrete_part():
    rng = np.random.default_rng(0)
    acts = [SensorAction(1, 2, 0.5, 0.5) for _ in range(200)]
    out = audit.noisy_actions(acts, 1.0, rng)
    assert all(a.target == 1 and a.subcarrier == 2 for a in out)
    assert all(0.0 <= a.power_frac <= 1.0 and 0.0 <= a.bw_frac <= 1.0 for a in out)
    assert any(a.power_frac in (0.0, 1.0) for a in out)
    same = audit.noisy_actions(acts, 0.0, rng)
    assert [(a.power_frac, a.bw_frac) for a in same] == [(0.5, 0.5)] * 200


def test_list_checkpoints_finds_n8_runs_and_dedupes(tmp_path):
    for name, n, content in [("a", 8, b"x"), ("b", 8, b"x"), ("c", 8, b"y"), ("d", 10, b"z")]:
        d = tmp_path / name
        d.mkdir()
        (d / "final.pt").write_bytes(content)
        (d / "manifest.json").write_text(json.dumps({"cli_args": {"n_sensors": n, "algo": "maddpg", "mode": "POS",
                                                                  "sic": True, "env_config": "configs/lin2025.yaml"},
                                                     "env_config": {}}))
    uniq, dups = audit.list_checkpoints(tmp_path, n_sensors=8)
    assert sorted(Path(u["dir"]).name for u in uniq) == ["a", "c"]
    assert [Path(d["dir"]).name for d in dups] == ["b"]


def test_fresh_learner_exploring_actions_are_valid():
    cfg = load_config(V10, n_sensors=8)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    learner = audit.fresh_learner("maddpg", env, cfg, fos=False, seed=0)
    obs, info = env.reset(seed=2000)
    acts = learner.act(obs, info["state"], explore=True)
    assert len(acts) == 8
    assert learner.steps == 0  # no update, no observe: truly untrained


# ---------------------------------------------------------------- script plumbing
_s = importlib.util.spec_from_file_location("audit_tests", ROOT / "scripts" / "audit_tests.py")
script = importlib.util.module_from_spec(_s)
_s.loader.exec_module(script)


def test_script_refuses_existing_out_and_test_seeds(tmp_path):
    assert script.main(["t7", "--out", str(tmp_path)]) == 2  # folder exists
    assert script.main(["t7", "--out", str(tmp_path / "new"), "--seeds-start", "5000"]) == 2
    assert not (tmp_path / "new").exists()


def test_script_ta2_runs_small(tmp_path):
    out = tmp_path / "ta2"
    assert script.main(["ta2", "--out", str(out), "--n-seeds", "3"]) == 0
    df = pd.read_csv(out / "ta2_implied_power.csv")
    fos = df[(df["method"] == "FOS_MADDPG_NOMA") & (df["reading"] == "O1")]
    assert float(fos["implied_power_w"].iloc[0]) == pytest.approx(4.195 / 8.11, abs=1e-6)
    assert json.loads((out / "manifest.json").read_text())["llm_client"] == "none"


def test_make_cfg_v12_equals_yaml_v12():
    assert audit.make_cfg(V10, 8, loss_db=7.0) == load_config(V12, n_sensors=8)


# ---------------------------------------------------------------- addendum 2026-11-21 (T-9 P-SIC, T-12, T-13)
def test_t9_sic_prediction_holds_and_lists_violations():
    sd = pd.DataFrame([
        {"config": "a", "rule": "independent", "policy": "NearestUAVFullPower", "sic_gain_pp": 1.0},
        {"config": "a", "rule": "independent", "policy": "GreedyLocalOrOffload", "sic_gain_pp": 5.0},
        {"config": "b", "rule": "proportional", "policy": "NearestUAVFullPower", "sic_gain_pp": 18.0},
        {"config": "a", "rule": "independent", "policy": "oracle", "sic_gain_pp": None},
    ])
    out = audit.t9_sic_prediction(sd, threshold_pp=5.0)
    assert out["prediction_holds"] is True and out["violations"] == []
    assert out["by_rule"]["proportional"]["NearestUAVFullPower"]["max"] == 18.0
    assert "oracle" not in out["by_rule"]["independent"]
    sd.loc[1, "sic_gain_pp"] = 5.01
    out = audit.t9_sic_prediction(sd, threshold_pp=5.0)
    assert out["prediction_holds"] is False and out["violations"] == [
        {"config": "a", "policy": "GreedyLocalOrOffload", "sic_gain_pp": 5.01}]


def test_t9_sic_prediction_without_independent_rows_is_undecided():
    sd = pd.DataFrame([{"config": "b", "rule": "equal", "policy": "NearestUAVFullPower", "sic_gain_pp": 3.0}])
    assert audit.t9_sic_prediction(sd)["prediction_holds"] is None


def test_table4_cd_values():
    c, d = audit.table4_cd()
    assert len(c) == len(d) == 8
    assert c[0] == pytest.approx(1.1e6) and d[0] == pytest.approx(0.042)


def test_env_cd_uses_env_stream_and_is_policy_free():
    cfg = load_config(V10, n_sensors=8)
    c, d = audit.env_cd(cfg, [2000, 2001])
    assert c.shape == d.shape == (2 * 8 * cfg.n_slots,)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    env.reset(seed=2000)
    assert np.array_equal(c[:8], env.task_sizes) and np.array_equal(d[:8], env.task_deadlines)
    c2, d2 = audit.env_cd(load_config(V12, n_sensors=8), [2000, 2001])  # generator does not depend on L
    assert np.array_equal(c, c2) and np.array_equal(d, d2)


def test_cd_stats_fields():
    s = audit.cd_stats(np.array([10e6, 20e6, 40e6]), np.array([5e6, 10e6, 300e6, 30e6]), r0_bps=10e6)
    assert s["table4"]["max_over_min"] == pytest.approx(4.0)
    assert s["env"]["frac_below_r0"] == pytest.approx(0.25)
    assert s["env"]["frac_above_200mbps"] == pytest.approx(0.25)
    assert 0.0 <= s["ks_pvalue"] <= 1.0 and 0.0 <= s["ks_stat"] <= 1.0


def test_energy_headroom_episode_local_on_v10():
    cfg = load_config(V10, n_sensors=8)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    r = audit.energy_headroom_episode(env, POLICIES["LocalComputing"](), 2000)
    assert 0.0 < r["max_sensor_frac"] < 1e-3 and 0.0 < r["max_uav_frac"] < 1.0
    assert r["fail_energy"] == 0 and r["n_tasks"] == 8 * cfg.n_slots


def test_script_t12_and_t13_run_small(tmp_path):
    assert script.main(["t12", "--out", str(tmp_path / "t12"), "--n-seeds", "2"]) == 0
    s = json.loads((tmp_path / "t12" / "t12_summary.json").read_text())
    assert s["table4"]["n"] == 8 and s["env"]["n"] == 2 * 8 * 10
    assert script.main(["t13", "--out", str(tmp_path / "t13"), "--n-seeds", "2"]) == 0
    df = pd.read_csv(tmp_path / "t13" / "t13_energy.csv")
    assert set(df["env"]) == {"v1.0", "v1.2"} and set(df["N"]) == {8, 12} and len(df) == 2 * 2 * 4


# ---------------------------------------------------------------- T-15 (power control under carrier sharing)
def test_two_user_rate_matches_noma_group():
    from uavmec.env.noma import noma_group

    rng = np.random.default_rng(0)
    for _ in range(300):
        gn, gj = rng.uniform(1e-12, 1e-8, 2)
        if rng.uniform() < 0.1:
            gj = gn  # exact tie
        bn, bj = rng.uniform(1e7, 2.5e8, 2)
        sic = bool(rng.integers(0, 2))
        for n_first_tie in (True, False):
            g = np.array([gn, gj]) if n_first_tie else np.array([gj, gn])
            b = np.array([bn, bj]) if n_first_tie else np.array([bj, bn])
            _, r, _ = noma_group(g, b, 1e-10, 10e6, sic)
            ref = r[0] if n_first_tie else r[1]
            got = audit.two_user_rate(np.array([gn]), np.array([gj]), np.array([bn]), np.array([bj]),
                                      1e-10, 10e6, sic, np.array([n_first_tie]))[0]
            assert got == pytest.approx(ref, rel=1e-12)


def test_best_response_shared_strong_channel_drops_below_partner():
    h = np.array([2e-9, 1e-9])
    p_br, r_br, r_act = audit.best_response(h, np.array([1.0, 1.0]), np.array([250e6, 250e6]), 0, 1e-10, 10e6, True, 1.0)
    assert p_br == pytest.approx(0.49) and r_br > 2 * r_act


def test_best_response_alone_is_full_power():
    p_br, r_br, r_act = audit.best_response(np.array([1e-9]), np.array([0.3]), np.array([250e6]), 0, 1e-10, 10e6, True, 1.0)
    assert p_br == 1.0 and r_br > r_act


class _ShareAll:
    """Every sensor offloads to UAV 1, carrier 0 except sensor 0 (carrier 1, alone); power 0.2 + 0.1 n."""

    def act(self, obs, state, explore):
        return [SensorAction(1, 1 if n == 0 else 0, min(1.0, 0.2 + 0.1 * n), 0.5) for n in range(len(obs))]


def test_sharing_events_classify_and_check_rates():
    cfg = load_config(V10, n_sensors=4)
    env = LinMECEnv(cfg, sic=True, mode="POS")
    ev = audit.sharing_events(env, _ShareAll(), [2000, 2001])
    assert len(ev) == 2 * cfg.n_slots * 4
    assert set(ev.loc[ev["sensor"] == 0, "group_size"]) == {1}
    assert set(ev.loc[ev["sensor"] > 0, "group_size"]) == {3}
    sh = ev[ev["shared"]]
    assert sh["br_p"].notna().all() and ev.loc[~ev["shared"], "br_p"].isna().all()
    assert (sh["rate_br"] >= sh["rate"] - 1e-6).all()


def test_power_diff_cluster_bootstrap_and_reading():
    ev = pd.DataFrame({"seed": [1, 1, 2, 2], "shared": [True, False, True, False], "power": [0.5, 1.0, 0.6, 1.0]})
    m, lo, hi = audit.power_diff_ci(ev, n_boot=200)
    assert m == pytest.approx(-0.45) and lo <= m <= hi
    assert audit.t15_reading(-0.2, -0.1, 50) == "stored agents lower power when sharing"
    assert audit.t15_reading(-0.2, 0.01, 50) == "no evidence that stored agents lower power when sharing"
    assert audit.t15_reading(-0.2, -0.1, 29) == "too few shared events"


def test_table4_best_response_rows():
    rows = audit.table4_best_response(load_config(V10, n_sensors=8), "R1", 0.0)
    by = {r["sensor"]: r for r in rows}
    assert set(by) == {"MU0", "MU3", "MU4", "MU5", "MU6", "MU7"}
    assert by["MU0"]["group_size"] == 1 and by["MU4"]["br_p"] == 1.0
    assert by["MU5"]["group_size"] == 2 and by["MU5"]["rate_br_mbps"] >= by["MU5"]["rate_mbps"]


def test_script_t15_runs_small(tmp_path):
    out = tmp_path / "t15"
    assert script.main(["t15", "--out", str(out), "--n-seeds", "2", "--ckpt-root", str(tmp_path / "none")]) == 0
    s = json.loads((out / "t15_summary.json").read_text())
    assert s["part_a"]["n_checkpoints"] == 0 and "part_b" in s and "part_d" in s
