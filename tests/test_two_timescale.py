"""Two-timescale evaluation loop (design 14.4, 14.5; spec 18.8). Untrained learners, calibration seeds only."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from uavmec.agents.factory import make_learner
from uavmec.config import load_config
from uavmec.control.arbiter import MockLLMClient, PDArbiter, RuleArbiter, Trigger
from uavmec.control.two_timescale import SlowLoop, run_episodes
from uavmec.env.lin_env import LinMECEnv
from uavmec.eval.metrics import summarize_prio

TCFG = yaml.safe_load(Path("configs/train_lin2025.yaml").read_text())
SEEDS = [1000, 1001, 1002]


def setup():
    e = LinMECEnv(load_config("configs/lin2025_v3_3.yaml"), sic=True, mode="POS")
    return e, make_learner("fast_loop", e, TCFG, fos=False, seed=0)


def test_no_slow_loop_equals_plain_greedy_loop():
    e, lrn = setup()
    rows, slots = run_episodes(e, lrn, SEEDS, SlowLoop("none"))
    for seed, row in zip(SEEDS, rows, strict=True):
        obs, info = e.reset(seed=seed)
        outs = []
        while True:
            obs, _r, _t, tr, info2 = e.step(lrn.act(obs, info["state"], explore=False))
            info = info2
            outs.append(info["outcomes"])
            if tr:
                break
        assert row["ws"] == pytest.approx(summarize_prio(outs, e.cfg.class_weights)["weighted_success"])
        assert row["violations"] == 0 and row["n_directive_slots"] == 0
    assert len(slots) == 10 * len(SEEDS) and {"u", "m"} <= set(slots[0])


def test_triggered_rule_always_firing_applies_edf_directives_without_violations():
    e, lrn = setup()
    loop = SlowLoop("rule", arbiter=RuleArbiter(1.0, 0.25, 1, class_first=False), trigger=Trigger(-1.0, -1.0),
                    fallback=RuleArbiter(1.0, 0.25, 1, class_first=False))
    rows, slots = run_episodes(e, lrn, SEEDS, loop)
    assert all(r["violations"] == 0 for r in rows)
    assert sum(r["n_directive_slots"] for r in rows) == 30  # TTL 3, cool-down: fires at 0, 3, 6, 9
    assert sum(r["n_triggers"] for r in rows) == 12
    assert all(s["class_first"] is False for s in slots)


def test_pd_lambda_carries_over_cycles():
    e, lrn = setup()
    pd = PDArbiter(eta_E=1.0, eps_E=0.0, class_first=False)
    rows, _ = run_episodes(e, lrn, SEEDS, SlowLoop("pd", arbiter=pd, fallback=RuleArbiter(2.5, 2.5, 0)))
    assert rows[0]["lam_start"] == 0.0
    assert rows[1]["lam_start"] == pytest.approx(rows[0]["lam_end"]) and rows[2]["lam_start"] > 0.0


def test_llm_triggered_with_invalid_mock_uses_rule_and_counts_calls():
    e, lrn = setup()
    rule = RuleArbiter(1.0, 0.5, 1, class_first=False)
    from uavmec.control.arbiter import LLMArbiter

    loop = SlowLoop("llm", arbiter=LLMArbiter(MockLLMClient(0.5, invalid_rate=1.0), rule), trigger=Trigger(-1, -1),
                    fallback=rule)
    rows, slots = run_episodes(e, lrn, SEEDS[:1], loop)
    assert rows[0]["n_calls"] == rows[0]["n_triggers"] > 0 and rows[0]["n_fallbacks"] == rows[0]["n_calls"]
    assert {s["source"] for s in slots} <= {"default", "fallback_rule"} and rows[0]["violations"] == 0


def test_forced_llm_calls_every_slot_up_to_cap():
    e, lrn = setup()
    rule = RuleArbiter(1.0, 0.5, 1, class_first=False)
    from uavmec.control.arbiter import LLMArbiter

    loop = SlowLoop("llm_forced", arbiter=LLMArbiter(MockLLMClient(0.5), rule), fallback=rule, max_calls=15)
    rows, _ = run_episodes(e, lrn, SEEDS[:2], loop)
    assert [r["n_calls"] for r in rows] == [10, 5]


def test_mappo_runs_without_slow_loop():
    e = LinMECEnv(load_config("configs/lin2025_v3_3.yaml"), sic=True, mode="POS")
    lrn = make_learner("mappo", e, TCFG, fos=False, seed=0)
    rows, slots = run_episodes(e, lrn, SEEDS[:1], SlowLoop("none"))
    assert 0.0 <= rows[0]["ws"] <= 1.0 and np.isnan(slots[0]["u"])


def test_rows_report_window_emergency_success_under_ood():
    e = LinMECEnv(load_config("configs/lin2025_v3_3.yaml", ood_scenario="cpu_drop"), sic=True, mode="POS")
    lrn = make_learner("fast_loop", e, TCFG, fos=False, seed=0)
    rows, _ = run_episodes(e, lrn, SEEDS, SlowLoop("none"))
    assert all("window_success_E" in r and "window_n_E" in r for r in rows)
    e0, lrn0 = setup()
    rows0, _ = run_episodes(e0, lrn0, SEEDS[:1], SlowLoop("none"))
    assert np.isnan(rows0[0]["window_success_E"]) and rows0[0]["window_n_E"] == 0
