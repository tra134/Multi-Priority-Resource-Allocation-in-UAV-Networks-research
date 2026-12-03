"""M3' learner, M4'-Rule grid, v2 runtime, LocalLLM pipeline (mock client) and the v2 run loop (spec 20, E-26 to E-30).

Written after the code (disclosed in the log); complements tests/test_residual_m2_m3_m4.py, which was written first.
Calibration seeds 1000-1099 only. No network, no GPU, no real model.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from uavmec.agents import residual_m2 as r
from uavmec.agents.factory import make_learner
from uavmec.baselines import policies as P
from uavmec.config import load_config
from uavmec.control.arbiter import arbiter_summary
from uavmec.control.m4 import FORBIDDEN_RE, HybridTrigger, TriggerStats
from uavmec.env.lin_env import LinMECEnv

CFG33 = "configs/lin2025_v3_3.yaml"


def env33(**ov):
    return LinMECEnv(load_config(CFG33, **ov), sic=True, mode="POS")


def tcfg(**ov):
    c = yaml.safe_load(Path("configs/train_residual.yaml").read_text())
    c["res_gru"].update(ov)
    return c


def learner(env, seed=0, **ov):
    return make_learner("res_gru", env, tcfg(**ov), False, seed)


def run_episode(env, lr, seed, explore=False):
    obs, info = env.reset(seed=seed)
    state, acts_all = info["state"], []
    while True:
        acts = lr.act(obs, state, explore)
        acts_all.append(acts)
        nobs, rew, term, trunc, info = env.step(acts)
        if explore:
            lr.observe(obs, state, rew, nobs, info["state"], bool(term or trunc))
            lr.update()
        obs, state = nobs, info["state"]
        if term or trunc:
            return acts_all


# ----------------------------------------------------------------------------------------------------- M3' learner
@pytest.mark.parametrize("seed", [1000, 1001])
def test_fresh_learner_equals_m2_at_step_zero(seed):
    env, ref = env33(), env33()
    got = run_episode(env, learner(env), seed)
    obs, _ = ref.reset(seed=seed)
    m2, rng = P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0), np.random.default_rng(0)
    for acts in got:
        want = m2.act(ref, obs, rng)
        assert acts == want
        obs, *_ = ref.step(want)


def test_actor_input_is_obs_i_only_and_hidden_state_is_recurrent():
    env = env33()
    lr = learner(env)
    assert lr.actors[0].trunk[0].in_features == env.obs_dim == 23
    assert all(torch.count_nonzero(a.head.weight) == 0 and torch.count_nonzero(a.head.bias) == 0 for a in lr.actors)


def test_update_moves_the_head_and_keeps_the_residual_bounded():
    env = env33()
    lr = learner(env, rollout_episodes=2)
    for s in range(1000, 1004):
        run_episode(env, lr, s, explore=True)
    assert lr.n_updates >= 1
    assert any(torch.count_nonzero(a.head.weight) > 0 for a in lr.actors)
    assert np.all(np.abs(lr.last_residual) <= 1.0)


def test_state_dict_roundtrip_and_arch_check():
    env = env33()
    a, b = learner(env, seed=0), learner(env, seed=1)
    for p in a.actors[0].parameters():
        torch.nn.init.normal_(p, std=0.1) if p.dim() > 1 else torch.nn.init.uniform_(p, -0.1, 0.1)
    b.load_state_dict(a.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.actors.parameters(), b.actors.parameters(), strict=True))
    with pytest.raises(ValueError):
        b.load_state_dict({**a.state_dict(), "arch": "gru"})


# ------------------------------------------------------------------------------------------------------ M4'-Rule
def test_rule_grid_has_12_valid_distinct_configurations():
    assert len(r.M4_RULE_GRID) == 12 == len(set(r.M4_RULE_GRID))
    cfg = env33().cfg
    summary = {"n_subcarriers": cfg.n_subcarriers}
    for i, (g, rr, ttl) in enumerate(r.M4_RULE_GRID):
        d = r.rule_from_config(i).decide(summary)
        assert r.validate_directive_v2(d, cfg) is not None
        assert (d.gamma_emg, len(d.reserved_subcarriers), d.ttl_slots, d.source) == (g, rr, ttl, "rule")
    with pytest.raises(ValueError):
        r.RuleArbiterV2(0.9, 0)


# ----------------------------------------------------------------------------------------- v2 runtime (O-29)
SUMMARY = {"n_subcarriers": 4}
GOOD = json.dumps({"gamma_emg": 1.5, "reserved_subcarriers": [3], "ttl_slots": 3, "source": "llm"})


def runtime():
    return r.ArbiterRuntimeV2(r.RuleArbiterV2(2.0, 1, 3), timeout_slots=2)


def test_runtime_latency_and_timeout_two_slots():
    rt = runtime()
    assert rt.submit(GOOD, 0, 0.4, SUMMARY).source == "llm"  # L = 1: effective at 1
    assert rt.directive_for_slot(0) is r.DEFAULT_DIRECTIVE_V2 and rt.active_or_pending(0)
    assert rt.directive_for_slot(1).source == "llm" and rt.directive_for_slot(3).source == "llm"
    assert rt.directive_for_slot(4) is r.DEFAULT_DIRECTIVE_V2
    rt = runtime()
    assert rt.submit(GOOD, 0, 2.0, SUMMARY) is not None  # exactly 2 slots is accepted
    assert rt.directive_for_slot(1) is r.DEFAULT_DIRECTIVE_V2 and rt.directive_for_slot(2).source == "llm"
    rt = runtime()
    assert rt.submit(GOOD, 0, 2.001, SUMMARY) is None  # above 2 slots: the rule at t + 2
    assert rt.n_fallbacks == 1 and rt.directive_for_slot(1) is r.DEFAULT_DIRECTIVE_V2
    d = rt.directive_for_slot(2)
    assert d.source == "fallback_rule" and d.gamma_emg == 2.0


@pytest.mark.parametrize("bad", ["{not json", json.dumps({"gamma_emg": 3.0, "reserved_subcarriers": [],
                                                           "ttl_slots": 3, "source": "llm"}), "", "[]"])
def test_runtime_invalid_answer_falls_back_to_rule(bad):
    rt = runtime()
    assert rt.submit(bad, 5, 0.2, SUMMARY) is None
    assert rt.directive_for_slot(6).source == "fallback_rule" and rt.n_fallbacks == 1


# ---------------------------------------------------------------------------------------- prompt and run loop
def _summary_env():
    env = env33()
    env.reset(seed=1000)
    return arbiter_summary(env, [], 0.0)


def test_prompt_has_five_blocks_no_forbidden_word_and_fits_the_gate():
    p = r.build_m4v2_prompt(_summary_env(), TriggerStats(0.1, 0.02, 3), r.DirectiveV2(1.5, frozenset(), 3, "rule"))
    heads = [ln for ln in p.splitlines() if ln in ("ROLE", "CONSTRAINTS", "STATE", "RULES", "OUTPUT")]
    assert heads == ["ROLE", "CONSTRAINTS", "STATE", "RULES", "OUTPUT"]
    assert FORBIDDEN_RE.search(p) is None
    assert len(p) <= 1800 and "gamma_emg" in p and "alpha_cap" not in p


def _trigger():
    return HybridTrigger(tau_u=1e9, tau_v=-1.0, tau_k=1.0, inert=("u",))  # v fires as soon as the window is full


@pytest.mark.parametrize("which", ["rule", "llm_fast", "llm_slow", "llm_invalid"])
def test_run_loop_is_safe_for_every_arbiter_branch(which):
    env = env33()
    fb = r.RuleArbiterV2(2.0, 1, 3)
    if which == "rule":
        arb = fb
    else:
        client = {"llm_fast": r.MockLocalLLMClient(0.5), "llm_slow": r.MockLocalLLMClient(3.0),
                  "llm_invalid": r.MockLocalLLMClient(0.5, invalid_rate=1.0)}[which]
        arb = r.LocalLLMArbiter(client, fb)
    rows, recs = r.run_m4v2_episodes(env, r.M2Acting(env), [1000, 1001, 1002], _trigger(), arb, fb)
    assert len(rows) == 3 and all(x["violations"] == 0 for x in rows)
    assert sum(x["n_triggers"] for x in rows) > 0 and sum(x["n_directive_slots"] for x in rows) > 0
    if which in ("llm_slow", "llm_invalid"):
        assert sum(x["n_fallbacks"] for x in rows) == sum(x["n_calls"] for x in rows) > 0
    assert all(1.0 <= s["gamma_emg"] <= 2.0 for s in recs)


def test_run_loop_with_default_arbiter_off_equals_pure_m2():
    """No trigger ever fires: the run is M2 itself (per-episode WS equals DecOppPacedPrio's on the same seeds)."""
    from uavmec.control.m4 import run_m4_episodes  # noqa: F401  (the E3/M4 loop is untouched)
    from uavmec.eval.metrics import summarize_prio

    env, ref = env33(), env33()
    never = HybridTrigger(1e9, 1e9, 99.0, inert=("u",))
    rows, _ = r.run_m4v2_episodes(env, r.M2Acting(env), [1000, 1001], never, r.RuleArbiterV2(2.0, 1, 3),
                                  r.RuleArbiterV2(2.0, 1, 3))
    m2, rng = P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0), np.random.default_rng(0)
    for row, seed in zip(rows, (1000, 1001), strict=True):
        obs, _ = ref.reset(seed=seed)
        hist = []
        for _ in range(ref.cfg.n_slots):
            obs, _r, _t, _tr, info = ref.step(m2.act(ref, obs, rng))
            hist.append(info["outcomes"])
        s = summarize_prio(hist, ref.cfg.class_weights)
        assert row["ws"] == s["weighted_success"] and row["success_E"] == s["success_E"]
        assert row["n_directive_slots"] == 0


def test_local_llm_that_always_fails_instantly_equals_the_rule_branch():
    """Parity: a mock client with latency 0 and every answer invalid makes the runtime use the rule directive at the
    same slot, so the run equals M4'-Rule (same trigger, same seeds)."""
    fb = r.RuleArbiterV2(2.0, 1, 3)
    out = []
    for arb in (fb, r.LocalLLMArbiter(r.MockLocalLLMClient(0.0, invalid_rate=1.0), fb)):
        env = env33()
        rows, _ = r.run_m4v2_episodes(env, r.M2Acting(env), [1000, 1001, 1002], _trigger(), arb, fb)
        out.append([(x["ws"], x["success_E"], x["n_directive_slots"], x["n_triggers"]) for x in rows])
    assert out[0] == out[1]


def test_policy_ignores_invalid_reserved_indices_and_keeps_one_free_carrier():
    env = env33()
    obs, _ = env.reset(seed=1000)
    pol, rng = r.ResidualM2(2.0, 3.0, 2.0), np.random.default_rng(0)
    # (directive set, effective reserved set after filtering and the M - 1 cut)
    for res, eff in ((frozenset(range(4)), {0, 1, 2}), (frozenset({9}), set()), (frozenset({-1, 2}), {2})):
        acts = pol.act(env, obs, rng, directive=r.DirectiveV2(1.0, res, 3, "rule"))
        for i, a in enumerate(acts):
            if a.target > 0 and int(env.task_classes[i]) != 0:
                assert a.subcarrier not in eff and 0 <= a.subcarrier < env.cfg.n_subcarriers


def test_colab_driver_command_mirror_and_restore(tmp_path):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("colab_m3_train", "scripts/colab_m3_train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["colab_m3_train"] = m
    spec.loader.exec_module(m)
    cmd = m.train_command(2, tmp_path / "s2", 50_000, "py")
    assert cmd[:2] == ["py", "scripts/train.py"] and "--resume" in cmd and cmd[cmd.index("--algo") + 1] == "res_gru"
    assert cmd[cmd.index("--seed") + 1] == "2" and cmd[cmd.index("--episodes") + 1] == "50000"
    src, drive, back = tmp_path / "src", tmp_path / "drive", tmp_path / "back"
    src.mkdir()
    (src / "ckpt.pt").write_bytes(b"abc")
    (src / "train_log.csv").write_text("x")
    assert sorted(m.mirror(src, drive)) == ["ckpt.pt", "train_log.csv"]
    assert m.mirror(src, drive) == []  # nothing new
    assert m.restore(drive, back) and (back / "ckpt.pt").read_bytes() == b"abc"
    assert not m.restore(drive, back)  # local checkpoint exists: not overwritten
    assert not list(drive.glob(".*.tmp"))
