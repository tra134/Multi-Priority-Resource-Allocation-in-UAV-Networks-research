"""Ablation of M3' (src/uavmec/agents/res_ablation.py): unbounded residual, no hard shield, one component masked.

Written before the module (TDD); each test fails with ImportError until it exists. Seeds: calibration 1000-1009 only.
No training run, no evaluation run, no network; the learner tests do at most two tiny PPO updates.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from uavmec.agents import residual_m2 as r
from uavmec.agents.pd_res import PDResMAPPO
from uavmec.baselines import policies as P
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

CFG33 = "configs/lin2025_v3_3.yaml"
SEEDS = tuple(range(1000, 1010))
DIRECTIVE = r.DirectiveV2(1.5, frozenset({3}), 3, "rule")
MASKS = {"m": (False, True, True), "k": (True, False, True), "b": (True, True, False)}


def ra():
    from uavmec.agents import res_ablation

    return res_ablation


def env33():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


def tcfg(**ov):
    c = yaml.safe_load(Path("configs/train_residual.yaml").read_text())["res_gru"]
    c.update(ov)
    return c


def build(cls, env, seed=0, **ov):
    cfg = env.cfg
    lr = cls(env.n_agents, env.obs_dim, env.state_dim, cfg.n_uavs, cfg.n_subcarriers, tcfg(**ov), False, seed)
    lr.bind_env(env)
    return lr


def randomise_heads(lr, seed=7):
    g = torch.Generator().manual_seed(seed)
    for a in lr.actors:
        a.head.weight.data = 0.5 * torch.randn(a.head.weight.shape, generator=g)
        a.head.bias.data = 0.5 * torch.randn(a.head.bias.shape, generator=g)


def rollout(env, seed, fn, directive=None):
    """Steps env with the actions of `fn(env, obs, t)`; yields (env, obs, t) before each step."""
    obs, _ = env.reset(seed=seed)
    t = 0
    while True:
        acts = fn(env, obs, t)
        obs, _r, _te, trunc, _i = env.step(acts)
        t += 1
        if trunc:
            return


def compare(pol_a, pol_b, seeds=SEEDS, scale=1.0, directive=None, steps_with="a"):
    """Both policies see the same env states and the same random residual; returns the list of (acts_a, acts_b)."""
    env, out = env33(), []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            res = scale * rng.uniform(-1, 1, size=(len(obs), 3))
            a = pol_a.act(env, obs, rng, residual=res, directive=directive)
            b = pol_b.act(env, obs, rng, residual=res, directive=directive)
            out.append((a, b))
            return a if steps_with == "a" else b

        rollout(env, seed, fn)
    return out


# ------------------------------------------------------------------------------------------- defaults = M3' (policy)
@pytest.mark.parametrize("directive", [None, DIRECTIVE])
def test_default_policy_is_bit_identical_to_residual_m2(directive):
    pairs = compare(r.ResidualM2(2.0, 3.0, 2.0), ra().ResidualM2Ablation(2.0, 3.0, 2.0), directive=directive)
    assert len(pairs) == 10 * len(SEEDS)  # 10 slots per episode
    assert all(a == b for a, b in pairs)
    assert len({tuple(x) for a, _ in pairs for x in [[(y.target, y.power_frac) for y in a]]}) > 1  # not all alike


@pytest.mark.parametrize("directive", [None, DIRECTIVE])
def test_default_policy_clips_like_residual_m2_for_out_of_range_input(directive):
    pairs = compare(r.ResidualM2(2.0, 3.0, 2.0), ra().ResidualM2Ablation(2.0, 3.0, 2.0), scale=4.0, directive=directive)
    assert all(a == b for a, b in pairs)


# --------------------------------------------------------------------------------------------- each option alone
def test_unbounded_equals_bounded_inside_the_bound_and_differs_outside():
    base, ub = ra().ResidualM2Ablation(), ra().ResidualM2Ablation(bounded=False)
    assert all(a == b for a, b in compare(base, ub, scale=1.0))
    pairs = compare(base, ub, scale=4.0)
    assert any(a != b for a, b in pairs)
    # the bounded policy fed 4x is the bounded policy fed the clipped value; the unbounded one is not
    env, rng = env33(), np.random.default_rng(1)
    obs, _ = env.reset(seed=1000)
    big = 4.0 * rng.uniform(-1, 1, (len(obs), 3))
    assert base.act(env, obs, rng, residual=big) == base.act(env, obs, rng, residual=np.clip(big, -1, 1))


def test_no_shield_changes_only_what_the_shield_would_change():
    sh = r.hard_shield(env33().cfg)
    base, ns = ra().ResidualM2Ablation(), ra().ResidualM2Ablation(shield=False)
    env, n_diff, n_all = env33(), 0, 0
    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            nonlocal n_diff, n_all
            res = rng.uniform(-1, 1, size=(len(obs), 3))
            a, b = base.act(env, obs, rng, residual=res), ns.act(env, obs, rng, residual=res)
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                n_all += 1
                n_diff += int(x != y)
                assert x == sh.project(env, i, y, r.ALPHA_SHIELD)  # shield(no_shield action) == default action
            return a

        rollout(env, seed, fn)
    assert 0 <= n_diff <= n_all  # how often it differs is measured elsewhere (count, not asserted)


@pytest.mark.parametrize("j,name", [(0, "m"), (1, "k"), (2, "b")])
def test_masked_component_equals_zeroed_residual_column(j, name):
    mask = ra().ResidualM2Ablation(active=MASKS[name])
    full = ra().ResidualM2Ablation()
    env = env33()
    for seed in SEEDS[:4]:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            res = rng.uniform(-1, 1, size=(len(obs), 3))
            z = res.copy()
            z[:, j] = 0.0
            a = mask.act(env, obs, rng, residual=res, directive=DIRECTIVE)
            assert a == full.act(env, obs, rng, residual=z, directive=DIRECTIVE)
            return a

        rollout(env, seed, fn)


def test_only_components_are_the_complement_of_fix_components():
    env, rng = env33(), np.random.default_rng(3)
    obs, _ = env.reset(seed=1001)
    res = rng.uniform(-1, 1, (len(obs), 3))
    for j, name in enumerate("mkb"):
        only = ra().ResidualM2Ablation(active=tuple(i == j for i in range(3)))
        z = np.zeros_like(res)
        z[:, j] = res[:, j]
        assert only.act(env, obs, rng, residual=res) == ra().ResidualM2Ablation().act(env, obs, rng, residual=z), name


# ------------------------------------------------------------------------------- zero residual = M2 for every variant
@pytest.mark.parametrize("name", ["m3", "unbounded", "no_shield", "unbounded_no_shield", "fix_m", "fix_k",
                                  "fix_b", "only_m", "only_k", "only_b"])
def test_zero_residual_equals_m2_for_every_variant(name):
    o = ra().variant_options(name)
    pol = ra().ResidualM2Ablation(bounded=o["bounded"], shield=o["shield"], active=o["active"])
    base, env = P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0), env33()
    for seed in SEEDS[:5]:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            want = base.act(env, obs, rng)
            z = np.zeros((len(obs), 3))
            assert pol.act(env, obs, rng, residual=z) == want and pol.act(env, obs, rng) == want
            return want

        rollout(env, seed, fn)


def test_variant_table_matches_the_definitions():
    v = ra().variant_options
    assert v("unbounded") == {"bounded": False, "shield": True, "active": [True] * 3}
    assert v("no_shield") == {"bounded": True, "shield": False, "active": [True] * 3}
    assert v("unbounded_no_shield") == {"bounded": False, "shield": False, "active": [True] * 3}
    assert v("fix_m")["active"] == [False, True, True] and v("only_b")["active"] == [False, False, True]
    assert v("m3") == {"bounded": True, "shield": True, "active": [True] * 3}
    with pytest.raises(ValueError):
        v("nope")
    with pytest.raises(ValueError):
        ra().ResidualM2Ablation(active=(True, True))


# ---------------------------------------------------------------------------------------------- unbounded: finite
@pytest.mark.parametrize("val", [1e3, -1e3, 1e9, -1e9, 1e300, -1e300, np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("shield", [True, False])
def test_unbounded_extreme_residual_gives_finite_legal_actions(val, shield):
    pol, env = ra().ResidualM2Ablation(bounded=False, shield=shield), env33()
    cfg = env.cfg
    for seed in SEEDS[:3]:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            n = len(obs)
            for res in (np.full((n, 3), val), np.tile([val, -val if np.isfinite(val) else 0.0, val], (n, 1)),
                        np.column_stack([np.full(n, 0.0), np.full(n, val), np.full(n, 0.0)])):
                for a in pol.act(env, obs, rng, residual=res, directive=DIRECTIVE):
                    assert 0 <= a.target <= cfg.n_uavs and 0 <= a.subcarrier < cfg.n_subcarriers
                    assert np.isfinite(a.power_frac) and 0.0 <= a.power_frac <= 1.0
                    assert np.isfinite(a.bw_frac) and 0.0 <= a.bw_frac <= 1.0
            return pol.act(env, obs, rng, residual=np.full((n, 3), val))

        rollout(env, seed, fn)


def test_unbounded_exponent_guard_no_overflow_and_saturates():
    """G3: the pacing exponent is clipped, so exp() never overflows and a huge k-residual equals the clip value."""
    pol, env = ra().ResidualM2Ablation(bounded=False), env33()
    obs, _ = env.reset(seed=1002)
    n = len(obs)
    huge, edge = np.tile([0.0, 1.0e6, 0.0], (n, 1)), np.tile([0.0, ra().EXP_MAX / r.DELTA_K, 0.0], (n, 1))
    with np.errstate(all="raise"):
        a = pol.act(env, obs, np.random.default_rng(0), residual=huge)
    assert a == pol.act(env, obs, np.random.default_rng(0), residual=edge)


def test_unbounded_with_shield_still_respects_the_cap():
    pol, env = ra().ResidualM2Ablation(bounded=False), env33()
    sh = r.hard_shield(env.cfg)
    for seed in SEEDS[:3]:
        rng = np.random.default_rng(seed)

        def fn(env, obs, t, rng=rng):
            acts = pol.act(env, obs, rng, residual=rng.uniform(-30, 30, (len(obs), 3)))
            for i, a in enumerate(acts):
                assert sh.estimate(env, i, a) <= r.shield_cap(env, i) + 1e-12
            return acts

        rollout(env, seed, fn)


# --------------------------------------------------------------------------------------- no_shield lets one through
def test_no_shield_lets_an_action_above_the_cap_through():
    """Unbounded k-residual widens the allowance far above the shield cap min(E, alpha_S E / R); with the battery nearly
    empty and a late slot the cap is tiny. Default shield projects; no_shield returns the unprojected action."""
    env = env33()
    sh = r.hard_shield(env.cfg)
    on, off = ra().ResidualM2Ablation(bounded=False), ra().ResidualM2Ablation(bounded=False, shield=False)
    found = 0
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        env.t = 2
        env.battery = np.asarray(env.battery, float).copy()
        base = env.battery.copy()
        for frac in (0.9, 0.5, 0.2, 0.1):
            env.battery[:] = base * frac
            res = np.tile([0.0, 20.0, 0.0], (len(obs), 1))  # exp(log1.5 * 20) ~ 3300x the allowance
            a_on = on.act(env, obs, np.random.default_rng(0), residual=res)
            a_off = off.act(env, obs, np.random.default_rng(0), residual=res)
            for i, (x, y) in enumerate(zip(a_on, a_off, strict=True)):
                if sh.estimate(env, i, y) > r.shield_cap(env, i) + 1e-12:
                    found += 1
                    assert sh.estimate(env, i, x) <= r.shield_cap(env, i) + 1e-12
                    assert x != y
    assert found > 0, "constructed case never produced an action above the cap"


# ---------------------------------------------------------------------------------------------------- learner (M3')
def episode(env, lr, seed, explore):
    obs, info = env.reset(seed=seed)
    state, acts_all, extras = info["state"], [], []
    while True:
        acts = lr.act(obs, state, explore)
        acts_all.append(acts)
        extras.append((lr.last_residual.copy(), lr._pending["u"].copy(), lr._pending["logp"].copy()))
        nobs, rew, term, trunc, info = env.step(acts)
        if explore:
            lr.observe(obs, state, rew, nobs, info["state"], bool(term or trunc))
            lr.update()
        obs, state = nobs, info["state"]
        if term or trunc:
            return acts_all, extras


@pytest.mark.parametrize("explore", [False, True])
def test_default_learner_is_bit_identical_to_pdresmappo_acting_and_training(explore):
    e1, e2 = env33(), env33()
    a = build(PDResMAPPO, e1, rollout_episodes=2)
    b = build(ra().PDResAblation, e2, rollout_episodes=2)
    randomise_heads(a)
    b.load_state_dict(a.state_dict())
    for s in SEEDS[:5]:
        (x, ex), (y, ey) = episode(e1, a, s, explore), episode(e2, b, s, explore)
        assert x == y
        for p, q in zip(ex, ey, strict=True):
            assert all(np.array_equal(u, v) for u, v in zip(p, q, strict=True))
    if explore:
        assert a.n_updates >= 1 and a.n_updates == b.n_updates
        assert all(torch.equal(p, q) for p, q in zip(a.actors.parameters(), b.actors.parameters(), strict=True))


def test_fresh_default_learner_has_m3_initial_weights():
    e = env33()
    a, b = build(PDResMAPPO, e, seed=3), build(ra().PDResAblation, e, seed=3)
    assert all(torch.equal(p, q) for p, q in zip(a.actors.parameters(), b.actors.parameters(), strict=True))


@pytest.mark.parametrize("name", ["unbounded", "no_shield", "unbounded_no_shield", "fix_m", "fix_k", "fix_b", "only_m", "only_k",
                                  "only_b"])
def test_fresh_variant_learner_equals_m2_at_step_zero(name):
    e1, e2 = env33(), env33()
    lr = build(ra().PDResAblation, e1, **ra().variant_options(name))
    base, rng = P.DecOpportunisticPacedPrio(2.0, 3.0, 2.0), np.random.default_rng(0)
    obs, _ = e2.reset(seed=1004)
    got, _ = episode(e1, lr, 1004, False)
    for acts in got:
        want = base.act(e2, obs, rng)
        assert acts == want
        obs, *_ = e2.step(want)


def test_unbounded_learner_passes_u_itself_and_masked_logp_ignores_masked_components():
    e = env33()
    lr = build(ra().PDResAblation, e, bounded=False, active=[False, True, True])
    randomise_heads(lr)
    _, ex = episode(e, lr, 1000, True)
    res, u, _logp = ex[0]
    assert np.array_equal(res[:, 1:], u.astype(np.float64)[:, 1:]) and np.all(res[:, 0] == 0.0)  # a = u, no tanh
    actor = lr.actors[0]
    mu = torch.zeros(3)
    u1, u2 = torch.tensor([0.3, 0.1, -0.2]), torch.tensor([-5.0, 0.1, -0.2])
    assert torch.equal(actor._logp(mu, u1)[0], actor._logp(mu, u2)[0])  # masked component 0 not in the density
    full = ra().ResAblationActor(23, 128, 0.1)
    assert not torch.equal(full._logp(mu, u1)[0], full._logp(mu, u2)[0])
    assert torch.allclose(actor._logp(mu, u1)[1], full._logp(mu, u1)[1] - (full.log_std[0] + 1.4189385))


def test_masked_head_rows_get_zero_gradient_and_stay_at_zero_in_training():
    e = env33()
    lr = build(ra().PDResAblation, e, rollout_episodes=2, active=[True, False, True])
    for s in SEEDS[:4]:
        episode(e, lr, s, True)
    assert lr.n_updates >= 1
    for a in lr.actors:
        assert torch.count_nonzero(a.head.weight[1]) == 0 and a.head.bias[1] == 0  # masked row untouched
        assert torch.count_nonzero(a.head.weight[0]) > 0 or torch.count_nonzero(a.head.weight[2]) > 0
        assert a.log_std[1].item() == pytest.approx(np.log(0.1), abs=1e-6)  # masked std unchanged


def test_masked_component_has_no_influence_on_learner_actions():
    e1, e2 = env33(), env33()
    a = build(ra().PDResAblation, e1, active=[False, True, True])
    b = build(ra().PDResAblation, e2, active=[False, True, True])
    randomise_heads(a)
    b.load_state_dict(a.state_dict())
    for x in b.actors:  # rewrite the masked head row and its std
        x.head.weight.data[0] = 100.0
        x.head.bias.data[0] = -50.0
        x.log_std.data[0] = 2.0
    for s in SEEDS[:3]:
        assert episode(e1, a, s, False)[0] == episode(e2, b, s, False)[0]


def test_set_active_masks_a_trained_m3_learner_like_a_masked_one():
    e1, e2 = env33(), env33()
    m3 = build(PDResMAPPO, e1)
    randomise_heads(m3)
    masked = build(ra().PDResAblation, e2, active=[True, False, True])
    masked.load_state_dict(m3.state_dict())  # an M3' checkpoint (no `ablation` key) loads
    e3 = env33()
    ev = build(ra().PDResAblation, e3)
    ev.load_state_dict(m3.state_dict())
    ev.set_active([True, False, True])
    for s in SEEDS[:3]:
        assert episode(e2, masked, s, False)[0] == episode(e3, ev, s, False)[0]
    with pytest.raises(ValueError):
        build(ra().PDResAblation, env33(), active=[False, False, False])


def test_save_load_roundtrip_and_option_checks():
    e = env33()
    a = build(ra().PDResAblation, e, seed=0, bounded=False, active=[True, True, False])
    randomise_heads(a)
    b = build(ra().PDResAblation, e, seed=1, bounded=False, active=[True, True, False])
    d = a.state_dict()
    assert d["arch"] == "res_gru" and d["ablation"] == a.options
    b.load_state_dict(d)
    assert all(torch.equal(p, q) for p, q in zip(a.actors.parameters(), b.actors.parameters(), strict=True))
    with pytest.raises(ValueError):
        build(ra().PDResAblation, e).load_state_dict(d)  # trained unbounded, learner bounded
    with pytest.raises(ValueError):
        build(ra().PDResAblation, e, bounded=False).load_state_dict(build(PDResMAPPO, e).state_dict())  # M3' ckpt
    with pytest.raises(ValueError):
        b.load_state_dict({**d, "arch": "gru"})
    c = build(ra().PDResAblation, e, bounded=False, active=[True, False, False])  # active may differ
    c.load_state_dict(d)
    assert c.options["active"] == [True, False, False]


# ------------------------------------------------------------------------------ configs, factory, train.py (spec 20.10)
import json
import subprocess
import sys

from uavmec.agents.factory import ALGOS, config_section, make_learner

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "scripts" / "train.py")
ABL = {"unbounded": {"bounded": False, "shield": True}, "unbounded_no_shield": {"bounded": False, "shield": False}}
TINY = ["--env-config", "configs/lin2025_v3_3.yaml", "--n-sensors", "8", "--set", "eval_every=1000",
        "--set", "ckpt_every=2", "--set", "rollout_episodes=1", "--set", "minibatch=20", "--set", "epochs=1"]


def run_train(*args):
    return subprocess.run([sys.executable, TRAIN, *args], check=False, capture_output=True, text=True, cwd=ROOT)


def test_factory_knows_res_abl():
    assert "res_abl" in ALGOS and config_section("res_abl") == "res_abl" and "mappo_gru" in ALGOS
    c = {"res_abl": tcfg(bounded=False)}
    lr = make_learner("res_abl", env33(), c, False, 0)
    assert isinstance(lr, ra().PDResAblation) and lr.options["bounded"] is False


@pytest.mark.parametrize("name", list(ABL))
def test_config_shares_every_key_with_train_residual(name):
    base = yaml.safe_load(Path("configs/train_residual.yaml").read_text())
    cfg = yaml.safe_load(Path(f"configs/train_res_abl_{name}.yaml").read_text())
    assert {k: v for k, v in base.items() if k != "res_gru"} == {k: v for k, v in cfg.items() if k != "res_abl"}
    extra = {k: v for k, v in cfg["res_abl"].items() if k not in base["res_gru"]}
    assert extra == {**ABL[name], "active": [True, True, True]}
    assert {k: v for k, v in cfg["res_abl"].items() if k in base["res_gru"]} == base["res_gru"]


@pytest.mark.parametrize("name", list(ABL))
def test_train_script_runs_resumes_equal_and_records_options(name, tmp_path):
    import torch

    args = ["--algo", "res_abl", "--train-config", f"configs/train_res_abl_{name}.yaml", *TINY]
    a, b = tmp_path / "a", tmp_path / "b"
    r = run_train(*args, "--episodes", "4", "--out", str(a))
    assert r.returncode == 0, r.stderr
    assert run_train(*args, "--episodes", "2", "--out", str(b)).returncode == 0
    r = run_train(*args, "--episodes", "4", "--out", str(b), "--resume")
    assert r.returncode == 0, r.stderr
    assert (a / "train_log.csv").read_text() == (b / "train_log.csv").read_text()
    ca, cb = (torch.load(p / "final.pt", weights_only=False)["learner"] for p in (a, b))
    assert ca["ablation"] == cb["ablation"] == {**ABL[name], "active": [True, True, True]}
    assert ca["arch"] == "res_gru"
    man = json.loads((a / "manifest.json").read_text())
    sec = man["train_config"]["res_abl"]
    assert man["cli_args"]["algo"] == "res_abl" and all(sec[k] == v for k, v in ABL[name].items())
    assert sec["active"] == [True, True, True]


def test_m3_checkpoint_loads_through_res_abl_with_a_mask(tmp_path):
    import torch

    args = ["--algo", "res_gru", "--train-config", "configs/train_residual.yaml", *TINY]
    assert run_train(*args, "--episodes", "2", "--out", str(tmp_path)).returncode == 0
    ck = torch.load(tmp_path / "final.pt", weights_only=False)["learner"]
    assert "ablation" not in ck
    e = env33()
    lr = make_learner("res_abl", e, {"res_abl": tcfg(active=[True, False, True])}, False, 0)
    lr.load_state_dict(ck)
    acts, _ = episode(e, lr, 1000, False)
    assert len(acts) == 10 and np.all(lr.last_residual[:, 1] == 0.0)


# --------------------------------------------------------------------------------------------------------- counters
def test_counters_do_not_change_actions_and_count_correctly():
    pol = ra().ResidualM2Ablation()
    assert all(a == b for a, b in compare(r.ResidualM2(2.0, 3.0, 2.0), pol))  # counting changes no action
    assert pol.n_actions == 10 * len(SEEDS) * 8 and pol.n_shield_changed == 0  # bounded, no directive: inert
    env = env33()
    env.reset(seed=1000)
    env.t = 2
    env.battery = np.asarray(env.battery, float) * 0.1
    res = np.tile([0.0, 20.0, 0.0], (env.n_agents, 1))
    on, off = ra().ResidualM2Ablation(bounded=False), ra().ResidualM2Ablation(bounded=False, shield=False)
    obs = [None] * env.n_agents
    on.act(env, obs, np.random.default_rng(0), residual=res)
    off.act(env, obs, np.random.default_rng(0), residual=res)
    assert on.n_actions == off.n_actions == env.n_agents
    assert on.n_shield_changed == off.n_above_cap > 0  # what the shield changes = what is above the cap without it
    assert off.n_shield_changed == 0 and on.n_above_cap == 0
