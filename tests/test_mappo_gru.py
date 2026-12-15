"""MAPPOGRU: the MAPPO baseline with the recurrent networks of M3' (test-first; see the module docstring)."""

import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
CFG33 = ROOT / "configs" / "lin2025_v3_3.yaml"
YAML = ROOT / "configs" / "train_mappo_gru.yaml"
SMALL = {"actor_hidden": 16, "critic_hidden": [16, 8], "epochs": 2, "minibatch": 20, "rollout_episodes": 2}


def env33():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


def tcfg(**over):
    t = yaml.safe_load(YAML.read_text())
    t["mappo_gru"] = {**t["mappo_gru"], **over}
    return t


def make(env=None, seed=0, fos=False, **over):
    from uavmec.agents.factory import make_learner

    env = env or env33()
    return env, make_learner("mappo_gru", env, tcfg(**over), fos, seed)


def run_episode(env, lrn, seed, explore=True, learn=True, max_slots=None):
    obs, info = env.reset(seed=seed)
    state, log, n = info["state"], [], 0
    while True:
        acts = lrn.act(obs, state, explore=explore)
        log.append([(a.target, a.subcarrier, a.power_frac, a.bw_frac) for a in acts])
        nobs, rew, _t, trunc, info = env.step(acts)
        n += 1
        if learn:
            lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            lrn.update()
        obs, state = nobs, info["state"]
        if trunc or (max_slots and n >= max_slots):
            return log


def params(lrn):
    return torch.cat([p.detach().flatten() for m in (lrn.actors, lrn.critic) for p in m.parameters()])


# ------------------------------------------------------------------------------------ config and factory
def test_yaml_and_factory():
    from uavmec.agents.factory import ALGOS, config_section
    from uavmec.agents.mappo_gru import MAPPOGRU

    t = yaml.safe_load(YAML.read_text())
    lin = yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text())
    assert t["episodes"] == 50000 and t["training_seeds"] == [0, 1, 2]
    assert (t["eval_every"], t["eval_episodes"], t["ckpt_every"]) == (500, 20, 500)
    assert t["mappo_gru"] == lin["mappo"]
    assert "mappo_gru" in ALGOS and config_section("mappo_gru") == "mappo_gru"
    env, lrn = make()
    assert type(lrn) is MAPPOGRU and lrn.env is env


# ----------------------------------------------------------------------------------------------- shapes
def test_shapes_and_observation():
    env, lrn = make()
    a, c = lrn.actors[0], lrn.critic
    assert len(lrn.actors) == env.n_agents == 8 and env.obs_dim == 23 and env.state_dim == 86
    assert (a.trunk[0].in_features, a.trunk[0].out_features) == (23, 128)
    assert (a.gru.input_size, a.gru.hidden_size) == (128, 128)
    assert a.head.out_features == env.cfg.n_uavs + 1 + env.cfg.n_subcarriers + 2  # no alpha head
    assert a.log_std.numel() == 2
    assert (c.trunk[0].in_features, c.trunk[0].out_features, c.gru.hidden_size, c.head.out_features) == (86, 64, 32, 1)
    assert not hasattr(lrn, "ensemble") and not hasattr(lrn, "shield")
    obs, info = env.reset(seed=2000)
    acts = lrn.act(obs, info["state"], explore=True)
    assert len(acts) == 8
    assert np.array_equal(lrn._pending["obs"], np.stack(obs))  # the actor input is the env observation unchanged
    assert lrn._pending["u"].shape == (8, 2) and lrn._pending["logp"].shape == (8,)


# ------------------------------------------------------------------------------------- hidden-state reset
def test_hidden_state_reset_between_episodes():
    env, lrn = make(**SMALL)
    first = run_episode(env, lrn, 5, explore=False, learn=False)
    run_episode(env, lrn, 6, explore=False, learn=False, max_slots=3)  # abandoned mid-episode (as an evaluation)
    again = run_episode(env, lrn, 5, explore=False, learn=False)
    assert first == again
    # the hidden state really is used: a different history gives a different later action
    obs, info = env.reset(seed=5)
    lrn.act(obs, info["state"], explore=False)
    assert lrn._h is not None and all(h.abs().sum() > 0 for h in lrn._h)


def test_needs_bound_env():
    from uavmec.agents.mappo_gru import MAPPOGRU

    e = env33()
    lrn = MAPPOGRU(e.n_agents, e.obs_dim, e.state_dim, e.cfg.n_uavs, e.cfg.n_subcarriers, tcfg()["mappo_gru"], False, 0)
    obs, info = e.reset(seed=1)
    with pytest.raises(RuntimeError):
        lrn.act(obs, info["state"], explore=False)


# ---------------------------------------------------------------------------- no shield, no reward shaping
def test_no_shield_overspending_action_passes_through_and_reward_unshaped():
    env, lrn = make(**SMALL)
    with torch.no_grad():
        for a in lrn.actors:
            a.head.bias[-2:] = 8.0  # power_frac, bw_frac -> sigmoid(8) ~ 1: the largest spend
    obs, info = env.reset(seed=3)
    acts = lrn.act(obs, info["state"], explore=False)
    u = lrn._pending["u"]
    for i, a in enumerate(acts):
        assert a.power_frac == pytest.approx(float(torch.sigmoid(torch.tensor(u[i, 0]))), abs=1e-6)
        assert a.power_frac > 0.99  # an unshielded actor keeps the full power (the E-11 shield would have lowered it)
    nobs, rew, _t, trunc, info2 = env.step(acts)
    lrn.observe(obs, info["state"], rew, nobs, info2["state"], bool(trunc))
    assert lrn.rollout[-1]["reward"] == float(np.mean(rew))  # no lambda * overspend, no deplete penalty
    assert not any(hasattr(lrn, n) for n in ("_dual", "shield", "alpha_max", "last_alphas"))


# ------------------------------------------------------------------------------------------ log-prob
def test_stored_logp_equals_recomputed_sequence_logp():
    env, lrn = make(**SMALL)
    run_episode(env, lrn, 11, explore=True, learn=False)
    obs, info = env.reset(seed=12)  # a second episode: records both
    state = info["state"]
    while True:
        acts = lrn.act(obs, state, explore=True)
        nobs, rew, _t, trunc, info = env.step(acts)
        lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
        obs, state = nobs, info["state"]
        if trunc:
            break
    # the first (unlearned) episode was never observed: rollout holds exactly one episode of 10 slots
    q = lrn._sequences()
    assert q["obs"].shape[:2] == (1, 10)
    with torch.no_grad():
        for i, actor in enumerate(lrn.actors):
            lp, _ = actor.evaluate_seq(q["obs"][:, :, i], q["tgt"][:, :, i], q["sub"][:, :, i], q["u"][:, :, i])
            assert torch.allclose(lp, q["logp"][:, :, i], atol=1e-4)


# --------------------------------------------------------------------------------------------- update
def test_update_changes_parameters_and_is_finite():
    env, lrn = make(**SMALL)
    p0 = params(lrn)
    run_episode(env, lrn, 1)
    assert lrn.n_updates == 0 and torch.equal(p0, params(lrn))
    obs, info = env.reset(seed=2)
    state, last = info["state"], {}
    while True:
        acts = lrn.act(obs, state, explore=True)
        nobs, rew, _t, trunc, info = env.step(acts)
        lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
        last = lrn.update() or last
        obs, state = nobs, info["state"]
        if trunc:
            break
    assert lrn.n_updates == 1 and lrn.rollout == [] and lrn.episodes_in_rollout == 0
    assert set(last) == {"actor_loss", "critic_loss", "entropy"}
    assert all(np.isfinite(v) for v in last.values())
    p1 = params(lrn)
    assert torch.isfinite(p1).all() and not torch.equal(p0, p1)


def test_save_load_identical_actions_and_next_update():
    env, lrn = make(seed=3, **SMALL)
    run_episode(env, lrn, 1)
    snap = copy.deepcopy(lrn.state_dict())
    env2, clone = make(seed=99, **SMALL)  # a learner acts in the env it is bound to
    clone.load_state_dict(snap)
    la = run_episode(env, lrn, 2)  # completes the rollout: an update runs
    lb = run_episode(env2, clone, 2)
    assert la == lb and lrn.n_updates == clone.n_updates == 1
    assert torch.equal(params(lrn), params(clone))
    assert run_episode(env, lrn, 3, explore=False, learn=False) == run_episode(env2, clone, 3, explore=False,
                                                                                 learn=False)


# -------------------------------------------------------------------------------------------- train.py
def _train(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), *args], check=False,
                          capture_output=True, text=True, cwd=ROOT)


def test_train_py_runs_and_resumes(tmp_path):
    common = ["--algo", "mappo_gru", "--train-config", str(YAML), "--env-config", str(CFG33), "--seed", "1",
              "--set", "rollout_episodes=3", "--set", "epochs=1", "--set", "eval_every=2", "--set", "ckpt_every=2",
              "--set", "eval_episodes=1", "--set", "actor_hidden=16", "--set", "critic_hidden=[16,8]"]
    a, b = tmp_path / "a", tmp_path / "b"
    r = _train(*common, "--episodes", "6", "--out", str(a))
    assert r.returncode == 0, r.stderr
    assert _train(*common, "--episodes", "2", "--out", str(b)).returncode == 0
    r = _train(*common, "--episodes", "6", "--out", str(b), "--resume")
    assert r.returncode == 0, r.stderr
    assert (a / "train_log.csv").read_text() == (b / "train_log.csv").read_text()
    assert (a / "eval_log.csv").read_text() == (b / "eval_log.csv").read_text()
    sa = torch.load(a / "final.pt", weights_only=False)["learner"]
    sb = torch.load(b / "final.pt", weights_only=False)["learner"]
    for k in ("actors", "critic"):
        assert all(torch.equal(sa[k][n], sb[k][n]) for n in sa[k])
