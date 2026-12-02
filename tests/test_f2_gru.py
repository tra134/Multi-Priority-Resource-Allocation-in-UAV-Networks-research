"""F2 (spec 19.4b): the recurrent fast loop FastLoopGRU, written before the code (test-first).

Spec items: (a) architecture, per-slot hidden stores HA/HV, checkpoints; (b) PPO on whole-episode sequences, A-23
values unchanged, no gradient clipping, bootstrap from the critic hidden after s_9; (c) 5 recurrent heads, mask
Bernoulli(0.5) per (head, slot); (e) factory branch fast_loop_gru, configs/train_f2.yaml; (h) test list.
"""

import copy
import importlib.util
import inspect
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
CFG33 = ROOT / "configs" / "lin2025_v3_3.yaml"
F2_YAML = ROOT / "configs" / "train_f2.yaml"
A23 = {"actor_lr": 3.0e-4, "critic_lr": 5.0e-5, "gamma": 0.9, "gae_lambda": 0.95, "clip": 0.2, "epochs": 10,
       "minibatch": 320, "rollout_episodes": 32, "ent_coef": 0.01, "n_ensemble": 5, "ensemble_mask_p": 0.5}


def env33():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


@lru_cache(maxsize=1)
def _tcfg_text():
    return F2_YAML.read_text()


def tcfg(**fast_gru):
    t = yaml.safe_load(_tcfg_text())
    t["fast_gru"] = {**t["fast_gru"], **fast_gru}
    return t


def make_gru(env, seed=0, **over):
    from uavmec.agents.factory import make_learner

    return make_learner("fast_loop_gru", env, tcfg(**over), False, seed)


def run_episode(e, lrn, seed, learn=True, explore=True, with_u=False):
    obs, info = e.reset(seed=seed)
    state, us, acts_log = info["state"], [], []
    while True:
        if with_u:
            us.append(lrn.uncertainty(state))
        acts = lrn.act(obs, state, explore=explore)
        acts_log.append([(a.target, a.subcarrier, a.power_frac, a.bw_frac) for a in acts])
        nobs, rew, _t, trunc, info = e.step(acts)
        if learn:
            lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            lrn.update()
        obs, state = nobs, info["state"]
        if trunc:
            return us, acts_log


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- configuration and factory
def test_train_f2_yaml_loads_and_matches_registration():
    t = yaml.safe_load(_tcfg_text())
    lin = yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text())
    assert t["episodes"] == 50000 and t["training_seeds"] == [0, 1, 2]
    assert t["eval_every"] == 500 and t["eval_episodes"] == 20 and t["ckpt_every"] == 500
    assert t["fast"] == lin["fast"]  # the MLP-50k control: identical in content
    g = t["fast_gru"]
    for k, v in A23.items():
        assert g[k] == v, k  # A-57: every A-23 value unchanged
    assert g["actor_hidden"] == 128 and g["critic_hidden"] == [64, 32]
    for k in ("alpha_max", "eta_lambda", "delta", "beta_deplete", "lambda0"):
        assert g[k] == lin["fast"][k], k
    assert set(g) == set(lin["fast"])


def test_factory_branch_and_mlp_branch_unchanged():
    from uavmec.agents.factory import ALGOS, config_section, make_learner
    from uavmec.agents.fast_loop import FastLoopMAPPO

    assert "fast_loop_gru" in ALGOS and config_section("fast_loop_gru") == "fast_gru"
    assert config_section("fast_loop") == "fast"
    e = env33()
    from uavmec.agents.recurrent import FastLoopGRU

    g = make_learner("fast_loop_gru", e, tcfg(), False, 0)
    assert type(g) is FastLoopGRU and g.env is e
    m = make_learner("fast_loop", e, yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text()), False, 0)
    assert type(m) is FastLoopMAPPO


# ----------------------------------------------------------------------------- architecture (A-56)
def test_architecture_shapes_and_parameter_counts(capsys):
    from uavmec.agents.factory import make_learner

    e = env33()
    g = make_gru(e)
    a, c, h = g.actors[0], g.critic, g.ensemble[0]
    assert e.obs_dim == 23 and e.state_dim == 86 and len(g.actors) == e.n_agents == 8
    assert (a.trunk[0].in_features, a.trunk[0].out_features) == (23, 128) and isinstance(a.trunk[1], torch.nn.ReLU6)
    assert (a.gru.input_size, a.gru.hidden_size, a.gru.num_layers) == (128, 128, 1)
    assert (a.head.in_features, a.head.out_features) == (128, 10)
    assert (c.trunk[0].in_features, c.trunk[0].out_features) == (86, 64) and isinstance(c.trunk[1], torch.nn.ReLU6)
    assert (c.gru.input_size, c.gru.hidden_size, c.gru.num_layers) == (64, 32, 1)
    assert (c.head.in_features, c.head.out_features) == (32, 1)
    assert len(g.ensemble) == 5 and all(nparams(x) == nparams(c) for x in g.ensemble)
    assert all(h.gru.hidden_size == 32 and h.trunk[0].in_features == 86 for h in g.ensemble)
    assert not torch.equal(g.ensemble[0].head.weight, g.ensemble[1].head.weight)  # own initialisation
    mlp = make_learner("fast_loop", e, yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text()), False, 0)
    counts = {"gru_actor": nparams(a), "gru_critic": nparams(c), "one_head": nparams(h),
              "mlp_actor": nparams(mlp.actors[0]), "mlp_critic": nparams(mlp.critic)}
    with capsys.disabled():
        print("\nF2 PARAMETER COUNTS (one actor includes its 3 log_std):", counts)
    assert counts == {"gru_actor": 103437, "gru_critic": 15009, "one_head": 15009, "mlp_actor": 4365,
                      "mlp_critic": 7681}


def test_observation_parity_actor_input_is_obs_i_unchanged():
    e = env33()
    g = make_gru(e)
    obs, info = e.reset(seed=2000)
    g.act(obs, info["state"], explore=False)
    assert g.actors[0].trunk[0].in_features == e.obs_dim == len(obs[0])
    assert np.allclose(g._pending["obs"], np.stack(obs), atol=0)  # the stored actor input is obs, nothing appended


# ----------------------------------------------------------------------------- hidden-state stores (A-56)
def test_t0_starts_from_zeros_and_clears_old_stores():
    e = env33()
    g, fresh = make_gru(e, seed=1), make_gru(e, seed=1)
    run_episode(e, g, 2000, learn=False, explore=False, with_u=True)
    assert set(g.HA) == set(range(10)) and set(g.HV) == set(range(10))
    obs, info = e.reset(seed=2001)
    st = info["state"]
    assert g.uncertainty(st) == fresh.uncertainty(st)
    assert g.act(obs, st, explore=False) == fresh.act(obs, st, explore=False)
    assert set(g.HA) == {0} and set(g.HV) == {0}  # nothing leaked from the previous episode
    o = torch.as_tensor(np.stack(obs), dtype=torch.float32)
    _, h = g.actors[0].step(o[0][None], None)  # h0 = zeros
    assert torch.equal(h, g.HA[0][0])


def test_repeated_act_and_uncertainty_at_same_t_are_idempotent():
    e = env33()
    g = make_gru(e, seed=2)
    obs, info = e.reset(seed=2000)
    state = info["state"]
    for _ in range(3):
        g.uncertainty(state)
        a = g.act(obs, state, explore=False)
        obs, _r, _te, _tr, info = e.step(a)
        state = info["state"]
    assert e.t == 3
    u1, a1 = g.uncertainty(state), g.act(obs, state, explore=False)
    ha = [x.clone() for x in g.HA[3]]
    assert set(g.HV[3]) == {"heads"}  # L-2: the critic hidden state is not needed for u_t, so it is not stored
    hv = [x.clone() for x in g.HV[3]["heads"]]
    u2, a2 = g.uncertainty(state), g.act(obs, state, explore=False)
    assert u1 == u2 and a1 == a2
    assert all(torch.equal(x, y) for x, y in zip(ha, g.HA[3], strict=True))
    assert all(torch.equal(x, y) for x, y in zip(hv, g.HV[3]["heads"], strict=True))


def test_missing_previous_hidden_raises():
    e = env33()
    other, g = make_gru(e, seed=3), make_gru(e, seed=3)
    obs, info = e.reset(seed=2000)
    a = other.act(obs, info["state"], explore=False)
    obs, _r, _te, _tr, info = e.step(a)  # now t = 1, but g never saw t = 0
    with pytest.raises(RuntimeError, match="H\\[t-1\\]|hidden"):
        g.act(obs, info["state"], explore=False)
    with pytest.raises(RuntimeError, match="H\\[t-1\\]|hidden"):
        g.uncertainty(info["state"])


def test_env_identity_is_asserted():
    e, e2 = env33(), env33()
    g = make_gru(e)
    obs, info = e.reset(seed=2000)
    a = g.act(obs, info["state"], explore=False)
    g.uncertainty(info["state"])
    e.step(a)
    obs2, info2 = e2.reset(seed=2000)
    e2.step(a)
    g.env = e2  # rebinding without bind_env: the stores belong to another env
    with pytest.raises(AssertionError):
        g.act(obs2, info2["state"], explore=False)
    with pytest.raises(AssertionError):
        g.uncertainty(info2["state"])
    g.env = None
    with pytest.raises(RuntimeError):
        g.act(obs, info["state"], explore=False)


def test_env_identity_is_asserted_at_t0_too():
    e, e2 = env33(), env33()
    g = make_gru(e)
    obs, info = e2.reset(seed=2000)  # t == 0 of a different env object than the bound one
    g.env = e2  # attribute swapped without bind_env
    with pytest.raises(AssertionError):
        g.act(obs, info["state"], explore=False)
    with pytest.raises(AssertionError):
        g.uncertainty(info["state"])
    g.bind_env(e2)  # explicit rebinding is allowed
    g.act(obs, info["state"], explore=False)


def test_a_b_a_determinism_on_one_learner_and_env():
    e = env33()
    g = make_gru(e, seed=4)
    ua, aa = run_episode(e, g, 2000, learn=False, explore=False, with_u=True)
    ub, ab = run_episode(e, g, 2050, learn=False, explore=False, with_u=True)
    ua2, aa2 = run_episode(e, g, 2000, learn=False, explore=False, with_u=True)
    assert ua == ua2 and aa == aa2
    assert ua != ub and aa != ab


# ----------------------------------------------------------------------------- ensemble heads (A-58)
def test_uncertainty_is_std_over_five_recurrent_heads():
    e = env33()
    g = make_gru(e, seed=5)
    obs, info = e.reset(seed=2000)
    states, us = [], []
    for _ in range(10):
        states.append(np.asarray(info["state"], np.float32))
        us.append(g.uncertainty(info["state"]))
        obs, _r, _te, _tr, info = e.step(g.act(obs, info["state"], explore=False))
    seq = torch.as_tensor(np.stack(states))[None]
    with torch.no_grad():
        v = torch.stack([h.forward_seq(seq, None)[0][0] for h in g.ensemble])  # (5, 10)
    ref = v.std(0, unbiased=False).numpy()
    assert np.allclose(us, ref, atol=1e-6) and v.shape == (5, 10) and (ref > 0).all()


def test_bootstrap_mask_is_bernoulli_per_head_and_slot():
    from uavmec.agents.recurrent import bootstrap_mask

    gen = torch.Generator().manual_seed(0)
    m = bootstrap_mask(5, 2000, 10, 0.5, gen)
    assert m.shape == (5, 2000, 10) and set(m.unique().tolist()) == {0.0, 1.0}
    assert abs(float(m.mean()) - 0.5) < 0.01
    assert all(abs(float(m[k].mean()) - 0.5) < 0.02 for k in range(5))
    assert not torch.equal(m[0], m[1])


def test_mask_slots_of_one_episode_are_independent():
    from uavmec.agents.recurrent import bootstrap_mask

    m = bootstrap_mask(5, 4000, 10, 0.5, torch.Generator().manual_seed(1))
    for a, b in ((0, 1), (3, 4), (0, 9)):
        x, y = m[:, :, a].flatten(), m[:, :, b].flatten()
        assert not torch.equal(x, y)
        assert abs(float(torch.corrcoef(torch.stack([x, y]))[0, 1])) < 0.05


def test_ensemble_heads_do_not_change_actor_or_critic_learning():
    over = {"rollout_episodes": 2, "epochs": 2}
    e = env33()
    a, b = make_gru(e, seed=6, **over), make_gru(e, seed=6, **over)
    b.ens_opt.step = lambda *args, **kw: None  # heads frozen at init in b
    before = [p.detach().clone() for p in a.ensemble.parameters()]
    for lrn in (a, b):
        for s in (1000, 1001):
            run_episode(e, lrn, s)
    assert a.n_updates == b.n_updates == 1
    for pa, pb in zip(list(a.actors.parameters()) + list(a.critic.parameters()),
                      list(b.actors.parameters()) + list(b.critic.parameters()), strict=True):
        assert torch.equal(pa, pb)
    assert any(not torch.equal(x, y) for x, y in zip(before, a.ensemble.parameters(), strict=True))


# ----------------------------------------------------------------------------- PPO with sequences (A-57)
@pytest.fixture(scope="module")
def full_update():
    import uavmec.agents.recurrent as rec

    e = env33()
    g = make_gru(e, seed=7)
    stats, calls, orig = {}, [], rec.bootstrap_mask

    def spy(*a):
        calls.append(a)
        return orig(*a)

    rec.bootstrap_mask = spy
    for ep in range(32):
        obs, info = e.reset(seed=1000 + ep)
        state = info["state"]
        while True:
            a = g.act(obs, state, explore=True)
            nobs, rew, _t, trunc, info = e.step(a)
            g.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            s = g.update()
            stats = s or stats
            obs, state = nobs, info["state"]
            if trunc:
                break
    rec.bootstrap_mask = orig
    return g, stats, calls


def test_ensemble_mask_is_drawn_per_head_and_slot_with_the_ens_generator(full_update):
    g, _stats, calls = full_update
    assert len(calls) == 10  # 10 epochs x 1 minibatch
    for a in calls:
        assert a[:4] == (5, 32, 10, 0.5) and a[4] is g.ens_gen


def test_one_ppo_update_whole_episode_minibatch_320_ten_steps(full_update):
    g, stats, _calls = full_update
    assert g.n_updates == 1 and g.rollout == [] and g.episodes_in_rollout == 0
    for k in ("actor_loss", "critic_loss", "entropy", "ensemble_loss"):
        assert np.isfinite(stats[k]), k
    for opt in (g.actor_opt, g.critic_opt, g.ens_opt):  # 32 episodes x 10 slots = 1 minibatch x 10 epochs
        assert all(int(s["step"]) == 10 for s in opt.state_dict()["state"].values())
    for k, v in A23.items():
        assert g.cfg[k] == v, k
    assert g.cfg["alpha_max"] == 2.5 and g.cfg["eta_lambda"] == 0.003 and g.cfg["beta_deplete"] == 0


def test_no_gradient_clipping(monkeypatch):
    import uavmec.agents.recurrent as rec

    src = inspect.getsource(rec)
    assert "clip_grad" not in src

    def boom(*a, **k):
        raise AssertionError("gradient clipping used")

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", boom)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_value_", boom)
    e = env33()
    g = make_gru(e, seed=8, rollout_episodes=2, epochs=1)
    for s in (1000, 1001):
        run_episode(e, g, s)
    assert g.n_updates == 1


def _two_episode_rollout(seed=9):
    e = env33()
    g = make_gru(e, seed=seed, rollout_episodes=3)
    for s in (1000, 1001):
        run_episode(e, g, s)
    assert g.n_updates == 0 and len(g.rollout) == 20
    return g


def test_step_logprob_equals_sequence_logprob():
    g = _two_episode_rollout()
    q = g._sequences()
    assert q["obs"].shape == (2, 10, 8, 23) and q["state"].shape == (2, 10, 86)
    for i, actor in enumerate(g.actors):
        with torch.no_grad():
            lp, _ent = actor.evaluate_seq(q["obs"][:, :, i], q["tgt"][:, :, i], q["sub"][:, :, i], q["u"][:, :, i])
        assert float((lp - q["logp"][:, :, i]).abs().max()) < 1e-5


def test_rollout_logprob_uses_unmasked_logits_under_a_directive():
    """L-1: sampling uses the directive-masked subcarrier logits, the stored log-prob is the unmasked one (as the
    MLP path, pd_es.py): it must equal what the update recomputes with evaluate_seq."""
    from uavmec.control.arbiter import Directive

    e = env33()
    g = make_gru(e, seed=12, rollout_episodes=3)
    for s in (1000, 1001):
        obs, info = e.reset(seed=s)
        state = info["state"]
        while True:
            d = Directive((2.5, 2.5, 2.5), frozenset({0, 1, 2}), False, 1, "rule")
            g.directive = d
            e.set_directive(d)
            a = g.act(obs, state, explore=True)
            nobs, rew, _t, trunc, info = e.step(a)
            g.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            obs, state = nobs, info["state"]
            if trunc:
                break
    q = g._sequences()
    for i, actor in enumerate(g.actors):
        with torch.no_grad():
            lp, _ = actor.evaluate_seq(q["obs"][:, :, i], q["tgt"][:, :, i], q["sub"][:, :, i], q["u"][:, :, i])
        assert float((lp - q["logp"][:, :, i]).abs().max()) < 1e-5


def test_gae_bootstraps_with_critic_hidden_after_s9():
    g = _two_episode_rollout(seed=10)
    q = g._sequences()
    with torch.no_grad():
        full = torch.cat([q["state"], q["next_state_last"][:, None]], dim=1)  # s_0 .. s_10
        v_all, _ = g.critic.forward_seq(full, None)
        adv, ret, v = g._gae(q)
        assert torch.allclose(v, v_all[:, :10]) and v_all.shape == (2, 11)
        nv_last = v_all[:, 10]
        nv_zero_hidden, _ = g.critic.step(q["next_state_last"], None)  # what a hidden reset would give
        assert not torch.allclose(nv_last, nv_zero_hidden[:, 0] if nv_zero_hidden.dim() > 1 else nv_zero_hidden)
        delta9 = q["reward"][:, 9] + 0.9 * nv_last - v_all[:, 9]  # t = 9: done, trace cut, bootstrap kept
        assert torch.allclose(adv[:, 9], delta9, atol=1e-6)
        assert torch.allclose(ret, adv + v_all[:, :10])


# ----------------------------------------------------------------------------- checkpoints (A-56, A-59)
def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}/{k}"))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(_flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def test_state_dict_round_trip_bit_exact_without_hidden_states():
    g = _two_episode_rollout(seed=11)
    sd = g.state_dict()
    assert not any(k in sd for k in ("HA", "HV", "hidden")) and "arch" in sd
    from uavmec.agents.factory import make_learner

    e = g.env
    h = make_learner("fast_loop_gru", e, tcfg(rollout_episodes=3), False, 99)
    h.load_state_dict(copy.deepcopy(sd))
    assert not h.HA and not h.HV
    fa, fb = _flat(sd), _flat(h.state_dict())
    assert fa.keys() == fb.keys()
    for k in fa:
        x, y = fa[k], fb[k]
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y), k
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y), k
        else:
            assert x == y or (np.isnan(x) and np.isnan(y)), k
    obs, info = e.reset(seed=2000)
    assert g.act(obs, info["state"], explore=False) == h.act(obs, info["state"], explore=False)
    assert g.uncertainty(info["state"]) == h.uncertainty(info["state"])


def test_mlp_checkpoint_does_not_load_into_gru():
    from uavmec.agents.factory import make_learner

    e = env33()
    m = make_learner("fast_loop", e, yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text()), False, 0)
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        make_gru(e).load_state_dict(m.state_dict())


# ----------------------------------------------------------------------------- directive / shield with the GRU
def test_directive_enforced_at_execution_with_gru():
    from uavmec.agents import pd_es
    from uavmec.control.arbiter import Directive, PrioShield

    e = env33()
    lrn = make_gru(e, seed=2)
    shield = PrioShield(e.cfg)
    rng = np.random.default_rng(0)
    for seed in (1000, 1001):
        obs, info = e.reset(seed=seed)
        while True:
            d = Directive(tuple(float(x) for x in rng.uniform(0, 2.5, 3)), frozenset({1, 2, 3}), False, 1, "rule")
            lrn.directive = d
            e.set_directive(d)
            E, R = e.battery.copy(), pd_es.remaining_slots(e)
            lrn.uncertainty(info["state"])
            acts = lrn.act(obs, info["state"], explore=bool(rng.integers(2)))
            for i, x in enumerate(acts):
                c = int(e.task_classes[i])
                assert shield.estimate(e, i, x) <= pd_es.energy_cap(E[i], R, min(lrn.last_alphas[i], d.alpha_cap[c])) \
                    + 1e-6
                if c != 0:
                    assert int(lrn._pending["sub"][i]) == 0
                    if x.target > 0:
                        assert x.subcarrier == 0
            obs, _r, _t, trunc, info = e.step(acts)
            if trunc:
                break


# ----------------------------------------------------------------------------- train.py
def _train(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), *args], check=False,
                          capture_output=True, text=True, cwd=ROOT)


def test_train_py_resume_reproduces_uninterrupted_run(tmp_path):
    common = ["--algo", "fast_loop_gru", "--train-config", str(F2_YAML), "--env-config", str(CFG33),
              "--seed", "1", "--set", "rollout_episodes=3", "--set", "epochs=2", "--set", "eval_every=2",
              "--set", "ckpt_every=2", "--set", "eval_episodes=1"]  # L-4: 2 of 3 rollout episodes at the checkpoint
    a, b = tmp_path / "a", tmp_path / "b"
    r = _train(*common, "--episodes", "4", "--out", str(a))
    assert r.returncode == 0, r.stderr
    assert _train(*common, "--episodes", "2", "--out", str(b)).returncode == 0
    r = _train(*common, "--episodes", "4", "--out", str(b), "--resume")
    assert r.returncode == 0, r.stderr
    assert (a / "train_log.csv").read_text() == (b / "train_log.csv").read_text()
    assert (a / "eval_log.csv").read_text() == (b / "eval_log.csv").read_text()
    sa = _flat(torch.load(a / "final.pt", weights_only=False)["learner"])
    sb = _flat(torch.load(b / "final.pt", weights_only=False)["learner"])
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa if isinstance(sa[k], torch.Tensor))


def test_e2_learner_loader_builds_gru_from_a_run_folder(tmp_path):
    out = tmp_path / "run"
    r = _train("--algo", "fast_loop_gru", "--train-config", str(F2_YAML), "--env-config", str(CFG33), "--episodes", "2",
               "--set", "rollout_episodes=2", "--set", "epochs=1", "--set", "eval_every=1000",
               "--set", "eval_episodes=1", "--out", str(out))
    assert r.returncode == 0, r.stderr
    spec = importlib.util.spec_from_file_location("e2t_f2", ROOT / "scripts" / "e2_tune.py")
    e2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2)
    from uavmec.agents.recurrent import FastLoopGRU

    lrn, algo = e2._learner(str(out), e2._env())
    assert algo == "fast_loop_gru" and isinstance(lrn, FastLoopGRU)


# ----------------------------------------------------------------------------- numeric reference of one update
def test_optimizers_and_generators_follow_a23_and_fast_loop():
    g = make_gru(env33(), seed=5)
    assert type(g.actor_opt) is torch.optim.Adam and g.actor_opt.param_groups[0]["lr"] == 3.0e-4
    assert type(g.critic_opt) is torch.optim.Adam and g.critic_opt.param_groups[0]["lr"] == 5.0e-5
    assert type(g.ens_opt) is torch.optim.Adam and g.ens_opt.param_groups[0]["lr"] == 5.0e-5  # = critic lr
    assert torch.equal(g.ens_gen.get_state(), torch.Generator().manual_seed(5 * 7919 + 18).get_state())
    assert torch.equal(g.gen.get_state(), torch.Generator().manual_seed(5).get_state())
    from uavmec.agents.recurrent import _RecurrentValue

    with torch.random.fork_rng():  # heads: seed*7919+17, built in order after nothing else
        torch.manual_seed(5 * 7919 + 17)
        ref = [_RecurrentValue(86, 64, 32) for _ in range(5)]
    for h, r in zip(g.ensemble, ref, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(h.parameters(), r.parameters(), strict=True))


def test_one_update_matches_an_independent_reference_with_a23_literals():
    """One minibatch step with plain SGD (lr 1) so the parameters expose the gradient: clip 0.2, ent 0.01,
    advantage normalisation, the critic MSE and the masked head regression, all from A-23 literals."""
    import copy

    import uavmec.agents.recurrent as rec

    e = env33()
    g = make_gru(e, seed=5, rollout_episodes=2, epochs=1)
    for s in (1000, 1001):  # act and observe only; no update yet
        obs, info = e.reset(seed=s)
        state = info["state"]
        while True:
            a = g.act(obs, state, explore=True)
            nobs, rew, _t, trunc, info = e.step(a)
            g.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            obs, state = nobs, info["state"]
            if trunc:
                break
    rng = np.random.default_rng(0)
    for r in g.rollout:  # move the old log-probs so that ratios leave [0.8, 1.2] and the clip is active
        r["logp"] = r["logp"] + rng.normal(0, 0.5, r["logp"].shape).astype(np.float32)
    g.actor_opt = torch.optim.SGD(g.actors.parameters(), lr=1.0)
    g.critic_opt = torch.optim.SGD(g.critic.parameters(), lr=1.0)
    g.ens_opt = torch.optim.SGD(g.ensemble.parameters(), lr=1.0)
    q = g._sequences()
    actors, critic, heads = copy.deepcopy(g.actors), copy.deepcopy(g.critic), copy.deepcopy(g.ensemble)
    gen, egen = torch.Generator(), torch.Generator()
    gen.set_state(g.gen.get_state())
    egen.set_state(g.ens_gen.get_state())

    # ---- reference (A-23 literals, independent of update())
    with torch.no_grad():
        full = torch.cat([q["state"], q["next_state_last"][:, None]], dim=1)
        v_all = critic.forward_seq(full, None)[0]
        v, nv = v_all[:, :-1], v_all[:, 1:]
        delta = q["reward"] + 0.9 * nv - v
        adv, last = torch.zeros_like(delta), torch.zeros(2)
        for t in reversed(range(10)):
            last = delta[:, t] + 0.9 * 0.95 * (1 - q["done"][:, t]) * last
            adv[:, t] = last
        ret = adv + v
        advn = (adv - adv.mean()) / (adv.std() + 1e-8)
    idx = torch.randperm(2, generator=gen)
    a_loss = 0.0
    for i, act in enumerate(actors):
        lp, ent = act.evaluate_seq(q["obs"][idx, :, i], q["tgt"][idx, :, i], q["sub"][idx, :, i], q["u"][idx, :, i])
        ratio = (lp - q["logp"][idx, :, i]).exp()
        assert float(ratio.max()) > 1.2 and float(ratio.min()) < 0.8  # the clip is exercised
        surr = torch.min(ratio * advn[idx], ratio.clamp(0.8, 1.2) * advn[idx])
        a_loss = a_loss - surr.mean() - 0.01 * ent.mean()
    (a_loss / 8).backward()
    cl = ((critic.forward_seq(q["state"][idx], None)[0] - ret[idx]) ** 2).mean()
    cl.backward()
    ref_actor = [p - p.grad for p in actors.parameters()]
    ref_critic = [p - p.grad for p in critic.parameters()]
    eidx = torch.randperm(2, generator=egen)
    mask = (torch.rand(5, 2, 10, generator=egen) < 0.5).float()
    loss = 0.0
    for m, h in enumerate(heads):
        err = (h.forward_seq(q["state"][eidx], None)[0] - ret[eidx]) ** 2
        loss = loss + (mask[m] * err).sum() / mask[m].sum().clamp(min=1.0)
    loss.backward()
    ref_heads = [p - p.grad for p in heads.parameters()]

    g.update()
    for got, ref in ((g.actors, ref_actor), (g.critic, ref_critic), (g.ensemble, ref_heads)):
        for p, r in zip(got.parameters(), ref, strict=True):
            assert torch.allclose(p, r, rtol=1e-4, atol=1e-6), float((p - r).abs().max())
    assert rec.bootstrap_mask is not None
