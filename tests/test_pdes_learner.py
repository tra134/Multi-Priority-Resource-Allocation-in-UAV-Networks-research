"""PD-ES-MAPPO learner, the three ablation variants and their integration (spec 17.3, 17.5; design 13)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from uavmec.agents import pd_es
from uavmec.agents.factory import ALGOS, make_learner
from uavmec.agents.mappo import MAPPO
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "lin2025_v3_2e_eta005_rho16.yaml"
TCFG = yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text())


def env():
    return LinMECEnv(load_config(CFG), sic=True, mode="POS")


def run_episode(e, learner, seed, explore=True, learn=True):
    obs, info = e.reset(seed=seed)
    state = info["state"]
    rewards = []
    while True:
        acts = learner.act(obs, state, explore=explore)
        nobs, rew, _t, trunc, info = e.step(acts)
        if learn:
            learner.observe(obs, state, rew, nobs, info["state"], bool(trunc))
        rewards.append(float(np.mean(rew)))
        obs, state = nobs, info["state"]
        if trunc:
            return rewards


def test_algos_and_config_section():
    assert ALGOS[:5] == ("maddpg", "mappo", "es_fixed", "es_adaptive", "pd_es")  # fast_loop appended (spec 18.8)
    sec = TCFG["pdes"]
    for k in ("alpha_max", "eta_lambda", "delta", "beta_deplete", "lambda0"):
        assert k in sec
    assert sec["alpha_max"] == 2.5 and sec["eta_lambda"] == 0.01 and sec["delta"] == 0.1
    assert sec["beta_deplete"] == 0.5 and sec["lambda0"] == 0.0
    for k, v in TCFG["mappo"].items():  # same PPO settings as the F-21 baseline
        assert sec[k] == v


@pytest.mark.parametrize("algo,adaptive,dual", [("es_fixed", False, False), ("es_adaptive", True, False),
                                                ("pd_es", True, True)])
def test_variant_flags(algo, adaptive, dual):
    e = env()
    lrn = make_learner(algo, e, TCFG, fos=False, seed=0)
    assert lrn.adaptive is adaptive and lrn.dual is dual
    assert all(a.n_cont == (3 if adaptive else 2) for a in lrn.actors)
    assert pd_es.actor_input_dim(e) == e.obs_dim  # observation parity


def test_mappo_unchanged_by_factory():
    lrn = make_learner("mappo", env(), TCFG, fos=False, seed=0)
    assert type(lrn) is MAPPO


@pytest.mark.parametrize("algo", ["es_fixed", "es_adaptive", "pd_es"])
def test_executed_actions_are_shielded(algo):
    e = env()
    lrn = make_learner(algo, e, TCFG, fos=False, seed=1)
    shield = pd_es.EnergyShield(e.cfg)
    obs, info = e.reset(seed=1000)
    state = info["state"]
    while True:
        E = e.battery.copy()
        R = pd_es.remaining_slots(e)
        acts = lrn.act(obs, state, explore=True)
        alphas = lrn.last_alphas
        for i, a in enumerate(acts):
            assert shield.estimate(e, i, a) <= pd_es.energy_cap(E[i], R, alphas[i]) + 1e-6
        if algo == "es_fixed":
            assert np.all(alphas == 1.0)
        nobs, rew, _t, trunc, info = e.step(acts)
        lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
        obs, state = nobs, info["state"]
        if trunc:
            break


def test_es_adaptive_stores_env_reward_and_pd_es_shapes_it():
    e = env()
    plain = make_learner("es_adaptive", e, TCFG, fos=False, seed=2)
    r = run_episode(e, plain, 1000)
    assert [s["reward"] for s in plain.rollout] == pytest.approx(r)
    pd = make_learner("pd_es", e, TCFG, fos=False, seed=2)
    pd.lam = 3.0
    r2 = run_episode(e, pd, 1000)
    assert all(s["reward"] <= rr + 1e-12 for s, rr in zip(pd.rollout, r2, strict=True))


def test_dual_update_once_per_cycle_and_nonnegative():
    e = env()
    pd = make_learner("pd_es", e, TCFG, fos=False, seed=3)
    assert pd.lam == 0.0
    run_episode(e, pd, 1000)
    assert pd.lam >= 0.0 and pd.n_dual_updates == 1
    g = pd.last_g_bar
    assert pd.lam == pytest.approx(max(0.0, 0.0 + TCFG["pdes"]["eta_lambda"] * (g - TCFG["pdes"]["delta"])))
    run_episode(e, pd, 1001)
    assert pd.n_dual_updates == 2 and pd.lam >= 0.0


def test_greedy_evaluation_does_not_update_lambda():
    e = env()
    pd = make_learner("pd_es", e, TCFG, fos=False, seed=4)
    pd.lam = 0.7
    run_episode(e, pd, 2000, explore=False, learn=False)
    assert pd.lam == 0.7 and pd.n_dual_updates == 0


def test_checkpoint_roundtrip_keeps_lambda_and_variant():
    e = env()
    pd = make_learner("pd_es", e, TCFG, fos=False, seed=5)
    run_episode(e, pd, 1000)
    sd = pd.state_dict()
    other = make_learner("pd_es", e, TCFG, fos=False, seed=99)
    other.load_state_dict(sd)
    assert other.lam == pd.lam and other.n_dual_updates == pd.n_dual_updates
    o, info = e.reset(seed=2000)
    a1 = pd.act(o, info["state"], explore=False)
    o, info = e.reset(seed=2000)
    a2 = other.act(o, info["state"], explore=False)
    assert a1 == a2


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("algo", ["es_fixed", "es_adaptive", "pd_es"])
def test_train_and_c2_eval_smoke(tmp_path, algo):
    train = _load("train_t", "train.py")
    out = tmp_path / algo
    assert train.main(["--algo", algo, "--mode", "POS", "--seed", "0", "--episodes", "2", "--set", "eval_episodes=1",
                       "--env-config", str(CFG), "--out", str(out)]) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["cli_args"]["algo"] == algo and "pdes" in man["train_config"]
    c2 = _load("c2_t", "c2_eval_drl.py")
    ev = tmp_path / f"ev_{algo}"
    assert c2.main(["--runs", str(out), "--out", str(ev), "--seeds-start", "2000", "--n-episodes", "1",
                    "--workers", "1"]) == 0
    s = (ev / "summary.csv").read_text()
    assert {"es_fixed": "POS_ES_FIXED_NOMA", "es_adaptive": "POS_ES_ADAPTIVE_NOMA", "pd_es": "POS_PD_ES_NOMA"}[algo] in s
