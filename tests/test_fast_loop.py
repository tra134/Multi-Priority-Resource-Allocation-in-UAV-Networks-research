"""Fast loop (variant 2) of spec 18.8: PD-ES-MAPPO on env-v3.3 with ensemble value heads and directive enforcement."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from uavmec.agents import pd_es
from uavmec.agents.factory import ALGOS, config_section, make_learner
from uavmec.config import load_config
from uavmec.env.lin_env import LinMECEnv

ROOT = Path(__file__).resolve().parents[1]
CFG33 = ROOT / "configs" / "lin2025_v3_3.yaml"
TCFG = yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text())


def env33():
    return LinMECEnv(load_config(CFG33), sic=True, mode="POS")


def run_episode(e, lrn, seed, learn=True, explore=True):
    obs, info = e.reset(seed=seed)
    state = info["state"]
    while True:
        acts = lrn.act(obs, state, explore=explore)
        nobs, rew, _t, trunc, info = e.step(acts)
        if learn:
            lrn.observe(obs, state, rew, nobs, info["state"], bool(trunc))
            lrn.update()
        obs, state = nobs, info["state"]
        if trunc:
            return


def test_algo_and_config_section():
    assert "fast_loop" in ALGOS and config_section("fast_loop") == "fast"
    sec = TCFG["fast"]
    assert sec["eta_lambda"] == 0.003 and sec["beta_deplete"] == 0 and sec["delta"] == 0.1  # D2-frozen
    assert sec["alpha_max"] == 2.5 and sec["lambda0"] == 0.0
    assert sec["n_ensemble"] == 5 and sec["ensemble_mask_p"] == 0.5
    for k, v in TCFG["mappo"].items():
        assert sec[k] == v


def test_ensemble_does_not_change_the_pd_es_learning():
    """Same seed: actors and critic after one PPO update equal those of PDESMAPPO(pd_es) with the same constants."""
    e = env33()
    tc = {**TCFG, "pdes": {**TCFG["pdes"], "eta_lambda": 0.003, "beta_deplete": 0}}
    tc["pdes"]["rollout_episodes"] = 1
    tc["fast"] = {**TCFG["fast"], "rollout_episodes": 1}
    a = make_learner("fast_loop", e, tc, fos=False, seed=3)
    b = make_learner("pd_es", e, tc, fos=False, seed=3)
    for lrn in (a, b):
        run_episode(e, lrn, 1000)
    assert a.n_updates == b.n_updates == 1
    for pa, pb in zip(list(a.actors.parameters()) + list(a.critic.parameters()),
                      list(b.actors.parameters()) + list(b.critic.parameters()), strict=True):
        assert torch.equal(pa, pb)
    assert a.lam == b.lam


def test_ensemble_heads_train_and_give_uncertainty():
    e = env33()
    tc = {**TCFG, "fast": {**TCFG["fast"], "rollout_episodes": 1}}
    lrn = make_learner("fast_loop", e, tc, fos=False, seed=1)
    assert len(lrn.ensemble) == 5
    before = [p.detach().clone() for p in lrn.ensemble.parameters()]
    _o, info = e.reset(seed=1001)
    u0 = lrn.uncertainty(info["state"])
    assert isinstance(u0, float) and u0 >= 0.0
    run_episode(e, lrn, 1001)
    assert any(not torch.equal(x, y) for x, y in zip(before, lrn.ensemble.parameters(), strict=True))
    sd = lrn.state_dict()
    other = make_learner("fast_loop", e, tc, fos=False, seed=9)
    other.load_state_dict(sd)
    assert other.uncertainty(info["state"]) == lrn.uncertainty(info["state"])


def test_directive_enforced_at_execution():
    from uavmec.control.arbiter import Directive, PrioShield

    e = env33()
    lrn = make_learner("fast_loop", e, TCFG, fos=False, seed=2)
    shield = PrioShield(e.cfg)
    rng = np.random.default_rng(0)
    for seed in (1000, 1001):
        obs, info = e.reset(seed=seed)
        while True:
            d = Directive(tuple(float(x) for x in rng.uniform(0, 2.5, 3)), frozenset({1, 2, 3}), False, 1, "rule")
            lrn.directive = d
            e.set_directive(d)
            E, R = e.battery.copy(), pd_es.remaining_slots(e)
            acts = lrn.act(obs, info["state"], explore=bool(rng.integers(2)))
            for i, x in enumerate(acts):
                c = int(e.task_classes[i])
                assert shield.estimate(e, i, x) <= pd_es.energy_cap(E[i], R, min(lrn.last_alphas[i], d.alpha_cap[c])) \
                    + 1e-6
                if c != 0:
                    assert int(lrn._pending["sub"][i]) == 0  # reserved logits masked for non-Emergency proposals
                    if x.target > 0:
                        assert x.subcarrier == 0
            obs, _r, _t, trunc, info = e.step(acts)
            if trunc:
                break


def test_default_directive_equals_pd_es_actions():
    """With no directive, the fast loop acts exactly as PDESMAPPO(pd_es) built with the same seed."""
    e = env33()
    a = make_learner("fast_loop", e, TCFG, fos=False, seed=4)
    b = make_learner("pd_es", e, {**TCFG, "pdes": {**TCFG["pdes"], "eta_lambda": 0.003, "beta_deplete": 0}},
                     fos=False, seed=4)
    obs, info = e.reset(seed=1002)
    assert a.act(obs, info["state"], explore=False) == b.act(obs, info["state"], explore=False)


def test_train_smoke_fast_loop_and_mappo_on_v33(tmp_path):
    spec = importlib.util.spec_from_file_location("train_fl", ROOT / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    for algo in ("fast_loop", "mappo"):
        out = tmp_path / algo
        assert train.main(["--algo", algo, "--seed", "0", "--episodes", "2", "--set", "eval_episodes=1",
                           "--env-config", str(CFG33), "--out", str(out)]) == 0
        man = json.loads((out / "manifest.json").read_text())
        assert man["env_config"]["priority_classes"] is True and (out / "final.pt").exists()
