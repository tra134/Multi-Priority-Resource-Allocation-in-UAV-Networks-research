"""One place that builds a learner from its algorithm name (train.py, evaluate_learned.py, c2_eval_drl.py).

maddpg / mappo: the reproduction learners (spec Section 10). es_fixed / es_adaptive / pd_es: PD-ES-MAPPO ablation
variants 2-4 (spec 17.3, 17.5), configured by the training-config section `pdes`.
"""

from __future__ import annotations

ALGOS = ("maddpg", "mappo", "es_fixed", "es_adaptive", "pd_es")


def config_section(algo: str) -> str:
    """Training-config section of an algorithm."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {ALGOS}")
    return "pdes" if algo in ("es_fixed", "es_adaptive", "pd_es") else algo


def make_learner(algo: str, env, train_cfg: dict, fos: bool, seed: int):
    """Build the learner for `env` (and bind it to the env when it needs one)."""
    sec = train_cfg[config_section(algo)]
    cfg = env.cfg
    args = (env.n_agents, env.obs_dim, env.state_dim, cfg.n_uavs, cfg.n_subcarriers, sec, fos, seed)
    if algo == "maddpg":
        from uavmec.agents.maddpg import MADDPG

        return MADDPG(*args)
    if algo == "mappo":
        from uavmec.agents.mappo import MAPPO

        return MAPPO(*args)
    from uavmec.agents.pd_es import PDESMAPPO

    learner = PDESMAPPO(*args, variant=algo)
    learner.bind_env(env)
    return learner
