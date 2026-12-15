"""One place that builds a learner from its algorithm name (train.py, evaluate_learned.py, c2_eval_drl.py).

maddpg / mappo: the reproduction learners (spec Section 10). es_fixed / es_adaptive / pd_es: PD-ES-MAPPO ablation
variants 2-4 (spec 17.3, 17.5), configured by the training-config section `pdes`. fast_loop: the env-v3.3 fast loop
(variant 2 of spec 18.3, 18.8), section `fast`. res_gru: M3' PD-Res-MAPPO (spec 20), section `res_gru`.
mappo_gru: MAPPO with the GRU networks and sequence PPO of M3' but no shield and no dual (spec 20 baseline), section `mappo_gru`.
res_abl: ablation of M3' (unbounded residual, no hard shield, masked component; spec 20.10), section `res_abl`.
"""

from __future__ import annotations

ALGOS = ("maddpg", "mappo", "es_fixed", "es_adaptive", "pd_es", "fast_loop", "fast_loop_gru", "res_gru", "mappo_gru", "res_abl")


def config_section(algo: str) -> str:
    """Training-config section of an algorithm."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {ALGOS}")
    if algo == "fast_loop":
        return "fast"
    if algo == "fast_loop_gru":
        return "fast_gru"
    if algo == "mappo_gru":
        return "mappo_gru"  # recurrent MAPPO baseline: configs/train_mappo_gru.yaml
    if algo == "res_abl":
        return "res_abl"  # M3' ablation (spec 20.10): configs/train_res_abl_*.yaml
    if algo == "res_gru":
        return "res_gru"  # M3' (spec 20): configs/train_residual.yaml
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
    if algo == "mappo_gru":
        from uavmec.agents.mappo_gru import MAPPOGRU

        learner = MAPPOGRU(*args)
        learner.bind_env(env)
        return learner
    if algo == "res_abl":
        from uavmec.agents.res_ablation import PDResAblation

        learner = PDResAblation(*args)
        learner.bind_env(env)
        return learner
    if algo == "fast_loop":
        from uavmec.agents.fast_loop import FastLoopMAPPO

        learner = FastLoopMAPPO(*args)
        learner.bind_env(env)
        return learner
    if algo == "fast_loop_gru":
        from uavmec.agents.recurrent import FastLoopGRU

        learner = FastLoopGRU(*args)
        learner.bind_env(env)
        return learner
    if algo == "res_gru":
        from uavmec.agents.pd_res import PDResMAPPO

        learner = PDResMAPPO(*args)
        learner.bind_env(env)
        return learner
    from uavmec.agents.pd_es import PDESMAPPO

    learner = PDESMAPPO(*args, variant=algo)
    learner.bind_env(env)
    return learner
