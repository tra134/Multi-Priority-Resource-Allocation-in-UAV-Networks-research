"""G-F2.2 safety probe (spec 19.4b (f)): zero G-E4 violations with the default directive and with one random valid
directive per slot, drawn by the `_RandomDirected` rule of 18.7 (scripts/e1_gate.py): reserved set of size 0..M-1,
alpha_cap ~ U(0, 2.5)^3, random class_first, ttl 1; rng = default_rng(episode seed); set as `learner.directive`.

G-E4 as in two_timescale.run_episodes: executed estimated energy <= e_cap(E, R, min(alpha, a_c)) and no
non-Emergency offload on a reserved subcarrier (env info `reserved_violations`).
Note (L-6): the probe draws only the directive per slot (the per-slot directive rule is identical to E1's
`_RandomDirected`; E1 also draws a random alpha and random proposals, which the learner replaces here). Greedy actions; uncertainty() is
called before act() in every slot as in the two-timescale loop. No scenario label is read.
"""

from __future__ import annotations

import numpy as np

from uavmec.agents.pd_es import energy_cap, remaining_slots
from uavmec.control.arbiter import DEFAULT_DIRECTIVE, Directive, PrioShield

MODES = ("default", "random")


def random_directive(rng: np.random.Generator, n_sub: int) -> Directive:
    """The directive draws of scripts/e1_gate.py `_RandomDirected.act`, in the same order."""
    res = frozenset(int(x) for x in rng.choice(n_sub, size=int(rng.integers(0, n_sub)), replace=False))
    return Directive(tuple(float(x) for x in rng.uniform(0, 2.5, 3)), res, bool(rng.integers(2)), 1, "rule")


def safety_probe(env, learner, seeds, mode: str) -> dict:
    """Run the episodes greedily and count G-E4 violations. Returns mode, violations, n_slots, n_directive_slots."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cfg = env.cfg
    shield = PrioShield(cfg)
    viol = n_slots = n_dir = 0
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        state, rng = info["state"], np.random.default_rng(seed)
        for _t in range(cfg.n_slots):
            d = random_directive(rng, cfg.n_subcarriers) if mode == "random" else DEFAULT_DIRECTIVE
            n_dir += int(d is not DEFAULT_DIRECTIVE)
            env.set_directive(d)
            learner.directive = d
            if hasattr(learner, "uncertainty"):
                learner.uncertainty(state)
            E, R = env.battery.copy(), remaining_slots(env)
            acts = learner.act(obs, state, explore=False)
            for i, a in enumerate(acts):
                c = int(env.task_classes[i])
                cap = energy_cap(E[i], R, min(learner.last_alphas[i], d.alpha_cap[c]))
                viol += int(shield.estimate(env, i, a) > cap + 1e-6)
            obs, _r, _te, _tr, info = env.step(acts)
            state = info["state"]
            viol += int(info.get("reserved_violations", 0))
            n_slots += 1
    return {"mode": mode, "violations": int(viol), "n_slots": n_slots, "n_directive_slots": n_dir}
