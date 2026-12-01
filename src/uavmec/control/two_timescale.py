"""Two-timescale evaluation loop for env-v3.3 (design 14.4, 14.5; spec 18.8).

Fast loop: the learner acts greedily every slot under the active directive. Slow loop (`SlowLoop.kind`):
  none        - variant 1/2 (default directive throughout);
  pd          - variant 3: PDArbiter directive at every cycle start (ttl = H), lambda_E updated at the cycle end
                from the cycle's Emergency miss rate and carried over the episodes in the given order;
  rule        - variant 5: RuleArbiter when the trigger fires (latency 0);
  llm         - variant 6: LLM arbiter when the trigger fires (latency, validation, TTL, rule fallback);
  llm_periodic- variant 4: LLM arbiter at every cycle start;
  llm_forced  - smoke test: one LLM call every slot, up to max_calls in total.
Trigger inputs: u_t = learner.uncertainty(state) (nan if the learner has none), m_t = Emergency miss fraction of the
previous slot (0 at slot 0 or without Emergency tasks). A pending decision (issued, not yet effective) counts as
active (no second trigger while waiting). G-E4 is checked every slot: executed estimated energy <=
e_cap(E, R, min(alpha, a_c)) for shielded learners, and no non-Emergency offload on a reserved subcarrier.
No scenario label is read (the loop runs the same way on any config).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uavmec.agents.pd_es import energy_cap, remaining_slots
from uavmec.control.arbiter import (
    DEFAULT_DIRECTIVE,
    ArbiterRuntime,
    Directive,
    PrioShield,
    arbiter_summary,
)
from uavmec.eval.metrics import summarize_prio

KINDS = ("none", "pd", "rule", "llm", "llm_periodic", "llm_forced")


@dataclass
class SlowLoop:
    kind: str = "none"
    arbiter: object = None
    trigger: object = None
    fallback: object = None  # RuleArbiter used by the runtime on any LLM failure
    max_calls: int | None = None
    n_calls_total: int = 0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown slow-loop kind {self.kind!r}")


def _miss_frac(outs) -> float:
    e = [o for o in outs if o.task_class == 0]
    return sum(not o.success for o in e) / len(e) if e else 0.0


def run_episodes(env, learner, seeds, loop: SlowLoop):
    """Run the episodes in the given order. Returns (rows per episode, slot records)."""
    from uavmec.control.arbiter import RuleArbiter

    cfg = env.cfg
    shield = PrioShield(cfg)
    fallback = loop.fallback or RuleArbiter(2.5, 2.5, 0, class_first=False)
    rows, slot_recs = [], []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        state, hist, win = info["state"], [], info.get("ood")
        rt = ArbiterRuntime(fallback_rule=fallback, force_edf=True)
        lam_start = getattr(loop.arbiter, "lam", np.nan) if loop.kind == "pd" else np.nan
        n_trig = n_calls = viol = n_dir = 0
        m_t = 0.0
        for t in range(cfg.n_slots):
            u_t = float(learner.uncertainty(state)) if hasattr(learner, "uncertainty") else float("nan")
            summary = arbiter_summary(env, hist, 0.0 if np.isnan(u_t) else u_t)
            active = rt.directive_for_slot(t) is not DEFAULT_DIRECTIVE or any(s > t for s, _ in rt.entries)
            fired = False
            if loop.kind == "pd" and t == 0:
                rt.submit(loop.arbiter.decide(summary), t, 0.0, summary)
            elif loop.kind == "rule" and loop.trigger.fires(u_t, m_t, active):
                fired = True
                rt.submit(loop.arbiter.decide(summary), t, 0.0, summary)
            elif loop.kind in ("llm", "llm_periodic", "llm_forced"):
                if loop.kind == "llm":
                    fired = loop.trigger.fires(u_t, m_t, active)
                elif loop.kind == "llm_periodic":
                    fired = t == 0
                else:
                    fired = loop.max_calls is None or loop.n_calls_total < loop.max_calls
                if fired:
                    raw, lat = loop.arbiter.decide(summary)
                    n_calls += 1
                    loop.n_calls_total += 1
                    rt.submit(raw, t, lat, summary)
            n_trig += int(fired and loop.kind in ("rule", "llm"))
            d: Directive = rt.directive_for_slot(t)
            n_dir += int(d is not DEFAULT_DIRECTIVE)
            env.set_directive(d)
            if hasattr(learner, "directive"):
                learner.directive = d
            E, R = env.battery.copy(), remaining_slots(env)
            acts = learner.act(obs, state, explore=False)
            if hasattr(learner, "last_alphas"):
                for i, a in enumerate(acts):
                    c = int(env.task_classes[i])
                    viol += int(shield.estimate(env, i, a) > energy_cap(E[i], R, min(learner.last_alphas[i],
                                                                                    d.alpha_cap[c])) + 1e-6)
            obs, _r, _te, _tr, info = env.step(acts)
            state = info["state"]
            viol += int(info.get("reserved_violations", 0))
            hist.append(info["outcomes"])
            slot_recs.append({"seed": seed, "t": t, "u": u_t, "m": m_t, "fired": fired, "source": d.source,
                              "class_first": d.class_first})
            m_t = _miss_frac(info["outcomes"])
        s = summarize_prio(hist, cfg.class_weights)
        we = [] if win is None else [o for t in range(win["start"], win["start"] + win["length"])
                                     for o in hist[t] if o.task_class == 0]
        if loop.kind == "pd":
            e_tasks = [o for slot in hist for o in slot if o.task_class == 0]
            if e_tasks:
                loop.arbiter.end_cycle(sum(not o.success for o in e_tasks) / len(e_tasks))
        rows.append({"seed": seed, "ws": s["weighted_success"], "success_E": s["success_E"],
                     "success_I": s["success_I"], "success_N": s["success_N"], "miss_E": s["miss_E"],
                     "n_E": s["n_E"], "violations": viol, "n_directive_slots": n_dir, "n_triggers": n_trig,
                     "n_calls": n_calls, "n_fallbacks": rt.n_fallbacks, "lam_start": lam_start,
                     "window_success_E": sum(o.success for o in we) / len(we) if we else float("nan"),
                     "window_n_E": len(we),
                     "lam_end": getattr(loop.arbiter, "lam", np.nan) if loop.kind == "pd" else np.nan})
    return rows, slot_recs
