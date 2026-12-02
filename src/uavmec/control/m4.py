"""M4 slow-loop upgrade (spec 19.6b, direction (f)): hybrid trigger, 5-block compact prompt, thresholds, run loop.

New code only: the E3 trigger (`Trigger`), prompts (`build_prompt`), `arbiter_summary`, `run_episodes` and their outputs
are untouched. Everything here is computed from measured outcomes (c_s, b_s), the ensemble uncertainty u_t and the
arbiter summary; no scenario / OOD label, window flag or seed enters a decision or a prompt (Rule 4). The word
"window" below always means the sliding window of the last W played slots, never an OOD window.

Assumptions (docs/lin2025_spec.md Section 6): A-50 post-directive estimate = E-11 cap alone; A-51 c_s and population
variance v_t; A-52 latency bound 1000 ms (ceil rule, effective t + 1); A-53 b_s and k_t = count of Emergency-miss
slots; A-54 prompt gate 1800 characters; A-55 GRU critic keeps its 5 ensemble heads (u_t exists, else untested).
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from uavmec.agents.pd_es import energy_cap, remaining_slots
from uavmec.control.arbiter import (
    DEFAULT_DIRECTIVE,
    ArbiterRuntime,
    Directive,
    PrioShield,
    arbiter_summary,
)
from uavmec.control.llm_client import BudgetRefusal
from uavmec.eval.metrics import summarize_prio

W_DEFAULT = 10  # window length in slots (spec 19.6b (a))
QUANTILE = 0.95  # fixed, not tuned (19.6b (c))
TIMEOUT_SLOTS_M4 = 1  # A-52: ArbiterRuntime(timeout_slots = 1)
VAL_SEEDS = (2000, 2099)
PROMPT_MAX_CHARS = 1800  # A-54
COMPONENTS = ("u", "v", "k")
FORBIDDEN_RE = re.compile(r"\b(window|surge|drop|concentration|scenario|OOD|seed|fault|attack)\b", re.IGNORECASE)


# ------------------------------------------------------------------------------------------------ (a) statistics
def slot_stats(outcomes) -> tuple[float, int]:
    """(c_s, b_s) of one slot. c_s = successes / tasks over all classes, 1.0 if the slot has no task (A-51);
    b_s = 1 iff at least one Emergency task missed, 0 otherwise incl. a slot without Emergency task (A-53)."""
    outs = list(outcomes)
    c = sum(bool(o.success) for o in outs) / len(outs) if outs else 1.0  # A-51
    b = int(any(o.task_class == 0 and not o.success for o in outs))  # A-53
    return float(c), b


class SlotWindow:
    """The last W played slots of one continuous run. Never reset by an episode start (19.6b (a)); empty at run start.
    `full` is False until W slots are held: v and k cannot fire before that."""

    def __init__(self, W: int = W_DEFAULT):
        self.W = int(W)
        self._c: list[float] = []
        self._b: list[int] = []

    def push(self, outcomes) -> None:
        c, b = slot_stats(outcomes)
        self._c.append(c)
        self._b.append(b)
        del self._c[:-self.W], self._b[:-self.W]

    @property
    def full(self) -> bool:
        return len(self._c) >= self.W

    @property
    def v(self) -> float:
        """Population variance (divisor W, A-51) of c_s over the held slots (0.0 while empty)."""
        return float(np.var(self._c)) if self._c else 0.0

    @property
    def k(self) -> int:
        """Count of Emergency-miss slots in the window (A-53), an integer in {0..W}."""
        return int(sum(self._b))


def k_threshold_int(tau_k: float) -> int:
    """`k_t >= tau_k` is equivalent to `k_t >= ceil(tau_k)` because k_t is an integer (19.6b (c))."""
    return math.ceil(round(float(tau_k), 12))


# ------------------------------------------------------------------------------------------------ (b) trigger
class HybridTrigger:
    """Fire iff at least one non-inert component holds and no non-default directive is active or pending.
    (i) u_t > tau_u; (ii-a) v_t > tau_v; (ii-b) k_t >= tau_k (strict, strict, >=). v and k need a full window;
    u = nan (no ensemble heads, A-55) never fires. `inert`: component names ("u", "v", "k") that can never fire."""

    def __init__(self, tau_u: float, tau_v: float, tau_k: float, inert=()):
        self.tau_u, self.tau_v, self.tau_k = float(tau_u), float(tau_v), float(tau_k)
        self.tau_k_int = k_threshold_int(tau_k)
        self.inert = frozenset(inert)

    def components(self, u: float, v: float, k: int, full: bool) -> dict:
        u = float(u)
        # A-55: u = nan (no ensemble heads) never fires
        c = {"u": bool(not math.isnan(u) and u > self.tau_u), "v": bool(full and float(v) > self.tau_v),
             "k": bool(full and int(k) >= self.tau_k_int)}
        return {n: (c[n] and n not in self.inert) for n in COMPONENTS}

    def fires(self, u: float, v: float, k: int, full: bool, active: bool) -> bool:
        return (not active) and any(self.components(u, v, k, full).values())


def directive_active(rt: ArbiterRuntime, t: int) -> bool:
    """Active or pending (same test as two_timescale.run_episodes): the directive of slot t is not the default, or a
    submitted directive (incl. a fallback waiting for its effective slot) starts after t. Cool-down = TTL."""
    return rt.directive_for_slot(t) is not DEFAULT_DIRECTIVE or any(s > t for s, _ in rt.entries)


# ------------------------------------------------------------------------------------------------ (c), (d) thresholds
def check_run_seeds(seeds) -> None:
    """One continuous run in ascending seed order (19.6b (i)): the seed list is never split or reordered."""
    s = list(seeds)
    if not s or any(b <= a for a, b in itertools.pairwise(s)):
        raise ValueError("a run needs one non-empty, strictly ascending seed list (19.6b (i))")


def compute_thresholds(u, v, k, full, q: float = QUANTILE) -> dict:
    """0.95 quantile (numpy.quantile, linear interpolation) of u_t over all slots and of v_t, k_t over full-window
    slots only. tau_k_int is the integer equivalent of the `>=` comparison."""
    u, v, k, full = np.asarray(u, float), np.asarray(v, float), np.asarray(k, float), np.asarray(full, bool)
    if not full.any():
        raise ValueError("no full-window slot: the run is shorter than W slots, thresholds of v_t and k_t are undefined")
    uf = u[np.isfinite(u)]
    tau_k = float(np.quantile(k[full], q))
    return {"q": float(q), "tau_u": float(np.quantile(uf, q)) if len(uf) else float("nan"),
            "tau_v": float(np.quantile(v[full], q)), "tau_k": tau_k, "tau_k_int": k_threshold_int(tau_k)}


def fire_rates(u, v, k, full, tau: dict, inert=()) -> dict:
    """Validation fire rate of each component under its own condition (no cool-down): u over all slots, v and k over
    full-window slots; `union` = fraction of ALL slots (denominator) on which at least one NON-INERT component holds.
    `inert`: names of components ignored by the rule (19.6b (d)); the per-component rates are not affected. Report
    flow: fire_rates -> classify_components -> fire_rates(..., inert=those flagged) -> trigger_degenerate(union)."""
    u, v, k, full = np.asarray(u, float), np.asarray(v, float), np.asarray(k, float), np.asarray(full, bool)
    m = fire_masks(u, v, k, full, tau)  # single source of the component conditions
    cu, cv, ck = m["u"], m["v"], m["k"]
    nf = max(int(full.sum()), 1)
    off = set(inert)
    un = np.zeros(len(cu), bool)
    for name, c in (("u", cu), ("v", cv), ("k", ck)):
        if name not in off:
            un |= c
    return {"u": float(cu.mean()) if len(cu) else float("nan"), "v": float(cv.sum() / nf),
            "k": float(ck.sum() / nf), "union": float(un.mean()) if len(cu) else float("nan")}


def classify_components(rates: dict, has_u: bool = True) -> dict:
    """Degenerate = fire rate > 50% (strict) or never fires (rate 0); a degenerate component is inert for that
    checkpoint (19.6b (d)). `has_u` False: no ensemble heads, component (i) does not exist (A-55)."""
    out = {}
    for n in COMPONENTS:
        r = float(rates[n])
        if n == "u" and not has_u:
            inert, reason = True, "no_ensemble_heads"
        elif not r > 0.0:  # includes nan
            inert, reason = True, "never_fires"
        elif r > 0.5:
            inert, reason = True, "fire_rate_above_50pct"
        else:
            inert, reason = False, None
        out[n] = {"fire_rate": r, "inert": inert, "reason": reason}
    return out


def trigger_degenerate(union_rate: float) -> bool:
    """The whole trigger of a checkpoint is degenerate if the union rule fires on > 50% of validation slots or never."""
    r = float(union_rate)
    return (not r > 0.0) or r > 0.5


def collect_validation_series(env, learner, seeds, W: int = W_DEFAULT) -> dict:
    """Play `seeds` (validation 2000-2099 only) as one continuous run under the fast loop with the default
    directive and no slow loop; per slot record u_t, v_t, k_t (window of the previous W slots), the full flag and
    whether the slot has an Emergency task. Refuses a config with an OOD scenario, any step whose info carries an
    "ood" key, and seeds outside 2000-2099 (19.6b (c))."""
    seeds = list(seeds)
    check_run_seeds(seeds)
    if seeds[0] < VAL_SEEDS[0] or seeds[-1] > VAL_SEEDS[1]:
        raise ValueError(f"thresholds use nominal validation seeds {VAL_SEEDS[0]}-{VAL_SEEDS[1]} only, got {seeds}")
    if getattr(env.cfg, "ood_scenario", None) is not None:
        raise ValueError("refusing a config with an ood scenario switched on (thresholds are nominal only)")
    win = SlotWindow(W)
    rec = {"u": [], "v": [], "k": [], "full": [], "no_emergency": []}
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        if info.get("ood") is not None:
            raise ValueError("info['ood'] is set on reset: refusing (nominal validation only)")
        state = info["state"]
        for _t in range(env.cfg.n_slots):
            rec["u"].append(float(learner.uncertainty(state)) if hasattr(learner, "uncertainty") else float("nan"))
            rec["v"].append(win.v)
            rec["k"].append(win.k)
            rec["full"].append(win.full)
            env.set_directive(DEFAULT_DIRECTIVE)
            if hasattr(learner, "directive"):
                learner.directive = DEFAULT_DIRECTIVE
            obs, _r, _te, _tr, info = env.step(learner.act(obs, state, explore=False))
            if info.get("ood") is not None:
                raise ValueError("info['ood'] is set on a step: refusing (nominal validation only)")
            state = info["state"]
            win.push(info["outcomes"])
            rec["no_emergency"].append(not any(o.task_class == 0 for o in info["outcomes"]))
    return {n: np.asarray(x) for n, x in rec.items()}


# ------------------------------------------------------------------------------------------------ (j) report, file
THRESHOLDS_SCHEMA = "m4_thresholds_v1"
TTL_REPORT = 2  # 19.6b (j): ttl of the frozen P3 hint, for the cool-down simulation of the report only


def validation_seeds(start: int = VAL_SEEDS[0], n: int = 100) -> list[int]:
    """Seed list of the threshold script: refuses anything outside nominal validation 2000-2099 (19.6b (c))."""
    start, n = int(start), int(n)
    if n < 1 or start < VAL_SEEDS[0] or start + n - 1 > VAL_SEEDS[1]:
        raise ValueError(f"thresholds use validation seeds {VAL_SEEDS[0]}-{VAL_SEEDS[1]} only, got start={start} n={n}")
    return list(range(start, start + n))


def fire_masks(u, v, k, full, tau: dict) -> dict:
    """Per-slot boolean condition of each component (no inert filter, no cool-down); v, k need a full window."""
    u, v, k, full = np.asarray(u, float), np.asarray(v, float), np.asarray(k, float), np.asarray(full, bool)
    with np.errstate(invalid="ignore"):
        return {"u": u > tau["tau_u"], "v": full & (v > tau["tau_v"]),
                "k": full & (k >= k_threshold_int(tau["tau_k"]))}


def simulate_cooldown(mask, ttl: int = TTL_REPORT) -> int:
    """Number of calls when each fire blocks the next `ttl` slots (19.6b (j) (2), report only)."""
    n, blocked_until = 0, -1
    for i, f in enumerate(np.asarray(mask, bool)):
        if f and i > blocked_until:
            n += 1
            blocked_until = i + int(ttl)
    return n


def k_distribution(k, full, W: int = W_DEFAULT) -> dict:
    """Fraction of full-window slots for each k value 0..W (keys are the integers as strings)."""
    kf = np.asarray(k, float)[np.asarray(full, bool)]
    return {str(j): float((kf == j).sum() / max(len(kf), 1)) for j in range(int(W) + 1)}


def threshold_report(ser: dict, n_cycles: int, W: int = W_DEFAULT, ttl: int = TTL_REPORT, has_u: bool = True):
    """(entry, report) of ONE checkpoint from its validation series (19.6b (c), (d), (j)). `entry` is what
    thresholds.json stores; `report` is the full descriptive record. Nothing here is tuned."""
    u, v, k, full = (np.asarray(ser[x]) for x in ("u", "v", "k", "full"))
    tau = compute_thresholds(u, v, k, full)
    rates = fire_rates(u, v, k, full, tau)
    cls = classify_components(rates, has_u=has_u)
    inert = [n for n in COMPONENTS if cls[n]["inert"]]
    union_rate = fire_rates(u, v, k, full, tau, inert=inert)["union"]
    masks = fire_masks(u, v, k, full, tau)
    union = np.zeros(len(u), bool)
    for n in COMPONENTS:
        if n not in inert:
            union |= masks[n]
    fin = lambda x: float(x) if math.isfinite(float(x)) else None
    entry = {"q": tau["q"], "W": int(W), "tau_u": fin(tau["tau_u"]), "tau_v": float(tau["tau_v"]),
             "tau_k": float(tau["tau_k"]), "tau_k_int": int(tau["tau_k_int"]),
             "components": {n: dict(cls[n]) for n in COMPONENTS}, "inert": inert,
             "union_rate_noninert": float(union_rate), "trigger_degenerate": bool(trigger_degenerate(union_rate))}
    vf, kf = v[full], k[full]
    nc = int(n_cycles)
    raw, cd = int(union.sum()), simulate_cooldown(union, ttl)
    comps = {
        "u": {"threshold": fin(tau["tau_u"]), "n_distinct": len(np.unique(u[np.isfinite(u)]))},
        "v": {"threshold": float(tau["tau_v"]), "n_distinct": len(np.unique(vf)),
              "fraction_zero": float((vf == 0).mean()) if len(vf) else None},
        "k": {"threshold": float(tau["tau_k"]), "tau_k_int": int(tau["tau_k_int"]),
              "n_distinct": len(np.unique(kf))},
    }
    for n in COMPONENTS:
        comps[n].update(fire_rate=cls[n]["fire_rate"], inert=cls[n]["inert"], reason=cls[n]["reason"])
    report = {"components": comps, "k_distribution": k_distribution(k, full, W),
              "v_fraction_zero": comps["v"]["fraction_zero"],
              "frac_no_emergency": float(np.asarray(ser["no_emergency"], bool).mean()),
              "union_fire_rate": float(union_rate), "trigger_degenerate": entry["trigger_degenerate"],
              "inert": inert, "ttl": int(ttl), "n_cycles": nc, "n_slots": len(u), "n_full_slots": int(full.sum()),
              "total_calls_raw": raw, "total_calls_cooldown": cd,
              "expected_calls_per_cycle_raw": raw / nc, "expected_calls_per_cycle_cooldown": cd / nc,
              "u_min_max": [float(np.nanmin(u)), float(np.nanmax(u))] if np.isfinite(u).any() else None}
    return entry, report


def make_thresholds_doc(entries: dict, manifest: dict) -> dict:
    """The thresholds.json document: versioned schema, manifest, one entry per checkpoint (key = run path)."""
    return {"schema": THRESHOLDS_SCHEMA, "manifest": manifest, "checkpoints": entries}


def _num(x, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise ValueError(f"thresholds.json: {what} must be a finite number, got {x!r}")
    return float(x)


def load_thresholds(path, checkpoint: str) -> dict:
    """Read and validate the entry of `checkpoint` in a thresholds.json of schema m4_thresholds_v1: schema, required
    keys, finite numbers, tau_k_int = ceil(tau_k), and degenerate/inert flags re-derived from the stored fire rates
    (19.6b (d)); any inconsistency raises ValueError. Returns the entry (a plain dict)."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read thresholds file {path}: {e}") from e
    if not isinstance(doc, dict) or doc.get("schema") != THRESHOLDS_SCHEMA:
        raise ValueError(f"thresholds file schema is not {THRESHOLDS_SCHEMA}")
    cps = doc.get("checkpoints")
    if not isinstance(cps, dict) or checkpoint not in cps:
        raise ValueError(f"checkpoint {checkpoint!r} not in thresholds file")
    e = cps[checkpoint]
    for key in ("q", "tau_u", "tau_v", "tau_k", "tau_k_int", "components", "inert", "union_rate_noninert",
                "trigger_degenerate"):
        if key not in e:
            raise ValueError(f"thresholds entry misses {key!r}")
    comps = e["components"]
    if not isinstance(comps, dict) or set(comps) != set(COMPONENTS) or not all(isinstance(c, dict) for c in comps.values()):
        raise ValueError("thresholds entry components must be exactly u, v, k, each an object")
    if _num(e["q"], "q") != QUANTILE:
        raise ValueError(f"q must be {QUANTILE}")
    if isinstance(e.get("W"), bool) or not isinstance(e.get("W"), int) or e["W"] < 1:
        raise ValueError("W must be a positive integer")
    if not isinstance(e["inert"], list) or not all(isinstance(x, str) for x in e["inert"]):
        raise ValueError("inert must be a list of component names")
    _num(e["tau_v"], "tau_v")
    _num(e["tau_k"], "tau_k")
    _num(e["union_rate_noninert"], "union_rate_noninert")
    if int(_num(e["tau_k_int"], "tau_k_int")) != k_threshold_int(e["tau_k"]):
        raise ValueError("tau_k_int is not ceil(tau_k)")
    rates = {n: _num(comps[n].get("fire_rate"), f"fire_rate of {n}") for n in COMPONENTS}
    if not all(0.0 <= r <= 1.0 for r in rates.values()) or not 0.0 <= e["union_rate_noninert"] <= 1.0:
        raise ValueError("fire rates must lie in [0, 1]")
    want = classify_components(rates, has_u=comps["u"].get("reason") != "no_ensemble_heads")
    for n in COMPONENTS:
        if bool(comps[n].get("inert")) != want[n]["inert"] or comps[n].get("reason") != want[n]["reason"]:
            raise ValueError(f"inert flag/reason of component {n} is inconsistent with its fire rate")
    inert = [n for n in COMPONENTS if want[n]["inert"]]
    if sorted(e["inert"]) != sorted(inert):
        raise ValueError("inert list is inconsistent with the component flags")
    if e["tau_u"] is None:
        if "u" not in inert:
            raise ValueError("tau_u is null but component u is not inert")
    else:
        _num(e["tau_u"], "tau_u")
    if bool(e["trigger_degenerate"]) != trigger_degenerate(e["union_rate_noninert"]):
        raise ValueError("trigger_degenerate is inconsistent with union_rate_noninert")
    return e


def trigger_from_thresholds(path, checkpoint: str) -> HybridTrigger:
    """HybridTrigger of `checkpoint` from a validated thresholds.json; inert components are disabled."""
    e = load_thresholds(path, checkpoint)
    tau_u = float("nan") if e["tau_u"] is None else float(e["tau_u"])
    trig = HybridTrigger(tau_u, e["tau_v"], e["tau_k"], inert=e["inert"])
    trig.trigger_degenerate = bool(e["trigger_degenerate"])  # exposed, never raised on (19.6b (d): finding says untested)
    return trig


# ------------------------------------------------------------------------------------------------ (e) latency, causes
def latency_discarded(latency_s: float, timeout_slots: int = TIMEOUT_SLOTS_M4, slot_s: float = 1.0) -> bool:
    """A-52: the answer is discarded iff ceil(latency_s / 1 s - 1e-12) > 1 (== inference_latency_ms > 1000)."""
    return math.ceil(float(latency_s) / slot_s - 1e-12) > timeout_slots


def failure_cause(rec: dict) -> str:
    """Cause of one client log record (spec 19.7): 'budget_cap' (refused, no request); infrastructure (error not
    None, even if its latency also exceeds 1 s): 'infra_429' (HTTP 429 after retries), 'infra_timeout' (TimeoutError),
    'infra_other'; 'discard' (answered but slower than 1000 ms) or 'ok'. Taken from the client log, not from the
    runtime. Invalid JSON is not visible here (an LLM outcome decided by the runtime): see run_m4_episodes."""
    if rec.get("error") == "budget_cap":
        return "budget_cap"
    if rec.get("error") is not None:
        if rec.get("http_status") == 429:
            return "infra_429"
        return "infra_timeout" if rec["error"] == "TimeoutError" else "infra_other"
    return "discard" if latency_discarded(float(rec["inference_latency_ms"]) / 1000.0) else "ok"


def is_infrastructure(cause) -> bool:
    """True for the causes that count toward the 'not measured' test of 19.7 (429, timeout, other network error)."""
    return isinstance(cause, str) and cause.startswith("infra_")


# ------------------------------------------------------------------------------------------------ (f), (g) prompt
class TriggerStats(NamedTuple):
    """(u_t, v_t, k_t): passed to the prompt builder as a separate argument, never added to the summary dict."""

    u: float
    v: float
    k: int


ROLE = ("ROLE\nYou are the central arbiter of a UAV edge network and set hard limits for the next slots; classes: "
        "0 Emergency (weight 3), 1 Important (2), 2 Normal (1).")
RULES = ("RULES\n"
         "If k_t is high, lower a_I and a_N.\n"
         "Lowering a_I and a_N saves energy for later Emergency tasks but lowers their own success.\n"
         "Reserving subcarriers protects Emergency transmissions but removes carriers from the other classes.\n"
         "If recent slots look normal, keep the caps high.")
OUTPUT = ("OUTPUT\nAnswer with exactly one JSON object with the keys alpha_cap, reserved_subcarriers, class_first, "
          "ttl_slots, source. No explanation, no other text, no markdown.")


def post_estimates(summary: dict, reference: Directive) -> dict:
    """A-50: energy allowance of the E-11 cap alone, allow_c(a) = F_c * min(1, a / R) (exact for the class mean
    because e_cap is linear in E), for the default a = 2.5 and for the reference caps; rounded to 3 decimals."""
    R = max(int(summary["slots_left"]), 1)
    F = [float(f) for f in summary["energy_frac_by_class"]]
    return {"default": [round(f * min(1.0, 2.5 / R), 3) for f in F],
            "reference": [round(f * min(1.0, float(a) / R), 3) for f, a in zip(F, reference.alpha_cap, strict=True)]}


def _frac(s, n) -> str:
    return "n/a" if n == 0 else f"{s / n:.3f}"


def _succ(counts) -> str:
    return " ".join(f"{name}={s}/{n}={_frac(s, n)}" for name, (n, s) in zip("EIN", counts, strict=True))


def _by_class(vals) -> str:
    return " ".join(f"{name}={x:.3f}" for name, x in zip("EIN", vals, strict=True))


def build_m4_prompt(summary: dict, stats: TriggerStats, reference: Directive, ttl_hint: int = 2) -> str:
    """5-block compact prompt (19.6b (f)): headers ROLE, CONSTRAINTS, STATE, RULES, OUTPUT, one per line. `stats` =
    (u_t, v_t, k_t). The reference caps are shown in STATE, the hard range [0.0, 2.5] in CONSTRAINTS."""
    m = int(summary["n_subcarriers"])
    cons = ("CONSTRAINTS\n"
            "alpha_cap: 3 numbers in [0.0, 2.5], order Emergency, Important, Normal.\n"
            f"reserved_subcarriers: list of at most {m - 1} distinct integers in [0, {m - 1}].\n"
            f"class_first: must be false. ttl_slots: integer >= 1 (suggested {int(ttl_hint)}). "
            'source: "llm". No other field.')
    est = post_estimates(summary, reference)
    a = reference.alpha_cap
    state = ("STATE\n"
             f"slot={summary['slot']} slots_left={summary['slots_left']} n_subcarriers={m}\n"
             f"last_slot_success {_succ(summary['last_slot_tasks_success_by_class'])}\n"
             f"cycle_success {_succ(summary['cycle_tasks_success_by_class'])}\n"
             f"uav_prev_load={[round(float(x), 1) for x in summary['uav_prev_arrivals']]} "
             f"uav_prev_missed={[round(float(x), 1) for x in summary['uav_prev_missed']]}\n"
             f"energy_frac {_by_class(summary['energy_frac_by_class'])}\n"
             f"u_t={float(stats.u):.4f} v_t={float(stats.v):.4f} k_t={int(stats.k)}\n"
             f"energy_allowance_cap_2.5 {_by_class(est['default'])}\n"
             f"energy_allowance_reference {_by_class(est['reference'])}\n"
             f"reference a_E={a[0]:g} a_I={a[1]:g} a_N={a[2]:g} reserved={sorted(reference.reserved_subcarriers)}")
    return f"{ROLE}\n{cons}\n{state}\n{RULES}\n{OUTPUT}"


class M4LLMArbiter:
    """LLM slow loop of the M4 upgrade: decide(summary, stats) -> (raw answer, latency_s) from the 5-block prompt.
    The client may be a real client, MockLLMClient or a FaultInjector. A BudgetRefusal is passed through."""

    takes_stats = True

    def __init__(self, client, rule, ttl_hint: int = 2, reference: Directive | None = None):
        self.client, self.rule, self.ttl_hint, self.reference = client, rule, int(ttl_hint), reference

    def decide(self, summary: dict, stats: TriggerStats):
        ref = self.reference if self.reference is not None else self.rule.decide(summary)
        return self.client.complete(build_m4_prompt(summary, stats, ref, self.ttl_hint))


def _call_cause(arbiter, latency_s: float, fell_back: bool) -> str:
    """Cause of the LLM call just made: from the client log if the client keeps one (budget_cap, infra_*, discard,
    ok); else from the latency rule. An answer that was accepted by the latency rule but replaced by the rule arbiter
    (cause ok in the log, runtime fallback) is 'invalid_json'."""
    log = getattr(getattr(arbiter, "client", None), "log", None)
    cause = failure_cause(log[-1]) if log else ("discard" if latency_discarded(latency_s) else "ok")
    return "invalid_json" if cause == "ok" and fell_back else cause


# ------------------------------------------------------------------------------------------------ run loop
def run_m4_episodes(env, learner, seeds, trigger: HybridTrigger, arbiter, fallback, W: int = W_DEFAULT):
    """One continuous run (19.6b (a), (i)): `seeds` ascending, ONE ArbiterRuntime(timeout_slots = 1) and ONE slot
    window for the whole run; slot times are absolute (a directive active or pending at a cycle end stays so at the
    next cycle start). The fast loop acts greedily under the active directive. Returns (rows per episode, slot
    records). `arbiter`: a RuleArbiter (L = 0) or an object with takes_stats = True (M4LLMArbiter). The E3 loop
    (`run_episodes`, TIMEOUT_SLOTS = 2) is not used or changed."""
    check_run_seeds(seeds)
    cfg = env.cfg
    shield = PrioShield(cfg)
    rt = ArbiterRuntime(fallback_rule=fallback, timeout_slots=TIMEOUT_SLOTS_M4, force_edf=True)
    win = SlotWindow(W)
    rows, slot_recs = [], []
    t_abs = 0
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        state, hist, ood_win = info["state"], [], info.get("ood")  # the label is for the window metric only
        n_trig = n_calls = n_refused = viol = rviol = n_dir = 0
        fb0 = rt.n_fallbacks
        for t in range(cfg.n_slots):
            cause = None
            u_t = float(learner.uncertainty(state)) if hasattr(learner, "uncertainty") else float("nan")
            v_t, k_t, full = win.v, win.k, win.full
            summary = arbiter_summary(env, hist, 0.0)  # stats go to the prompt separately, never into the summary
            active = directive_active(rt, t_abs)
            comps = trigger.components(u_t, v_t, k_t, full)
            fired = trigger.fires(u_t, v_t, k_t, full, active)
            if fired:
                if getattr(arbiter, "takes_stats", False):
                    # A-55: u = nan (no ensemble heads) is shown as 0.0 in the prompt
                    res = arbiter.decide(summary, TriggerStats(0.0 if math.isnan(u_t) else u_t, v_t, k_t))
                    raw, lat = res
                    n_refused += isinstance(res, BudgetRefusal)
                    fb_before = rt.n_fallbacks
                    # A-52: ArbiterRuntime(timeout_slots = 1): an answer or a discard takes effect at t + 1
                    rt.submit(raw, t_abs, lat, summary)
                    cause = _call_cause(arbiter, lat, rt.n_fallbacks > fb_before)
                else:
                    rt.submit(arbiter.decide(summary), t_abs, 0.0, summary)
                n_calls += 1
                n_trig += 1
            d: Directive = rt.directive_for_slot(t_abs)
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
            rv = int(info.get("reserved_violations", 0))
            viol += rv
            rviol += rv
            hist.append(info["outcomes"])
            win.push(info["outcomes"])
            slot_recs.append({"seed": seed, "t": t, "t_abs": t_abs, "u": u_t, "v": v_t, "k": k_t, "full": full,
                              "fired": fired, "comp_u": comps["u"], "comp_v": comps["v"], "comp_k": comps["k"],
                              "source": d.source, "class_first": d.class_first, "cause": cause})
            t_abs += 1
        s = summarize_prio(hist, cfg.class_weights)
        we = [] if ood_win is None else [o for t in range(ood_win["start"], ood_win["start"] + ood_win["length"])
                                         for o in hist[t] if o.task_class == 0]
        rows.append({"seed": seed, "ws": s["weighted_success"], "success_E": s["success_E"],
                     "success_I": s["success_I"], "success_N": s["success_N"], "miss_E": s["miss_E"],
                     "n_E": s["n_E"], "violations": viol, "reserved_violations": rviol, "n_directive_slots": n_dir,
                     "n_triggers": n_trig, "n_calls": n_calls, "n_refused": n_refused,
                     "n_fallbacks": rt.n_fallbacks - fb0,
                     "window_success_E": sum(o.success for o in we) / len(we) if we else float("nan"),
                     "window_n_E": len(we)})
    return rows, slot_recs
