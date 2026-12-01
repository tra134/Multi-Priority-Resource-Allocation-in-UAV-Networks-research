"""Slow loop and its hard-constraint channel for env-v3.3 (docs/extension_design.md Section 14, spec Section 18).

E-13 Directive: the only thing a slow-loop arbiter outputs (alpha cap per class, subcarriers reserved for Emergency,
class-first UAV scheduling, TTL, source). E-14 runtime: latency in slots, TTL expiry to the default directive,
schema validation, deterministic rule fallback on any failure. E-15 trigger. The arbiter summary and the prompt are
built from measured quantities only: no scenario / OOD label, window or seed ever enters them (Rule 4).
No real LLM client lives here: MockLLMClient (pipeline checks only, Rule 4) and FaultInjector (S5).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import ClassVar

import numpy as np

from uavmec.agents.pd_es import ALPHA_MAX, EnergyShield
from uavmec.env.types import SensorAction

DIRECTIVE_FIELDS = ("alpha_cap", "reserved_subcarriers", "class_first", "ttl_slots", "source")
SOURCES = ("default", "rule", "pd", "llm", "fallback_rule")
TIMEOUT_SLOTS = 2  # design 14.4: a decision later than 2 slots is a failure


@dataclass(frozen=True)
class Directive:
    """E-13 (design 14.3). alpha_cap = (a_E, a_I, a_N) in [0, ALPHA_MAX]; reserved_subcarriers: at most M - 1
    indices reserved for Emergency on every UAV; class_first: UAV scheduler mode; ttl_slots >= 1."""

    alpha_cap: tuple = (ALPHA_MAX, ALPHA_MAX, ALPHA_MAX)
    reserved_subcarriers: frozenset = frozenset()
    class_first: bool = False
    ttl_slots: int = 1
    source: str = "default"


DEFAULT_DIRECTIVE = Directive()  # the fast loop alone (E-11 pacing), deterministic


def validate_directive(obj, cfg) -> Directive | None:
    """Schema check (design 14.4). Returns a Directive, or None if anything is missing, unknown or out of range."""
    if isinstance(obj, Directive):
        obj = {f: getattr(obj, f) for f in DIRECTIVE_FIELDS}
    if not isinstance(obj, dict) or set(obj) != set(DIRECTIVE_FIELDS):
        return None
    m = int(cfg.n_subcarriers)
    try:
        a = obj["alpha_cap"]
        if isinstance(a, (str, bytes)) or len(a) != 3:
            return None
        alpha = tuple(float(x) for x in a)
        if any(isinstance(x, bool) for x in a) or not all(math.isfinite(x) and 0.0 <= x <= ALPHA_MAX for x in alpha):
            return None
        r = obj["reserved_subcarriers"]
        if isinstance(r, (str, bytes)):
            return None
        res = list(r)
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in res):
            return None
        if len(set(res)) != len(res) or len(res) > m - 1 or any(not 0 <= int(x) < m for x in res):
            return None
        cf, ttl, src = obj["class_first"], obj["ttl_slots"], obj["source"]
        if not isinstance(cf, bool) or isinstance(ttl, bool) or not isinstance(ttl, (int, np.integer)) or ttl < 1:
            return None
        if src not in SOURCES:
            return None
    except (TypeError, ValueError):
        return None
    return Directive(alpha, frozenset(int(x) for x in res), cf, int(ttl), src)


def _as_cfg(m: int):
    return SimpleNamespace(n_subcarriers=int(m))


# ------------------------------------------------------------------------------------------- fast-loop enforcement
class PrioShield:
    """E-11 shield with the directive (design 14.3): executed alpha = min(alpha, a_class), then the E-11 projection;
    a non-Emergency offload on a reserved subcarrier moves to the lowest non-reserved index. Uses only the sensor's
    own quantities and the broadcast directive."""

    def __init__(self, cfg, alpha_max: float = ALPHA_MAX):
        self.cfg, self.base = cfg, EnergyShield(cfg, alpha_max)

    def estimate(self, env, i: int, action: SensorAction) -> float:
        return self.base.estimate(env, i, action)

    def project(self, env, i: int, action: SensorAction, alpha: float, directive: Directive | None) -> SensorAction:
        d = DEFAULT_DIRECTIVE if directive is None else directive
        c = int(env.task_classes[i]) if self.cfg.priority_classes else 2
        out = self.base.project(env, i, action, min(float(alpha), float(d.alpha_cap[c])))
        if out.target > 0 and c != 0 and out.subcarrier in d.reserved_subcarriers:  # energy does not depend on it
            free = min(s for s in range(self.cfg.n_subcarriers) if s not in d.reserved_subcarriers)
            out = SensorAction(out.target, free, out.power_frac, out.bw_frac)
        return out


# --------------------------------------------------------------------------------------------- arbiter input
def arbiter_summary(env, history, u_t: float = 0.0) -> dict:
    """Aggregated, measurable quantities for the arbiter at the start of slot env.t (design 14.4).

    history: list of per-slot outcome lists of the current cycle. Counts, not rates (no nan), so summaries compare
    exactly. Contains no scenario / OOD label (Rule 4)."""
    cfg = env.cfg
    cls = np.asarray(env.task_classes, int)
    frac = np.asarray(env.battery, float) / float(cfg.sensor_energy_budget_j)
    last = history[-1] if history else []
    flat = [o for slot in history for o in slot]

    def counts(outs):
        return [[int(sum(1 for o in outs if o.task_class == c)), int(sum(1 for o in outs if o.task_class == c
                                                                         and o.success))] for c in range(3)]

    return {
        "slot": int(env.t), "slots_left": int(cfg.n_slots - env.t), "n_slots": int(cfg.n_slots),
        "n_sensors": int(cfg.n_sensors), "n_uavs": int(cfg.n_uavs), "n_subcarriers": int(cfg.n_subcarriers),
        "uav_prev_arrivals": [float(x) for x in env.prev_uav_arrivals],
        "uav_prev_missed": [float(x) for x in env.prev_uav_missed],
        "tasks_now_by_class": [int((cls == c).sum()) for c in range(3)],
        "energy_frac_by_class": [round(float(frac[cls == c].mean()), 6) if (cls == c).any() else 0.0
                                 for c in range(3)],
        "last_slot_tasks_success_by_class": counts(last),
        "cycle_tasks_success_by_class": counts(flat),
        "uncertainty": float(u_t),
    }


PROMPT_VARIANTS = ("P1", "P2", "P3")  # spec 18.8
TRADE_OFF = (
    "Trade-off: a lower cap for Important or Normal tasks makes those sensors spend less energy now, so they keep "
    "energy for later Emergency tasks of the cycle, but their own current tasks then succeed less often. Reserving "
    "subcarriers keeps Emergency transmissions free of co-channel interference but leaves fewer carriers for the "
    "other classes. The objective is the class-weighted success, with at least half of the Emergency tasks served."
)


def build_prompt(summary: dict, variant: str = "P1", ttl_hint: int = 3, reference: dict | None = None) -> str:
    """Prompt for an LLM arbiter, from the summary only (spec 18.8 variants P1, P2, P3). Asks for a JSON object with
    exactly the Directive fields; class_first must be false (EDF, spec 18.8)."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}")
    m = int(summary["n_subcarriers"])
    parts = [(
        "You control a UAV edge-computing network for one cycle of slots. Classes: 0 Emergency (weight 3), "
        "1 Important (weight 2), 2 Normal (weight 1). You may only set hard limits for the next slots: "
        "alpha_cap (3 numbers in [0, 2.5], the per-class energy pacing cap, order Emergency, Important, Normal), "
        f"reserved_subcarriers (list of at most {m - 1} distinct integers in [0, {m - 1}] usable only by Emergency), "
        f"class_first (must be false), ttl_slots (integer >= 1, suggested {int(ttl_hint)}), source (\"llm\").")]
    if variant in ("P2", "P3"):
        parts.append(TRADE_OFF)
    if variant == "P3" and reference is not None:
        parts.append(f"Reference limits of a tuned rule controller: {json.dumps(reference, sort_keys=True)}.")
    parts.append(f"Measured state: {json.dumps(summary, sort_keys=True)}")
    parts.append("Answer with one JSON object with exactly these keys and nothing else.")
    return "\n".join(parts)


# ------------------------------------------------------------------------------------------------- arbiters
class RuleArbiter:
    """Deterministic if-else arbiter (design 14.4): caps for Important and Normal, the r highest subcarrier indices
    reserved for Emergency, class-first scheduling."""

    def __init__(self, a_I: float, a_N: float, r: int, ttl_slots: int = 3, class_first: bool = True):
        """class_first: E0 design default True; spec 18.8 runs every variant with False (EDF)."""
        self.a_I, self.a_N, self.r, self.ttl = float(a_I), float(a_N), int(r), int(ttl_slots)
        self.class_first = bool(class_first)

    def decide(self, summary: dict) -> Directive:
        m = int(summary["n_subcarriers"])
        res = frozenset(range(m - min(self.r, m - 1), m))
        return Directive((ALPHA_MAX, self.a_I, self.a_N), res, self.class_first, self.ttl, "rule")


class PDArbiter:
    """Primal-dual slow loop (design 14.4): lambda_E <- max(0, lambda_E + eta_E (miss_E - eps_E)) once per cycle;
    directive at the cycle start: a_I = alpha_max / (1 + lambda_E), a_N = alpha_max / (1 + 2 lambda_E)."""

    def __init__(self, eta_E: float, eps_E: float, lam0: float = 0.0, class_first: bool = True):
        """class_first: E0 design (class-first when lambda_E > 0); spec 18.8 runs with False (EDF)."""
        self.eta, self.eps, self.lam = float(eta_E), float(eps_E), max(0.0, float(lam0))
        self.class_first = bool(class_first)

    def end_cycle(self, miss_E: float) -> float:
        self.lam = max(0.0, self.lam + self.eta * (float(miss_E) - self.eps))
        return self.lam

    def decide(self, summary: dict) -> Directive:
        lam = self.lam
        return Directive((ALPHA_MAX, ALPHA_MAX / (1.0 + lam), ALPHA_MAX / (1.0 + 2.0 * lam)), frozenset(),
                         self.class_first and lam > 0.0, int(summary["n_slots"]), "pd")


class Trigger:
    """E-15: fire iff (u_t > tau_u or m_t > tau_m) and no non-default directive is active (cool-down)."""

    def __init__(self, tau_u: float, tau_m: float):
        self.tau_u, self.tau_m = float(tau_u), float(tau_m)

    def fires(self, u_t: float, m_t: float, active: bool) -> bool:
        return (not active) and (float(u_t) > self.tau_u or float(m_t) > self.tau_m)


class MockLLMClient:
    """Deterministic stand-in for an LLM (pipeline checks only; never evidence, Rule 4). complete(prompt) returns
    (text, latency_s): an invalid answer with probability invalid_rate, else a fixed valid directive."""

    ANSWER: ClassVar[dict] = {"alpha_cap": [2.5, 1.5, 0.75], "reserved_subcarriers": [], "class_first": True,
                              "ttl_slots": 3, "source": "llm"}

    def __init__(self, latency_s: float, invalid_rate: float = 0.0, seed: int = 0):
        self.latency, self.invalid_rate = float(latency_s), float(invalid_rate)
        self.rng = np.random.default_rng(seed)
        self.n_calls = 0

    def complete(self, prompt: str) -> tuple[str, float]:
        self.n_calls += 1
        if self.rng.uniform() < self.invalid_rate:
            return "{not valid json", self.latency
        return json.dumps(self.ANSWER), self.latency


class FaultInjector:
    """S5 (design 14.6): wraps any client; adds latency and replaces answers by invalid text with probability
    invalid_rate. Local, no API cost; used only in the OOD evaluation."""

    TIMEOUT_EXTRA_S = 2.5  # spec 18.9: an injected timeout adds 2.5 s (L > 2 slots)

    def __init__(self, inner, extra_latency_s: float = 0.0, invalid_rate: float = 0.0, seed: int = 0,
                 timeout_rate: float = 0.0):
        """Per call one uniform u: u < timeout_rate -> +2.5 s latency (timeout); timeout_rate <= u <
        timeout_rate + invalid_rate -> invalid text. extra_latency_s is added to every call."""
        self.inner, self.extra, self.invalid_rate = inner, float(extra_latency_s), float(invalid_rate)
        self.timeout_rate = float(timeout_rate)
        self.rng = np.random.default_rng(seed)

    def complete(self, prompt: str) -> tuple[str, float]:
        text, lat = self.inner.complete(prompt)
        u = self.rng.uniform()
        lat = float(lat) + self.extra
        if u < self.timeout_rate:
            lat += self.TIMEOUT_EXTRA_S
        elif u < self.timeout_rate + self.invalid_rate:
            text = '{"alpha_cap": "broken"'
        return text, lat


class LLMArbiter:
    """LLM slow loop: decide(summary) -> (raw answer, latency_s); validation and fallback happen in ArbiterRuntime."""

    def __init__(self, client, rule: RuleArbiter):
        self.client, self.rule = client, rule

    def decide(self, summary: dict) -> tuple[str, float]:
        return self.client.complete(build_prompt(summary))


# --------------------------------------------------------------------------------------------------- runtime
class ArbiterRuntime:
    """E-14: holds the submitted directives; directive_for_slot(t) is the latest one active at t, else the default.

    submit(decision, t_issue, latency_s, summary): effective from t_issue + ceil(latency / slot) for ttl slots.
    Failure (timeout > TIMEOUT_SLOTS, unparseable or invalid) -> the rule arbiter's directive (source fallback_rule)
    from the slot the failure is detected (timeout: t_issue + TIMEOUT_SLOTS)."""

    def __init__(self, fallback_rule: RuleArbiter, slot_s: float = 1.0, timeout_slots: int = TIMEOUT_SLOTS,
                 force_edf: bool = False):
        """force_edf (spec 18.8): every applied directive gets class_first = False."""
        self.rule, self.slot_s, self.timeout = fallback_rule, float(slot_s), int(timeout_slots)
        self.force_edf = bool(force_edf)
        self.entries: list[tuple[int, Directive]] = []
        self.n_fallbacks = 0

    def _fallback(self, summary: dict, start: int) -> None:
        self.n_fallbacks += 1
        self._add(start, replace(self.rule.decide(summary), source="fallback_rule"))

    def _add(self, start: int, d: Directive) -> Directive:
        if self.force_edf:
            d = replace(d, class_first=False)
        self.entries.append((start, d))
        return d

    def submit(self, decision, t_issue: int, latency_s: float, summary: dict) -> Directive | None:
        lat = math.ceil(float(latency_s) / self.slot_s - 1e-12) if latency_s > 0 else 0
        if lat > self.timeout:
            self._fallback(summary, t_issue + self.timeout)
            return None
        if isinstance(decision, (str, bytes)):
            try:
                decision = json.loads(decision)
            except (ValueError, TypeError):
                decision = None
        d = validate_directive(decision, _as_cfg(summary["n_subcarriers"]))
        if d is None:
            self._fallback(summary, t_issue + lat)
            return None
        return self._add(t_issue + lat, d)

    def directive_for_slot(self, t: int) -> Directive:
        for start, d in reversed(self.entries):
            if start <= t < start + d.ttl_slots:
                return d
        return DEFAULT_DIRECTIVE
