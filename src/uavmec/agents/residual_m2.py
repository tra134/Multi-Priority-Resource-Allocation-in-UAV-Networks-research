"""Residual Analytical-MARL and the safe two-timescale directive (docs/lin2025_spec.md Section 20; design Section 16,
E-23 to E-30, assumptions A-72 to A-79).

M2 = DecOpportunisticPacedPrio(2, 3, 2) is the base policy. M3' adds a bounded residual (Delta_m, Delta_k, Delta_b) to
M2's margin, class pacing factor and UAV-score load weight; the E-11 shield with alpha_S = 6.0 is the last step.
M4' acts through Directive v2 (gamma_Emg >= 1, reserved subcarriers). With a zero residual, the default directive and
the shield inactive, `ResidualM2.act` returns exactly the actions of `DecOpportunisticPacedPrio(2, 3, 2).act`.
One edge case differs (found at review): in the last slots M2 can choose local computing with e_loc > E (its allowance
k_c E / R exceeds E when R <= 2); the shield cap min(E, alpha_S E / R) = E then defers it to a power-0 skip. The task
fails either way (local energy is not available), only the drained battery differs; it never occurred in 6 400 slots of
the smoke run.

Contents: constants and Directive v2; hard shield; ResidualM2 (M2 with residual and directive); ResidualActor (M3'
network, zero-initialised head); RuleArbiterV2 and its 12-configuration grid (M4'-Rule); the v2 runtime with
`timeout_slots`; the 5-block prompt, LocalLLMArbiter, LocalQwenClient and a mock client (M4'-LocalLLM); and the run
loop `run_m4v2_episodes` with the G-E4 counters. The PPO learner of M3' is in `uavmec.agents.pd_res`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from uavmec.agents.pd_es import EnergyShield, energy_cap, remaining_slots
from uavmec.baselines.policies import (
    DecOpportunisticPacedPrio,
    _alone_rate,
    _class_of,
    _n_sub,
    _own_gain,
)
from uavmec.env.energy import local_energy_required
from uavmec.env.types import SensorAction

# ------------------------------------------------------------------------------------------------ constants (A-72..A-76)
ALPHA_SHIELD = 6.0  # A-72: alpha_S = 2 k
DELTA_M, DELTA_K, DELTA_B, M_MIN = 0.5, math.log(1.5), 1.0, 1.0  # A-73
GAMMA_MAX = 2.0  # A-76
RESIDUAL_BOUNDS = SimpleNamespace(delta_m=DELTA_M, delta_k=DELTA_K, delta_b=DELTA_B, m_min=M_MIN, gamma_max=GAMMA_MAX,
                                  alpha_shield=ALPHA_SHIELD)
V2_FIELDS = ("gamma_emg", "reserved_subcarriers", "ttl_slots", "source")
V2_SOURCES = ("default", "rule", "llm", "fallback_rule")


# ------------------------------------------------------------------------------------------------------ Directive v2
@dataclass(frozen=True)
class DirectiveV2:
    """E-28: gamma_emg in [1, 2] (Emergency pacing gain), reserved subcarriers (Emergency only), TTL, source."""

    gamma_emg: float = 1.0
    reserved_subcarriers: frozenset = frozenset()
    ttl_slots: int = 1
    source: str = "default"


DEFAULT_DIRECTIVE_V2 = DirectiveV2()


def validate_directive_v2(obj, cfg) -> DirectiveV2 | None:
    """Schema check (E-28). A DirectiveV2 or a dict with exactly the v2 fields; out-of-range values are invalid, never
    clipped. Returns a DirectiveV2 or None."""
    if isinstance(obj, DirectiveV2):
        obj = {f: getattr(obj, f) for f in V2_FIELDS}
    if not isinstance(obj, dict) or set(obj) != set(V2_FIELDS):
        return None
    m = int(cfg.n_subcarriers)
    try:
        g = obj["gamma_emg"]
        if isinstance(g, bool) or not isinstance(g, (int, float, np.integer, np.floating)):
            return None
        g = float(g)
        if not (math.isfinite(g) and 1.0 <= g <= GAMMA_MAX):
            return None
        r = obj["reserved_subcarriers"]
        if isinstance(r, (str, bytes)):
            return None
        res = list(r)
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in res):
            return None
        if len(set(res)) != len(res) or len(res) > m - 1 or any(not 0 <= int(x) < m for x in res):
            return None
        ttl, src = obj["ttl_slots"], obj["source"]
        if isinstance(ttl, bool) or not isinstance(ttl, (int, np.integer)) or ttl < 1 or src not in V2_SOURCES:
            return None
    except (TypeError, ValueError):
        return None
    return DirectiveV2(g, frozenset(int(x) for x in res), int(ttl), src)


# ------------------------------------------------------------------------------------------------- hard shield (E-24)
def hard_shield(cfg) -> EnergyShield:
    """E-11 projection with alpha_max = alpha_S = 6.0 (use with alpha = ALPHA_SHIELD)."""
    return EnergyShield(cfg, alpha_max=ALPHA_SHIELD)


def shield_cap(env, i: int) -> float:
    """e_cap = min(E, alpha_S E / R) of sensor i at the current slot."""
    return energy_cap(float(env.battery[i]), remaining_slots(env), ALPHA_SHIELD, ALPHA_SHIELD)


# ------------------------------------------------------------------------------------- M2 with residual and directive
def _clean_residual(residual, n: int) -> np.ndarray:
    """(N, 3) raw residual in [-1, 1]; non-finite -> 0; None -> zeros (E-25)."""
    if residual is None:
        return np.zeros((n, 3))
    a = np.asarray(residual, dtype=float).reshape(n, 3)
    return np.clip(np.where(np.isfinite(a), a, 0.0), -1.0, 1.0)


def _gamma_of(directive) -> float:
    """gamma_Emg of a directive, clipped to [1, gamma_max] again (defence in depth, E-28); non-finite -> 1."""
    if directive is None:
        return 1.0
    g = float(directive.gamma_emg)
    return min(max(g, 1.0), GAMMA_MAX) if math.isfinite(g) else 1.0


class ResidualM2(DecOpportunisticPacedPrio):
    """E-23, E-25, E-28, E-29 (see module docstring). act(env, obs, rng, residual=None, directive=None)."""

    def __init__(self, margin: float = 2.0, pacing: float = 3.0, s: float = 2.0):
        super().__init__(margin, pacing, s)
        self.name = f"ResidualM2(m={self.margin:g},k={self.pacing:g},s={self.s:g})"

    def _target(self, env, n: int, w: float) -> int:
        """UAV choice of E-25: DecOpportunisticPaced's `_dec_target` with the load terms weighted by w (w = 1 is
        bit-identical: the two load terms are added one after the other, as there)."""
        cfg = env.cfg
        d = np.linalg.norm(np.asarray(env.sensor_pos)[n][None, :] - np.asarray(env.uav_pos), axis=1)
        score = d / (cfg.area_m * np.sqrt(2.0))
        if cfg.uav_load_obs:  # A-49
            arr = np.asarray(env.prev_uav_arrivals, dtype=float)
            score = score + w * (arr / cfg.n_sensors) + w * (np.asarray(env.prev_uav_missed, dtype=float)
                                                           / np.maximum(1.0, arr))
        return int(np.argmin(score))

    def act(self, env, obs, rng, residual=None, directive=None):
        cfg, m_sub = env.cfg, _n_sub(env)
        if cfg.uav_compute_hz is None or cfg.sensor_energy_budget_j is None:
            raise ValueError("ResidualM2 needs env-v3.2e or v3.3 (uav_compute_hz and sensor_energy_budget_j)")
        n_s = len(obs)
        res = _clean_residual(residual, n_s)
        gamma = _gamma_of(directive)
        reserved = sorted(x for x in directive.reserved_subcarriers if 0 <= int(x) < m_sub) if directive is not None else []
        reserved = reserved[:m_sub - 1]  # defence in depth (E-28): at most M - 1 reserved, valid indices only
        free = [s for s in range(m_sub) if s not in reserved]
        shield = hard_shield(cfg)
        left = max(1, cfg.n_slots - env.t)
        acts = []
        for n in range(n_s):
            c, d, e_n = float(env.task_sizes[n]), float(env.task_deadlines[n]), float(env.battery[n])
            cls = _class_of(env, n)
            m_eff = max(M_MIN, self.margin + DELTA_M * res[n, 0])
            factor = self._factor(env, n)
            if cls == 0:
                factor = factor * gamma
            factor = factor * float(np.exp(DELTA_K * res[n, 1]))
            allowance = factor * e_n / left
            g = _own_gain(env, n)
            k = self._target(env, n, 1.0 + DELTA_B * res[n, 2])
            act = SensorAction(k + 1, 0, 0.0, 0.0)  # skip
            proc = c * cfg.c_cyc / cfg.uav_compute_hz
            done = False
            if d - proc > 0:
                r_req = max(cfg.rate_req_bps, c / (d - proc))
                with np.errstate(over="ignore"):  # P-035
                    p_min = (float(np.exp2(np.float64(r_req) / cfg.subcarrier_bw_hz)) - 1.0) * cfg.noise_w / g[k]
                if p_min <= cfg.p_max_w:
                    p = min(cfg.p_max_w, m_eff * p_min)
                    e_off = p * c / float(_alone_rate(env, g[k], p))
                    if e_off <= e_n and e_off <= allowance:
                        act, done = SensorAction(k + 1, n % m_sub, p / cfg.p_max_w, 1.0), True
            if not done:
                e_loc = float(local_energy_required(c, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
                if c * cfg.c_cyc / cfg.f_sensor_hz <= d and e_loc <= allowance:
                    act = SensorAction(0, 0, 0.0, 0.0)
            act = shield.project(env, n, act, ALPHA_SHIELD)  # E-24: last step
            if reserved and act.target > 0:  # E-29 (R6'): the carrier does not change the energy estimate
                sub = reserved[n % len(reserved)] if cls == 0 else (act.subcarrier if act.subcarrier in free
                                                                    else free[0])
                act = SensorAction(act.target, sub, act.power_frac, act.bw_frac)
            acts.append(act)
        return acts


class M2Acting:
    """Fast-loop adapter of the pure M2 (arm X1: M2 + M4'): act(obs, state, explore) with the learner's attributes
    `directive` and `last_alphas` absent. Bound to one env."""

    def __init__(self, env):
        self.env, self.directive, self.policy = env, None, ResidualM2(2.0, 3.0, 2.0)
        self.rng = np.random.default_rng(0)

    def act(self, obs, state, explore: bool = False):
        return self.policy.act(self.env, obs, self.rng, residual=None, directive=self.directive)


# ------------------------------------------------------------------------------------------------ M3' network (E-26)
class ResidualActor(nn.Module):
    """Linear(obs, H)+ReLU6 -> GRU(H, H) -> Linear(H, 3), the last layer exactly zero at construction (weights and
    bias), so tanh(mu) = 0 and the deterministic policy is M2. `forward` returns tanh(mu); a 2-D input is one slot."""

    def __init__(self, obs_dim: int = 23, hidden: int = 128, init_std: float = 0.1):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU6())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_std = nn.Parameter(torch.full((3,), math.log(init_std)))  # A-74: exploration std 0.1 on mu

    def mu_seq(self, obs: torch.Tensor, h0=None):
        out, h = self.gru(self.trunk(obs), h0)
        return self.head(out), h

    def step(self, obs: torch.Tensor, h=None):
        mu, h = self.mu_seq(obs[:, None], h)
        return mu[:, 0], h

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:
            return torch.tanh(self.step(obs)[0])
        return torch.tanh(self.mu_seq(obs)[0])

    def _logp(self, mu: torch.Tensor, u: torch.Tensor):
        """Gaussian log-density of the pre-tanh sample u (the tanh Jacobian cancels in the PPO ratio) and entropy."""
        std = self.log_std.exp()
        logp = (-0.5 * ((u - mu) / std) ** 2 - self.log_std - 0.9189385).sum(-1)
        ent = (self.log_std + 1.4189385).sum().expand_as(logp)
        return logp, ent

    def evaluate_seq(self, obs, tgt, sub, u, h0=None):
        """Same signature as the F2 recurrent policy (tgt and sub are unused: M3' has no discrete head)."""
        mu, _ = self.mu_seq(obs, h0)
        return self._logp(mu, u)


# ------------------------------------------------------------------------------------------- M4'-Rule (E-30, A-78)
class RuleArbiterV2:
    """Deterministic arbiter: Directive v2 with gamma_Emg = gamma, the r highest subcarriers reserved, TTL. Latency 0."""

    def __init__(self, gamma: float, r: int, ttl_slots: int = 3):
        if not (1.0 <= float(gamma) <= GAMMA_MAX) or int(r) < 0 or int(ttl_slots) < 1:
            raise ValueError("need 1 <= gamma <= 2, r >= 0, ttl >= 1")
        self.gamma, self.r, self.ttl = float(gamma), int(r), int(ttl_slots)

    def decide(self, summary: dict) -> DirectiveV2:
        m = int(summary["n_subcarriers"])
        res = frozenset(range(m - min(self.r, m - 1), m))
        return DirectiveV2(self.gamma, res, self.ttl, "rule")


M4_RULE_GRID = tuple((g, r, ttl) for g in (1.25, 1.5, 2.0) for r in (0, 1) for ttl in (3, 5))  # A-78: 12 configurations


def rule_from_config(index: int) -> RuleArbiterV2:
    g, r, ttl = M4_RULE_GRID[index]
    return RuleArbiterV2(g, r, ttl)


# ------------------------------------------------------------------------------------------------ v2 runtime (E-14, O-29)
TIMEOUT_SLOTS_X2 = 2  # O-29


class ArbiterRuntimeV2:
    """Holds the submitted v2 directives. submit(decision, t_issue, latency_s, summary): effective at
    t_issue + ceil(latency / slot) for ttl slots; a latency above `timeout_slots` slots, an unparseable or an invalid
    answer is replaced by the fallback rule's directive (source fallback_rule), effective at t_issue + timeout (late)
    or t_issue + L (invalid). Until then the directive in force (or the default) stays."""

    def __init__(self, fallback_rule: RuleArbiterV2, slot_s: float = 1.0, timeout_slots: int = TIMEOUT_SLOTS_X2):
        self.rule, self.slot_s, self.timeout = fallback_rule, float(slot_s), int(timeout_slots)
        self.entries: list[tuple[int, DirectiveV2]] = []
        self.n_fallbacks = 0

    def _fallback(self, summary: dict, start: int) -> None:
        self.n_fallbacks += 1
        self.entries.append((start, replace(self.rule.decide(summary), source="fallback_rule")))

    def submit(self, decision, t_issue: int, latency_s: float, summary: dict) -> DirectiveV2 | None:
        lat = math.ceil(float(latency_s) / self.slot_s - 1e-12) if latency_s > 0 else 0
        if lat > self.timeout:
            self._fallback(summary, t_issue + self.timeout)
            return None
        if isinstance(decision, (str, bytes)):
            try:
                decision = json.loads(decision)
            except (ValueError, TypeError):
                decision = None
        d = validate_directive_v2(decision, SimpleNamespace(n_subcarriers=int(summary["n_subcarriers"])))
        if d is None:
            self._fallback(summary, t_issue + lat)
            return None
        self.entries.append((t_issue + lat, d))
        return d

    def directive_for_slot(self, t: int) -> DirectiveV2:
        for start, d in reversed(self.entries):
            if start <= t < start + d.ttl_slots:
                return d
        return DEFAULT_DIRECTIVE_V2

    def active_or_pending(self, t: int) -> bool:
        return self.directive_for_slot(t) is not DEFAULT_DIRECTIVE_V2 or any(s > t for s, _ in self.entries)


# ---------------------------------------------------------------------------------------- M4'-LocalLLM (E-30, A-79)
LOCAL_MODELS = ("Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
MAX_NEW_TOKENS = 64


def build_m4v2_prompt(summary: dict, stats, reference: DirectiveV2, ttl_hint: int = 3) -> str:
    """5-block prompt (19.6b (f)) for Directive v2. `stats` = (u_t, v_t, k_t) as `m4.TriggerStats`. Built from the
    summary and the trigger statistics only; no label, no seed, no forbidden word."""
    from uavmec.control.m4 import _by_class, _succ

    m = int(summary["n_subcarriers"])
    role = ("ROLE\nYou are the central arbiter of a UAV edge network and set hard limits for the next slots; classes: "
            "0 Emergency (weight 3), 1 Important (2), 2 Normal (1).")
    cons = ("CONSTRAINTS\n"
            f"gamma_emg: one number in [1.0, {GAMMA_MAX}] (energy pacing gain of Emergency tasks).\n"
            f"reserved_subcarriers: list of at most {m - 1} distinct integers in [0, {m - 1}], used by Emergency only.\n"
            f'ttl_slots: integer >= 1 (suggested {int(ttl_hint)}). source: "llm". No other field.')
    state = ("STATE\n"
             f"slot={summary['slot']} slots_left={summary['slots_left']} n_subcarriers={m}\n"
             f"last_slot_success {_succ(summary['last_slot_tasks_success_by_class'])}\n"
             f"cycle_success {_succ(summary['cycle_tasks_success_by_class'])}\n"
             f"uav_prev_load={[round(float(x), 1) for x in summary['uav_prev_arrivals']]} "
             f"uav_prev_missed={[round(float(x), 1) for x in summary['uav_prev_missed']]}\n"
             f"energy_frac {_by_class(summary['energy_frac_by_class'])}\n"
             f"u_t={float(stats.u):.4f} v_t={float(stats.v):.4f} k_t={int(stats.k)}\n"
             f"reference gamma_emg={reference.gamma_emg:g} reserved={sorted(reference.reserved_subcarriers)}")
    rules = ("RULES\n"
             "If k_t is high, raise gamma_emg.\n"
             "A larger gamma_emg lets Emergency tasks spend more energy now and leaves less for later slots.\n"
             "Reserving subcarriers protects Emergency transmissions but removes carriers from the other classes.\n"
             "If recent slots look normal, keep gamma_emg at 1.0.")
    out = ("OUTPUT\nAnswer with exactly one JSON object with the keys gamma_emg, reserved_subcarriers, ttl_slots, "
           "source. No explanation, no other text, no markdown.")
    return f"{role}\n{cons}\n{state}\n{rules}\n{out}"


class LocalLLMArbiter:
    """decide(summary, stats) -> (raw answer, latency_s) from a local client. takes_stats = True."""

    takes_stats = True

    def __init__(self, client, rule: RuleArbiterV2, ttl_hint: int = 3, reference: DirectiveV2 | None = None):
        self.client, self.rule, self.ttl_hint, self.reference = client, rule, int(ttl_hint), reference

    def decide(self, summary: dict, stats):
        ref = self.reference if self.reference is not None else self.rule.decide(summary)
        return self.client.complete(build_m4v2_prompt(summary, stats, ref, self.ttl_hint))


class MockLocalLLMClient:
    """Deterministic stand-in (pipeline and parity checks only, never evidence): returns the given answer, or invalid
    text with probability invalid_rate, after `latency_s` of simulated latency."""

    def __init__(self, latency_s: float = 0.5, answer: dict | None = None, invalid_rate: float = 0.0, seed: int = 0):
        self.latency, self.invalid_rate = float(latency_s), float(invalid_rate)
        self.answer = answer or {"gamma_emg": 1.5, "reserved_subcarriers": [], "ttl_slots": 3, "source": "llm"}
        self.rng = np.random.default_rng(seed)
        self.n_calls = 0

    def complete(self, prompt: str):
        self.n_calls += 1
        if self.rng.uniform() < self.invalid_rate:
            return "{not valid json", self.latency
        return json.dumps(self.answer), self.latency


class LocalQwenClient:
    """Qwen2.5-Instruct (3B or 7B), 4-bit (bitsandbytes NF4), run locally with transformers on a GPU (Colab). Greedy
    decoding, max_new_tokens = 64, no network at call time. Not importable on a machine without transformers: the
    import happens in __init__. complete(prompt) -> (text, latency_s); any failure returns ("", latency) and is logged,
    so the runtime falls back to the rule. `log` keeps one record per call (A-79)."""

    def __init__(self, model_name: str = LOCAL_MODELS[0], max_new_tokens: int = MAX_NEW_TOKENS, sync=None):
        if model_name not in LOCAL_MODELS:
            raise ValueError(f"model must be one of {LOCAL_MODELS}")
        import time

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._time = time
        self.model_name, self.max_new_tokens, self.log = model_name, int(max_new_tokens), []
        self.sync = sync  # optional callable (torch.cuda.synchronize): called before the clock starts and after generate
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=q, device_map="auto")
        self.model.eval()

    @torch.no_grad()
    def complete(self, prompt: str):
        sync = getattr(self, "sync", None) or (lambda: None)
        sync()
        t0 = self._time.perf_counter()
        try:
            msgs = [{"role": "user", "content": prompt}]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=False).to(self.model.device)
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
            sync()
            text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            err, n_in, n_out = None, int(ids.shape[1]), int(out.shape[1] - ids.shape[1])
        except Exception as e:  # noqa: BLE001  (OOM, CUDA error, template error): reported, runtime falls back
            text, err, n_in, n_out = "", type(e).__name__, 0, 0
        lat = self._time.perf_counter() - t0
        self.log.append({"inference_latency_ms": lat * 1000.0, "error": err, "tokens_in": n_in, "tokens_out": n_out})
        return text, lat


# ------------------------------------------------------------------------------------------------------- run loop
def run_m4v2_episodes(env, actor, seeds, trigger, arbiter, fallback: RuleArbiterV2,
                      timeout_slots: int = TIMEOUT_SLOTS_X2, W: int = 10):
    """One continuous run (19.6b (a)): `seeds` ascending, one runtime and one slot window for the whole run. `actor`
    has act(obs, state, explore) and a `directive` attribute (a learner of `pd_res` or `M2Acting`); `arbiter` is a
    RuleArbiterV2 (latency 0) or has takes_stats = True. Counts G-E4 per slot: estimated energy above the shield cap,
    reserved-carrier violations of the environment, gamma outside [1, gamma_max]."""
    from uavmec.control.arbiter import arbiter_summary
    from uavmec.control.m4 import SlotWindow, TriggerStats, check_run_seeds
    from uavmec.eval.metrics import summarize_prio

    check_run_seeds(seeds)
    cfg = env.cfg
    shield = hard_shield(cfg)
    rt = ArbiterRuntimeV2(fallback, timeout_slots=timeout_slots)
    win = SlotWindow(W)
    rows, slot_recs, t_abs = [], [], 0
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        state, hist, ood_win = info["state"], [], info.get("ood")  # label: window metric only
        n_trig = n_calls = viol = rviol = gviol = n_dir = 0
        fb0 = rt.n_fallbacks
        for t in range(cfg.n_slots):
            u_t = float(actor.uncertainty(state)) if hasattr(actor, "uncertainty") else float("nan")
            v_t, k_t, full = win.v, win.k, win.full
            summary = arbiter_summary(env, hist, 0.0)
            fired = trigger.fires(u_t, v_t, k_t, full, rt.active_or_pending(t_abs))
            if fired:
                if getattr(arbiter, "takes_stats", False):
                    raw, lat = arbiter.decide(summary, TriggerStats(0.0 if math.isnan(u_t) else u_t, v_t, k_t))
                    rt.submit(raw, t_abs, lat, summary)
                else:
                    rt.submit(arbiter.decide(summary), t_abs, 0.0, summary)
                n_calls += 1
                n_trig += 1
            d = rt.directive_for_slot(t_abs)
            n_dir += int(d is not DEFAULT_DIRECTIVE_V2)
            gviol += int(not 1.0 <= d.gamma_emg <= GAMMA_MAX)
            env.set_directive(d)
            actor.directive = d
            E, R = env.battery.copy(), remaining_slots(env)
            acts = actor.act(obs, state, explore=False)
            for i, a in enumerate(acts):
                viol += int(shield.estimate(env, i, a) > energy_cap(E[i], R, ALPHA_SHIELD, ALPHA_SHIELD) + 1e-12)
            obs, _r, _te, _tr, info = env.step(acts)
            state = info["state"]
            rv = int(info.get("reserved_violations", 0))
            rviol += rv
            hist.append(info["outcomes"])
            win.push(info["outcomes"])
            slot_recs.append({"seed": seed, "t": t, "t_abs": t_abs, "u": u_t, "v": v_t, "k": k_t, "full": full,
                              "fired": fired, "source": d.source, "gamma_emg": d.gamma_emg})
            t_abs += 1
        s = summarize_prio(hist, cfg.class_weights)
        we = [] if ood_win is None else [o for t in range(ood_win["start"], ood_win["start"] + ood_win["length"])
                                         for o in hist[t] if o.task_class == 0]
        rows.append({"seed": seed, "ws": s["weighted_success"], "success_E": s["success_E"],
                     "success_I": s["success_I"], "success_N": s["success_N"], "miss_E": s["miss_E"],
                     "n_E": s["n_E"], "violations": viol + rviol + gviol, "cap_violations": viol,
                     "reserved_violations": rviol, "gamma_violations": gviol, "n_directive_slots": n_dir,
                     "n_triggers": n_trig, "n_calls": n_calls, "n_fallbacks": rt.n_fallbacks - fb0,
                     "window_success_E": sum(o.success for o in we) / len(we) if we else float("nan"),
                     "window_n_E": len(we)})
    return rows, slot_recs
