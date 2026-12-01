"""PD-ES-MAPPO: energy shield E-11 and primal-dual shaping E-12 on env-v3.2e.

docs/extension_design.md Section 13 (design), docs/lin2025_spec.md Section 17 (registration and HUMAN decisions 17.5).
Variants (spec 17.3): es_fixed (shield with alpha = 1), es_adaptive (learned alpha), pd_es (learned alpha + primal-dual).
The shield uses only quantities a sensor can compute from its own observation (own task, own energy, time-to-go,
own gain from positions with the A-1/A-44 law, config constants); the dual variable and the shaped reward exist only
during training (design 13.4, observation parity).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from uavmec.agents.common import ACTION_DIM, decode_actions
from uavmec.agents.mappo import MAPPO
from uavmec.env.channel import channel_gain
from uavmec.env.energy import local_energy_required
from uavmec.env.types import SensorAction

ALPHA_MAX = 2.5  # E-11 (design 13.2)
VARIANTS = {"es_fixed": (False, False), "es_adaptive": (True, False), "pd_es": (True, True)}  # (adaptive, dual)


# ----------------------------------------------------------------------------------------------- E-11 shield
def remaining_slots(env) -> int:
    """R_t = H - t with t the 0-based index of the slot about to be played (design 13.1)."""
    return int(env.cfg.n_slots - env.t)


def energy_cap(E: float, R: int, alpha: float, alpha_max: float = ALPHA_MAX) -> float:
    """e_cap = min(E, alpha E / R), alpha clipped to [0, alpha_max] (E-11)."""
    a = min(max(float(alpha), 0.0), alpha_max)
    if E <= 0.0 or a == 0.0:
        return 0.0
    return min(float(E), a * float(E) / max(1, int(R)))


class EnergyShield:
    """E-11 projection of a proposed action onto the instantaneous energy cap (design 13.2)."""

    def __init__(self, cfg, alpha_max: float = ALPHA_MAX):
        self.cfg, self.alpha_max = cfg, alpha_max

    def _gain(self, env, i: int, k: int) -> float:
        """Own power gain to UAV k from positions (A-1, A-44); equals env.channel_gain[i, k]."""
        cfg = self.cfg
        g = channel_gain(np.asarray(env.sensor_pos)[i:i + 1], np.asarray(env.uav_pos), cfg.uav_height_m, cfg.beta0,
                         cfg.extra_link_loss_db)[0]
        return float(g[k])

    def _rate(self, g: float, p: float, f: float) -> float:
        cfg = self.cfg
        return f * cfg.subcarrier_bw_hz * math.log2(1.0 + g * p / cfg.noise_w) if p > 0 and f > 0 else 0.0

    def _ehat(self, C: float, g: float, p: float, f: float) -> float:
        if p <= 0.0:
            return 0.0
        r = self._rate(g, p, f)
        return p * (min(C / r, self.cfg.slot_s) if r > 0 else self.cfg.slot_s)  # A-11, A-18

    def estimate(self, env, i: int, action: SensorAction) -> float:
        """Interference-free energy estimate of the action (design 13.1); local: eL."""
        cfg, C = self.cfg, float(env.task_sizes[i])
        if action.target == 0:
            return float(local_energy_required(C, cfg.c_cyc, cfg.kappa, cfg.f_sensor_hz))
        p = action.power_frac * cfg.p_max_w
        return self._ehat(C, self._gain(env, i, action.target - 1), p, action.bw_frac)

    def _defer(self, env, i: int, action: SensorAction) -> SensorAction:
        if action.target > 0:
            return SensorAction(action.target, action.subcarrier, 0.0, 0.0)
        d = np.linalg.norm(np.asarray(env.uav_pos) - np.asarray(env.sensor_pos)[i][None, :], axis=1)
        return SensorAction(int(np.argmin(d)) + 1, 0, 0.0, 0.0)

    def project(self, env, i: int, action: SensorAction, alpha: float) -> SensorAction:
        """Keep, lower the power, or defer (zero energy) so that the estimate is <= e_cap (design 13.2)."""
        cfg = self.cfg
        cap = energy_cap(float(env.battery[i]), remaining_slots(env), alpha, self.alpha_max)
        if self.estimate(env, i, action) <= cap:
            return action
        if action.target == 0:
            return self._defer(env, i, action)
        C, f = float(env.task_sizes[i]), action.bw_frac
        g = self._gain(env, i, action.target - 1)
        lo, hi = 0.0, action.power_frac * cfg.p_max_w
        for _ in range(60):  # ehat increases with p (design 13.1): bisection for the largest feasible power
            mid = 0.5 * (lo + hi)
            if self._ehat(C, g, mid, f) <= cap:
                lo = mid
            else:
                hi = mid
        if lo <= 0.0 or self._rate(g, lo, f) < cfg.rate_req_bps or self._ehat(C, g, lo, f) > cap:
            return self._defer(env, i, action)
        return SensorAction(action.target, action.subcarrier, min(1.0, lo / cfg.p_max_w), f)


# ------------------------------------------------------------------------------------- E-12 primal-dual
class DualVariable:
    """lambda <- max(0, lambda + eta (observed - target)) (spec 17.5, option (a))."""

    def __init__(self, eta: float, lam0: float = 0.0):
        self.eta, self.value = float(eta), max(0.0, float(lam0))

    def update(self, observed: float, target: float) -> float:
        self.value = max(0.0, self.value + self.eta * (float(observed) - float(target)))
        return self.value


def overspend(e: float, ebar: float, budget: float, H: int) -> float:
    """max(0, (e - ebar) / (E_budget / H)) (design 13.3)."""
    return max(0.0, (float(e) - float(ebar)) / (float(budget) / H))


def shaped_reward(r_env: float, e: float, ebar: float, budget: float, H: int, lam: float, beta: float,
                  depleted_early: bool) -> float:
    """r_tilde = r_env - lambda * overspend - beta_deplete * 1[depleted before the last slot] (training only)."""
    return float(r_env) - float(lam) * overspend(e, ebar, budget, H) - float(beta) * float(bool(depleted_early))


def actor_input_dim(env) -> int:
    """Observation parity: the actor input is exactly the env-v3.2e local observation."""
    return int(env.obs_dim)


def actor_observation(env, obs):
    """Observation parity: the env observation is passed unchanged (no lambda, no extra features)."""
    return obs


# ------------------------------------------------------------------------------------------- the learner
class PDESMAPPO(MAPPO):
    """MAPPO with the E-11 shield (all variants) and E-12 shaping (pd_es only). See module docstring.

    The PPO log-probability is computed on the actor's proposal; the shield is treated as part of the environment
    (spec 17.5). The learner must be bound to the env it acts in (`bind_env`), because the shield reads the sensor's
    own quantities from it.
    """

    name = "PDESMAPPO"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.adaptive, self.dual = VARIANTS[variant]
        self.n_cont = 3 if self.adaptive else 2
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed)
        self.alpha_max = float(cfg["alpha_max"])
        self.delta, self.beta = float(cfg["delta"]), float(cfg["beta_deplete"])
        self._dual = DualVariable(cfg["eta_lambda"], cfg["lambda0"])
        self.n_dual_updates, self.last_g_bar = 0, float("nan")
        self.env = None
        self.shield = None
        self.last_alphas = np.ones(n_agents)
        self._slot = None
        self._cycle_over: list[float] = []

    @property
    def lam(self) -> float:
        return self._dual.value

    @lam.setter
    def lam(self, v: float) -> None:
        self._dual.value = max(0.0, float(v))

    def bind_env(self, env) -> None:
        self.env = env
        self.shield = EnergyShield(env.cfg, self.alpha_max)

    @torch.no_grad()
    def act(self, obs, state, explore: bool):
        if self.env is None:
            raise RuntimeError("PDESMAPPO.act needs bind_env(env) first")
        o = torch.as_tensor(np.stack(actor_observation(self.env, obs)), dtype=torch.float32)
        tgt, sub, u = [], [], []
        for i, actor in enumerate(self.actors):
            tl, sl, mu = actor.dist(o[i])
            sl = self._mask_sub_logits(i, sl)
            if explore:
                t = torch.multinomial(tl.exp(), 1, generator=self.gen)[0]
                s = torch.multinomial(sl.exp(), 1, generator=self.gen)[0]
                c = mu + actor.log_std.exp() * torch.randn(self.n_cont, generator=self.gen)
            else:
                t, s, c = tl.argmax(), sl.argmax(), mu
            tgt.append(t), sub.append(s), u.append(c)
        tgt, sub, u = torch.stack(tgt), torch.stack(sub), torch.stack(u)
        logp = torch.stack([a.evaluate(o[i], tgt[i], sub[i], u[i])[0] for i, a in enumerate(self.actors)])
        raw = np.zeros((self.n, ACTION_DIM(self.k, self.m)), dtype=np.float32)
        raw[np.arange(self.n), tgt.numpy()] = 1.0
        raw[np.arange(self.n), self.k + 1 + sub.numpy()] = 1.0
        sig = torch.sigmoid(u).numpy()
        raw[:, -2:] = sig[:, :2]
        alphas = self.alpha_max * sig[:, 2] if self.adaptive else np.ones(self.n)
        proposals = decode_actions(raw, self.k, self.m, self.fos)
        acts = [self.shield.project(self.env, i, a, alphas[i]) for i, a in enumerate(proposals)]
        self.last_alphas = np.asarray(alphas, dtype=float)
        self._slot = {"E": np.asarray(self.env.battery, float).copy(), "R": remaining_slots(self.env)}
        self._pending = {"obs": o.numpy(), "tgt": tgt.numpy(), "sub": sub.numpy(), "u": u.numpy(),
                         "logp": logp.numpy()}
        return acts

    def _mask_sub_logits(self, i: int, sl):
        """Hook for execution-time subcarrier masks (env-v3.3 fast loop); identity here."""
        return sl

    def observe(self, obs, state, rewards, next_obs, next_state, done: bool) -> None:
        assert self._pending is not None and self._slot is not None, "observe() called before act()"
        stored = np.asarray(rewards, dtype=float)
        if self.dual:
            cfg = self.env.cfg
            budget, H = cfg.sensor_energy_budget_j, cfg.n_slots
            E, R = self._slot["E"], self._slot["R"]
            after = np.asarray(self.env.battery, float)
            spent, ebar = E - after, E / R
            depleted = (after <= 0.0) & (R > 1)
            over = [overspend(spent[i], ebar[i], budget, H) for i in range(self.n)]
            self._cycle_over.extend(over)
            stored = np.array([shaped_reward(stored[i], spent[i], ebar[i], budget, H, self.lam, self.beta,
                                             bool(depleted[i])) for i in range(self.n)])
            if done:  # one dual step per cycle (spec 17.5): g_bar = mean over sensors and slots
                self.last_g_bar = float(np.mean(self._cycle_over)) if self._cycle_over else 0.0
                self._dual.update(self.last_g_bar, self.delta)
                self.n_dual_updates += 1
                self._cycle_over = []
        self._slot = None
        super().observe(obs, state, stored, next_obs, next_state, done)

    def state_dict(self) -> dict:
        d = super().state_dict()
        d.update(variant=self.variant, lam=self.lam, n_dual_updates=self.n_dual_updates,
                 last_g_bar=self.last_g_bar, cycle_over=list(self._cycle_over))
        return d

    def load_state_dict(self, d: dict) -> None:
        if d.get("variant", self.variant) != self.variant:
            raise ValueError(f"checkpoint variant {d.get('variant')!r} != {self.variant!r}")
        super().load_state_dict(d)
        self.lam = d["lam"]
        self.n_dual_updates, self.last_g_bar = d["n_dual_updates"], d["last_g_bar"]
        self._cycle_over = list(d.get("cycle_over", []))
