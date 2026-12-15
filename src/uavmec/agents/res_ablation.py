"""Ablation of M3' (PD-Res-MAPPO): which part of the residual policy produces its gain (spec 20; design 16, E-23..E-27).

Options (all default to M3', which is then reproduced bit for bit):
  bounded  True: a = tanh(u) clipped to [-1, 1] (M3'). False: a = u (unbounded residual, variant (a)).
  shield   True: the E-24 hard shield is the last step (M3'). False: it is skipped (variant (b)); M2's own allowance
           tests (e_off <= allowance, e_loc <= allowance, e <= battery) stay, they are part of M2.
  active   3 booleans (m, k, b). A False component is held at 0 (its parameter stays at M2's value) (variant (c)).

Guards of the unbounded policy (only what is needed for a valid, finite number; each is listed on purpose):
  G1  a non-finite component of a is replaced by 0 (as in ResidualM2);
  G2  |a| <= U_ABS = 1e6 (so margin, exponent and load weight stay finite; far outside any realistic residual);
  G3  the pacing exponent DELTA_K * a_k is clipped to [-EXP_MAX, EXP_MAX], EXP_MAX = 30, so exp() is finite and
      allowance = factor * e / left never becomes inf * 0;
  G4  the margin keeps its floor: m_eff = max(M_MIN, m + DELTA_M * a_m) (also in M3').
The load weight w = 1 + DELTA_B * a_b has no guard: a negative or zero w is a finite number; the load terms then
change sign or vanish, which is the point of dropping the bound. Bounded mode is `ResidualM2` exactly.
Counters (diagnostics, never change an action): `n_actions`, `n_shield_changed` (shield on: actions it changed),
`n_above_cap` (shield off: actions whose energy estimate exceeds the cap min(E, alpha_S E / R)).

How a masked component enters the PPO log-probability (training with `active`): the executed action depends only on the
active components of u, so the log-probability of the executed action is the Gaussian log-density summed over the active
components only, and the entropy bonus is summed over the active components only (`ResAblationActor._logp`). The masked
components are still sampled (the random-number stream is the same as M3's) but are ignored by the policy, so they carry
no information about the advantage; putting them in the ratio would add pure-noise factors to the importance ratio and
give the masked head rows and their log_std entropy gradients that do not correspond to any action. Their head rows
get exactly zero gradient and stay at their zero initialisation. At evaluation of an already trained M3' checkpoint the
same mask is applied inside the policy (`ResidualM2Ablation.act`), so the trained network is unchanged and only the
action is.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uavmec.agents.pd_es import actor_observation, remaining_slots
from uavmec.agents.pd_res import PDResMAPPO
from uavmec.agents.residual_m2 import (
    ALPHA_SHIELD,
    DELTA_B,
    DELTA_K,
    DELTA_M,
    M_MIN,
    ResidualActor,
    ResidualM2,
    _clean_residual,
    _gamma_of,
    hard_shield,
    shield_cap,
)
from uavmec.baselines.policies import _alone_rate, _class_of, _n_sub, _own_gain
from uavmec.env.energy import local_energy_required
from uavmec.env.types import SensorAction

U_ABS = 1.0e6  # G2
EXP_MAX = 30.0  # G3

# name -> (bounded, shield, active)
VARIANTS = {
    "m3": (True, True, (True, True, True)),
    "unbounded": (False, True, (True, True, True)),
    "no_shield": (True, False, (True, True, True)),
    "unbounded_no_shield": (False, False, (True, True, True)),  # the shield can only bind when a is unbounded
    "fix_m": (True, True, (False, True, True)),
    "fix_k": (True, True, (True, False, True)),
    "fix_b": (True, True, (True, True, False)),
    "only_m": (True, True, (True, False, False)),
    "only_k": (True, True, (False, True, False)),
    "only_b": (True, True, (False, False, True)),
}


def variant_options(name: str) -> dict:
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; choose from {tuple(VARIANTS)}")
    b, s, a = VARIANTS[name]
    return {"bounded": b, "shield": s, "active": list(a)}


def _active(active) -> np.ndarray:
    a = np.asarray(active, dtype=bool).reshape(-1)
    if a.shape != (3,):
        raise ValueError("active must have 3 booleans (m, k, b)")
    return a


def _clean_unbounded(residual, n: int) -> np.ndarray:
    """(N, 3) residual without the [-1, 1] bound: None -> zeros; non-finite -> 0 (G1); |a| <= U_ABS (G2)."""
    if residual is None:
        return np.zeros((n, 3))
    a = np.asarray(residual, dtype=float).reshape(n, 3)
    return np.clip(np.where(np.isfinite(a), a, 0.0), -U_ABS, U_ABS)


# --------------------------------------------------------------------------------------------------------- policy
class ResidualM2Ablation(ResidualM2):
    """ResidualM2 with options (module docstring). act(env, obs, rng, residual=None, directive=None)."""

    def __init__(self, margin: float = 2.0, pacing: float = 3.0, s: float = 2.0, bounded: bool = True,
                 shield: bool = True, active=(True, True, True)):
        super().__init__(margin, pacing, s)
        self.bounded, self.use_shield, self.active = bool(bounded), bool(shield), _active(active)
        tag = ("" if self.bounded else ",unbounded") + ("" if self.use_shield else ",no_shield") + (
            "" if self.active.all() else ",active=" + "".join("1" if x else "0" for x in self.active))
        self.n_actions = self.n_shield_changed = self.n_above_cap = 0  # diagnostics only, never read by act
        self.name = f"ResidualM2Ablation(m={self.margin:g},k={self.pacing:g},s={self.s:g}{tag})"

    def act(self, env, obs, rng, residual=None, directive=None):
        cfg, m_sub = env.cfg, _n_sub(env)
        if cfg.uav_compute_hz is None or cfg.sensor_energy_budget_j is None:
            raise ValueError("ResidualM2Ablation needs env-v3.2e or v3.3 (uav_compute_hz and sensor_energy_budget_j)")
        n_s = len(obs)
        res = _clean_residual(residual, n_s) if self.bounded else _clean_unbounded(residual, n_s)
        res = np.where(self.active[None, :], res, 0.0)  # (c): a masked component is exactly 0
        gamma = _gamma_of(directive)
        reserved = sorted(x for x in directive.reserved_subcarriers if 0 <= int(x) < m_sub) if directive is not None else []
        reserved = reserved[:m_sub - 1]
        free = [s for s in range(m_sub) if s not in reserved]
        shield = hard_shield(cfg)
        left = max(1, cfg.n_slots - env.t)
        acts = []
        for n in range(n_s):
            c, d, e_n = float(env.task_sizes[n]), float(env.task_deadlines[n]), float(env.battery[n])
            cls = _class_of(env, n)
            m_eff = max(M_MIN, self.margin + DELTA_M * res[n, 0])  # G4
            factor = self._factor(env, n)
            if cls == 0:
                factor = factor * gamma
            expo = DELTA_K * res[n, 1]
            if not self.bounded:
                expo = min(max(expo, -EXP_MAX), EXP_MAX)  # G3
            factor = factor * float(np.exp(expo))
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
            self.n_actions += 1
            if self.use_shield:  # (b): skipped when shield = False
                proj = shield.project(env, n, act, ALPHA_SHIELD)
                self.n_shield_changed += int(proj != act)  # counter: actions the shield changed
                act = proj
            else:  # counter: actions above the cap that go through
                self.n_above_cap += int(shield.estimate(env, n, act) > shield_cap(env, n) + 1e-12)
            if reserved and act.target > 0:
                sub = reserved[n % len(reserved)] if cls == 0 else (act.subcarrier if act.subcarrier in free
                                                                    else free[0])
                act = SensorAction(act.target, sub, act.power_frac, act.bw_frac)
            acts.append(act)
        return acts


# ---------------------------------------------------------------------------------------------------------- actor
class ResAblationActor(ResidualActor):
    """ResidualActor with the option `bounded` (forward = mu if False) and the component mask in the log-density."""

    def __init__(self, obs_dim: int = 23, hidden: int = 128, init_std: float = 0.1, bounded: bool = True,
                 active=(True, True, True)):
        super().__init__(obs_dim, hidden, init_std)
        self.bounded = bool(bounded)
        self.register_buffer("active", torch.as_tensor(_active(active), dtype=torch.float32), persistent=False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mu = self.step(obs)[0] if obs.dim() == 2 else self.mu_seq(obs)[0]
        return torch.tanh(mu) if self.bounded else mu

    def _logp(self, mu: torch.Tensor, u: torch.Tensor):
        """Gaussian log-density and entropy summed over the active components only (module docstring)."""
        std = self.log_std.exp()
        a = self.active
        logp = ((-0.5 * ((u - mu) / std) ** 2 - self.log_std - 0.9189385) * a).sum(-1)
        ent = ((self.log_std + 1.4189385) * a).sum().expand_as(logp)
        return logp, ent


# --------------------------------------------------------------------------------------------------------- learner
class PDResAblation(PDResMAPPO):
    """PDResMAPPO with the options of the module docstring, read from the config section (keys `bounded`, `shield`,
    `active`; absent = M3'). With all defaults it equals PDResMAPPO bit for bit."""

    name = "PDResAblation"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int):
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed)
        self.options = {"bounded": bool(cfg.get("bounded", True)), "shield": bool(cfg.get("shield", True)),
                        "active": [bool(x) for x in cfg.get("active", [True, True, True])]}
        act = _active(self.options["active"])
        if not act.any():
            raise ValueError("a learner needs at least one active residual component")
        with torch.random.fork_rng():  # same seed and construction order as PDResMAPPO: same initial weights
            torch.manual_seed(seed)
            self.actors = nn.ModuleList(
                ResAblationActor(obs_dim, int(cfg["actor_hidden"]), float(cfg.get("init_std", 0.1)),
                                 self.options["bounded"], act) for _ in range(n_agents))
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg["actor_lr"])
        self.policy = ResidualM2Ablation(float(cfg.get("m", 2.0)), float(cfg.get("k", 3.0)), float(cfg.get("s", 2.0)),
                                         self.options["bounded"], self.options["shield"], act)

    def set_active(self, active) -> None:
        """Mask a component of an already built (e.g. loaded M3') learner at evaluation: policy and log-density."""
        act = _active(active)
        self.options["active"] = [bool(x) for x in act]
        self.policy.active = act
        for a in self.actors:
            a.active.copy_(torch.as_tensor(act, dtype=torch.float32))

    @torch.no_grad()
    def act(self, obs, state, explore: bool):
        t = self._slot_index()
        prev = self._previous(self.HA, t)
        o = torch.as_tensor(np.stack(actor_observation(self.env, obs)), dtype=torch.float32)
        us, lps, hs = [], [], []
        for i, actor in enumerate(self.actors):
            mu, h = actor.step(o[i][None], None if prev is None else prev[i])
            mu = mu[0]
            u = mu + actor.log_std.exp() * torch.randn(3, generator=self.gen) if explore else mu
            lps.append(actor._logp(mu, u)[0])
            us.append(u), hs.append(h)
        self.HA[t] = hs
        u, logp = torch.stack(us), torch.stack(lps)
        a = (torch.tanh(u) if self.options["bounded"] else u).numpy().astype(np.float64)
        self.last_residual = np.where(self.policy.active[None, :], a, 0.0)  # effective (masked) residual
        acts = self.policy.act(self.env, obs, self.rng, residual=a, directive=self.directive)
        self._slot = {"E": np.asarray(self.env.battery, float).copy(), "R": remaining_slots(self.env)}
        zeros = np.zeros(self.n, dtype=np.int64)
        self._pending = {"obs": o.numpy(), "tgt": zeros, "sub": zeros, "u": u.numpy(), "logp": logp.numpy()}
        return acts

    def state_dict(self) -> dict:
        d = super().state_dict()
        d["ablation"] = dict(self.options)
        return d

    def load_state_dict(self, d: dict) -> None:
        """Accepts an M3' checkpoint (no `ablation` key: options must then be the M3' ones except `active`, which may
        mask it) and an ablation checkpoint (`bounded` and `shield` must match; `active` may differ)."""
        src = d.get("ablation", {"bounded": True, "shield": True})
        for key in ("bounded", "shield"):
            if bool(src[key]) != self.options[key]:
                raise ValueError(f"checkpoint was trained with {key}={src[key]}, learner has {self.options[key]}")
        super().load_state_dict({k: v for k, v in d.items() if k != "ablation"})

