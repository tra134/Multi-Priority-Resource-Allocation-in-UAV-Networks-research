"""M3' = PD-Res-MAPPO (spec 20, design 16.4, E-25 to E-27; A-73 to A-75).

Per sensor a recurrent actor `ResidualActor` (input exactly obs_i, 23 features) outputs mu in R^3; the residual is
a = tanh(u), u = mu + std * eps while exploring and u = mu at evaluation. The environment action is
`ResidualM2.act(env, obs, residual=a, directive=self.directive)` (M2 with the residual, then the alpha_S = 6.0 shield).
The last layer starts at zero, so the deterministic policy at step 0 is M2.

Everything else is the F2 recurrent fast loop unchanged: GRU critic over s_0..s_10, 5 recurrent ensemble heads, PPO on
whole episodes (A-57), GAE, and the E-12(a) dual shaping of PDESMAPPO (one shared lambda, D2-frozen constants). The PPO
log-probability is the Gaussian density of u (the tanh Jacobian cancels in the ratio). The shield and M2 are part of the
environment from the learner's point of view (as 17.5).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uavmec.agents.pd_es import actor_observation, remaining_slots
from uavmec.agents.recurrent import FastLoopGRU
from uavmec.agents.residual_m2 import ResidualActor, ResidualM2


class PDResMAPPO(FastLoopGRU):
    name = "PDResMAPPO"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int):
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed)  # GRU critic, heads, PD-ES state
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actors = nn.ModuleList(ResidualActor(obs_dim, int(cfg["actor_hidden"]), float(cfg.get("init_std", 0.1)))
                                        for _ in range(n_agents))
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg["actor_lr"])
        self.policy = ResidualM2(float(cfg.get("m", 2.0)), float(cfg.get("k", 3.0)), float(cfg.get("s", 2.0)))
        self.rng = np.random.default_rng(0)  # M2 does not use it
        self.last_residual = np.zeros((n_agents, 3))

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
        a = torch.tanh(u).numpy().astype(np.float64)
        self.last_residual = a
        acts = self.policy.act(self.env, obs, self.rng, residual=a, directive=self.directive)
        self._slot = {"E": np.asarray(self.env.battery, float).copy(), "R": remaining_slots(self.env)}
        zeros = np.zeros(self.n, dtype=np.int64)
        self._pending = {"obs": o.numpy(), "tgt": zeros, "sub": zeros, "u": u.numpy(), "logp": logp.numpy()}
        return acts

    def state_dict(self) -> dict:
        d = super().state_dict()
        d["arch"] = "res_gru"
        return d

    def load_state_dict(self, d: dict) -> None:
        if d.get("arch") != "res_gru":
            raise ValueError("not a PDResMAPPO checkpoint")
        super().load_state_dict({**d, "arch": "gru"})
