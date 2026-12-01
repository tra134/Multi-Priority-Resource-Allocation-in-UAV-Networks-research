"""Fast loop of env-v3.3 (spec 18.8, design 14.3, 14.5): PD-ES-MAPPO (variant pd_es) with

- execution-time directive enforcement: the slow-loop Directive (attribute `directive`, None = default) masks the
  subcarrier logits of reserved carriers for non-Emergency sensors and is applied by PrioShield (alpha caps,
  reservation guard);
- an ensemble of value heads used ONLY for the slow-loop trigger: u_t = std_m V_m(s_t). The heads are regressed on
  the critic's GAE returns with Bernoulli bootstrap masks at every PPO update, with their own initialisation,
  optimiser and RNG, so the actor, the critic and lambda learn exactly as in PDESMAPPO(pd_es).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uavmec.agents.mappo import _mlp
from uavmec.agents.pd_es import PDESMAPPO


class _DirectedShield:
    """Adapter: the PDESMAPPO shield interface project(env, i, action, alpha) with the learner's directive."""

    def __init__(self, learner, cfg, alpha_max):
        from uavmec.control.arbiter import PrioShield

        self.learner, self.inner = learner, PrioShield(cfg, alpha_max)

    def estimate(self, env, i, action):
        return self.inner.estimate(env, i, action)

    def project(self, env, i, action, alpha):
        return self.inner.project(env, i, action, alpha, self.learner.directive)


class FastLoopMAPPO(PDESMAPPO):
    name = "FastLoopMAPPO"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int):
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed, variant="pd_es")
        self.directive = None
        self.n_ens, self.mask_p = int(cfg["n_ensemble"]), float(cfg["ensemble_mask_p"])
        with torch.random.fork_rng():
            torch.manual_seed(int(seed) * 7919 + 17)
            self.ensemble = nn.ModuleList(_mlp(state_dim, cfg["critic_hidden"], 1) for _ in range(self.n_ens))
        self.ens_opt = torch.optim.Adam(self.ensemble.parameters(), lr=cfg["critic_lr"])
        self.ens_gen = torch.Generator().manual_seed(int(seed) * 7919 + 18)

    def bind_env(self, env) -> None:
        super().bind_env(env)
        self.shield = _DirectedShield(self, env.cfg, self.alpha_max)

    def _mask_sub_logits(self, i: int, sl):
        d = self.directive
        if d is None or not d.reserved_subcarriers or int(self.env.task_classes[i]) == 0:
            return sl
        sl = sl.clone()
        sl[sorted(d.reserved_subcarriers)] = -float("inf")
        return sl

    @torch.no_grad()
    def uncertainty(self, state) -> float:
        s = torch.as_tensor(np.asarray(state, np.float32))[None]
        v = torch.stack([h(s)[0, 0] for h in self.ensemble])
        return float(v.std(unbiased=False))

    @torch.no_grad()
    def _returns(self):
        c = self.cfg
        f = lambda key: torch.as_tensor(np.stack([s[key] for s in self.rollout]), dtype=torch.float32)
        state, nxt, rew, done = f("state"), f("next_state"), f("reward"), f("done")
        v, nv = self.critic(state)[:, 0], self.critic(nxt)[:, 0]
        delta, adv, last = rew + c["gamma"] * nv - v, torch.zeros_like(rew), 0.0
        for t in reversed(range(len(rew))):  # the same GAE as MAPPO.update
            last = delta[t] + c["gamma"] * c["gae_lambda"] * (1 - done[t]) * last
            adv[t] = last
        return state, adv + v

    def update(self) -> dict[str, float]:
        if self.episodes_in_rollout < self.cfg["rollout_episodes"]:
            return {}
        state, ret = self._returns()  # before the PPO step changes the critic
        stats = super().update()
        c, tot, n_mb = self.cfg, 0.0, 0
        for _ in range(c["epochs"]):
            perm = torch.randperm(len(ret), generator=self.ens_gen)
            for idx in perm.split(c["minibatch"]):
                mask = (torch.rand(self.n_ens, len(idx), generator=self.ens_gen) < self.mask_p).float()
                loss = 0.0
                for m, h in enumerate(self.ensemble):
                    err = (h(state[idx])[:, 0] - ret[idx]) ** 2
                    loss = loss + (mask[m] * err).sum() / mask[m].sum().clamp(min=1.0)
                self.ens_opt.zero_grad()
                loss.backward()
                self.ens_opt.step()
                tot += float(loss) / self.n_ens
                n_mb += 1
        return {**stats, "ensemble_loss": tot / max(1, n_mb)}

    def state_dict(self) -> dict:
        d = super().state_dict()
        d.update(ensemble=self.ensemble.state_dict(), ens_opt=self.ens_opt.state_dict(),
                 ens_gen=self.ens_gen.get_state())
        return d

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.ensemble.load_state_dict(d["ensemble"])
        self.ens_opt.load_state_dict(d["ens_opt"])
        self.ens_gen.set_state(d["ens_gen"])
