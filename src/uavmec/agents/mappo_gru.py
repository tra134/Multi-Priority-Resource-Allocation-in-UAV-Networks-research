"""MAPPOGRU: the MAPPO baseline with the recurrent networks and sequence PPO of M3' (PD-Res-MAPPO).

It exists so that a comparison with M3' is not confounded by network size or update scheme. It is MAPPO (mappo.py) with
the actor and critic shapes of recurrent.py (A-56) and PPO on whole-episode sequences (A-57).

Same as MAPPO (mappo.py): observation (the env observation obs_i, 23 features, unchanged), action heads (target K+1,
subcarrier M, two sigmoid-Gaussian heads power_frac and bw_frac, state-independent log_std), log-prob and entropy,
FOS masking of local computing, reward = mean over sensors of the env reward, GAE with the time-limit bootstrap,
checkpoint content, A-23 hyperparameters (configs/train_lin2025.yaml section `mappo`).

Same as FastLoopGRU (recurrent.py), through the reused `_RecurrentPolicy` / `_RecurrentValue`: actor
Linear(23,128)+ReLU6 -> GRU(128->128) -> Linear(128,K+1+M+2); critic Linear(86,64)+ReLU6 -> GRU(64->32) -> Linear(32,1);
h0 = 0; one rollout of 32 episodes x 10 slots, the minibatch is minibatch // H = 32 whole episodes, 10 epochs, no
gradient clipping; the critic runs over s_0..s_10 so V(s_10) uses the hidden state after s_9.

Different from MAPPO: GRU actor and critic instead of MLPs; the update uses whole-episode sequences (320 slot samples
= 32 episodes per minibatch, shuffled by episode) instead of shuffled single slots; the learner must be bound to its
env (`bind_env`, the factory does it) so that the hidden state is reset when env.t == 0; the hidden state is not part
of the checkpoint (checkpoints are written on episode boundaries).

Different from FastLoopGRU / PDResMAPPO: no energy shield (the action is passed to the env as sampled), no E-12
Lagrangian / dual shaping (the reward is the plain env reward), no third (alpha) head (2 continuous heads, not 3), no
5-head ensemble and no uncertainty(), no directive masking of the subcarrier logits, no M2 prior or residual (the
policy is learned from scratch, PyTorch default initialisation, not the zero last layer of ResidualActor), no slow loop.
The generator and optimiser seeding are those of MAPPO (seed), not seed * 7919 + 17 / 18 (no heads here).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uavmec.agents.common import ACTION_DIM, decode_actions
from uavmec.agents.mappo import MAPPO
from uavmec.agents.recurrent import _RecurrentPolicy, _RecurrentValue


class MAPPOGRU(MAPPO):
    """Recurrent MAPPO baseline (module docstring). Bind to the env it acts in (the factory does)."""

    name = "MAPPOGRU"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int):
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed)  # MLP nets built here are replaced
        ch = cfg["critic_hidden"]
        if len(ch) != 2:
            raise ValueError("critic_hidden must be [trunk, gru] for the recurrent critic (A-56)")
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actors = nn.ModuleList(
                _RecurrentPolicy(obs_dim, K, M, int(cfg["actor_hidden"]), fos, 2) for _ in range(n_agents))
            self.critic = _RecurrentValue(state_dim, int(ch[0]), int(ch[1]))
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])
        self.env = None
        self._h: list | None = None  # actor hidden state per agent, (1, 1, H) each

    def bind_env(self, env) -> None:
        self.env = env
        self._h = None

    # ----------------------------------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs, state, explore: bool):
        if self.env is None:
            raise RuntimeError("MAPPOGRU needs bind_env(env) first")
        if int(self.env.t) == 0:  # a new episode (also after an evaluation episode cut short): zero hidden state
            self._h = None
        o = torch.as_tensor(np.stack(obs), dtype=torch.float32)
        tgt, sub, u, logp, hs = [], [], [], [], []
        for i, actor in enumerate(self.actors):
            out, h = actor.step(o[i][None], None if self._h is None else self._h[i])
            tl, sl, mu = actor.dist_out(out[0])
            if explore:
                ti = torch.multinomial(tl.exp(), 1, generator=self.gen)[0]
                si = torch.multinomial(sl.exp(), 1, generator=self.gen)[0]
                c = mu + actor.log_std.exp() * torch.randn(2, generator=self.gen)
            else:
                ti, si, c = tl.argmax(), sl.argmax(), mu
            logp.append(actor.evaluate_out(tl, sl, mu, ti, si, c)[0])
            tgt.append(ti), sub.append(si), u.append(c), hs.append(h)
        self._h = hs
        tgt, sub, u, logp = torch.stack(tgt), torch.stack(sub), torch.stack(u), torch.stack(logp)
        raw = np.zeros((self.n, ACTION_DIM(self.k, self.m)), dtype=np.float32)
        raw[np.arange(self.n), tgt.numpy()] = 1.0
        raw[np.arange(self.n), self.k + 1 + sub.numpy()] = 1.0
        raw[:, -2:] = torch.sigmoid(u).numpy()
        self._pending = {"obs": o.numpy(), "tgt": tgt.numpy(), "sub": sub.numpy(), "u": u.numpy(),
                         "logp": logp.numpy()}
        return decode_actions(raw, self.k, self.m, self.fos)

    # --------------------------------------------------------------------------------------- learning
    def _sequences(self) -> dict:
        """The rollout as whole-episode tensors (E, H, ...); H is read from the `done` flags."""
        if not self.rollout:
            raise RuntimeError("empty rollout")
        H = next(i for i, s in enumerate(self.rollout) if s["done"]) + 1
        if len(self.rollout) % H:
            raise RuntimeError("the rollout must hold whole episodes of H slots")
        E = len(self.rollout) // H

        def f(key, dt=torch.float32):
            x = torch.as_tensor(np.stack([s[key] for s in self.rollout]), dtype=dt)
            return x.reshape(E, H, *x.shape[1:])

        q = {k: f(k) for k in ("obs", "state", "next_state", "u", "logp", "reward", "done")}
        q.update(tgt=f("tgt", torch.int64), sub=f("sub", torch.int64))
        assert torch.equal(q["next_state"][:, :-1], q["state"][:, 1:]), "next_state of slot t is the state of t + 1"
        assert bool(q["done"][:, -1].all()) and not bool(q["done"][:, :-1].any()), "one episode = H slots"
        q["next_state_last"] = q["next_state"][:, -1]
        return q

    @torch.no_grad()
    def _gae(self, q: dict):
        """GAE as MAPPO.update, with the critic run over s_0..s_H (V(s_H) uses the hidden state after s_{H-1})."""
        c = self.cfg
        full = torch.cat([q["state"], q["next_state_last"][:, None]], dim=1)
        v_all, _ = self.critic.forward_seq(full, None)
        v, nv = v_all[:, :-1], v_all[:, 1:]
        rew, done = q["reward"], q["done"]
        delta, adv, last = rew + c["gamma"] * nv - v, torch.zeros_like(rew), torch.zeros(rew.shape[0])
        for t in reversed(range(rew.shape[1])):
            last = delta[:, t] + c["gamma"] * c["gae_lambda"] * (1 - done[:, t]) * last
            adv[:, t] = last
        return adv, adv + v

    def update(self) -> dict[str, float]:
        c = self.cfg
        if self.episodes_in_rollout < c["rollout_episodes"]:
            return {}
        q = self._sequences()
        E, H = q["reward"].shape
        adv, ret = self._gae(q)  # before the PPO step changes the critic
        advn = (adv - adv.mean()) / (adv.std() + 1e-8) if adv.numel() > 1 else adv
        mb = max(1, int(c["minibatch"]) // H)  # A-57: 320 slot samples = 32 whole episodes
        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        n_mb = 0
        for _ in range(c["epochs"]):
            perm = torch.randperm(E, generator=self.gen)
            for idx in perm.split(mb):
                a_loss, ent = 0.0, 0.0
                for i, actor in enumerate(self.actors):
                    lp, e = actor.evaluate_seq(q["obs"][idx, :, i], q["tgt"][idx, :, i], q["sub"][idx, :, i],
                                               q["u"][idx, :, i])
                    ratio = (lp - q["logp"][idx, :, i]).exp()
                    surr = torch.min(ratio * advn[idx], ratio.clamp(1 - c["clip"], 1 + c["clip"]) * advn[idx])
                    a_loss = a_loss - surr.mean() - c["ent_coef"] * e.mean()
                    ent = ent + e.mean().item()
                self.actor_opt.zero_grad()
                (a_loss / self.n).backward()
                self.actor_opt.step()
                cl = ((self.critic.forward_seq(q["state"][idx], None)[0] - ret[idx]) ** 2).mean()
                self.critic_opt.zero_grad()
                cl.backward()
                self.critic_opt.step()
                stats["actor_loss"] += a_loss.item() / self.n
                stats["critic_loss"] += cl.item()
                stats["entropy"] += ent / self.n
                n_mb += 1
        self.rollout, self.episodes_in_rollout = [], 0
        self.n_updates += 1
        return {k: x / n_mb for k, x in stats.items()}

    # ---------------------------------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict:
        d = super().state_dict()
        d["arch"] = "mappo_gru"  # the hidden state is episode-local and never saved
        return d

    def load_state_dict(self, d: dict) -> None:
        if d.get("arch") != "mappo_gru":
            raise ValueError("not a MAPPOGRU checkpoint")
        super().load_state_dict(d)
        self._h = None
