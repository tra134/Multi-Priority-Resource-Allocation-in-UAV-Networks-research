"""F2 recurrent fast loop (spec 19.4b, assumptions A-56..A-59): FastLoopGRU.

The MLP fast loop (fast_loop.py) is untouched. This class reuses its directive enforcement (`_DirectedShield`,
`_mask_sub_logits`) and the PD-ES learner state, and replaces the networks:

- actor (one per sensor, as the MLP learner): Linear(23,128)+ReLU6 -> GRU(128->128) -> Linear(128,10) (+ log_std);
- critic and each of the 5 ensemble heads: Linear(86,64)+ReLU6 -> GRU(64->32) -> Linear(32,1);  # A-56
- h0 = 0, PyTorch default initialisation; the per-slot input stays obs_i (23) and the state s_t (86).

Hidden state per slot, two stores (HA actor, HV critic and heads) because uncertainty() runs before act() in every slot
including t = 0. At slot t = env.t: H[t] = step(H[t-1], input_t) with H[-1] = zeros; a call at t > 0 raises if H[t-1]
is missing; H[t] is recomputed from H[t-1] on every call (idempotent) and a call at t == 0 clears its store, so nothing
leaks across episodes. The stores are not part of state_dict (checkpoints are written on episode boundaries).  # A-56

PPO on whole-episode sequences (A-57): the rollout of 32 episodes x 10 slots is one minibatch of 320 slot samples
(minibatch // H episodes), 10 epochs, every A-23 value unchanged, no gradient clipping. The bootstrap value V(s_10)
comes from the critic hidden state after s_9 (the critic runs over s_0..s_10).
Ensemble heads (A-58): recurrent, own initialisation (seed*7919+17), Adam and generator (seed*7919+18), regressed on the
critic's GAE returns with one Bernoulli(0.5) mask draw per (head, slot sample); they never feed back.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from uavmec.agents.common import ACTION_DIM, decode_actions
from uavmec.agents.fast_loop import FastLoopMAPPO
from uavmec.agents.mappo import _EPS, _MASK
from uavmec.agents.pd_es import actor_observation, remaining_slots


def bootstrap_mask(n_ens: int, n_rows: int, n_slots: int, p: float, gen: torch.Generator) -> torch.Tensor:
    """One Bernoulli(p) draw per (head, slot sample): shape (n_ens, n_rows, n_slots), as fast_loop.py:88.  # A-58"""
    return (torch.rand(n_ens, n_rows, n_slots, generator=gen) < p).float()


class _RecurrentPolicy(nn.Module):  # A-56
    """Actor of one sensor: Linear+ReLU6 -> GRU -> Linear(k+1+m+n_cont); same heads and log-prob as _PolicyNet."""

    def __init__(self, obs_dim: int, k: int, m: int, hidden: int, fos: bool, n_cont: int):
        super().__init__()
        self.k1, self.m, self.fos, self.n_cont = k + 1, m, fos, n_cont
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU6())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, k + 1 + m + n_cont)
        self.log_std = nn.Parameter(torch.zeros(n_cont))

    def forward_seq(self, obs: torch.Tensor, h0=None):
        """obs (B, T, D) -> head outputs (B, T, out), final hidden (1, B, H)."""
        out, h = self.gru(self.trunk(obs), h0)
        return self.head(out), h

    def step(self, obs: torch.Tensor, h=None):
        """One slot: obs (B, D), h (1, B, H) or None (zeros) -> out (B, out), h."""
        out, h = self.forward_seq(obs[:, None], h)
        return out[:, 0], h

    def dist_out(self, out: torch.Tensor):
        tl, sl, mu = out[..., : self.k1], out[..., self.k1 : self.k1 + self.m], out[..., -self.n_cont :]
        if self.fos:
            tl = torch.cat([torch.full_like(tl[..., :1], _MASK), tl[..., 1:]], dim=-1)
        return torch.log_softmax(tl, -1), torch.log_softmax(sl, -1), mu

    def evaluate_out(self, tl, sl, mu, tgt, sub, u):
        """Same log-prob and entropy as _PolicyNet.evaluate, from the already computed heads."""
        std = self.log_std.exp()
        x = torch.sigmoid(u)
        lp_c = (-0.5 * ((u - mu) / std) ** 2 - self.log_std - 0.9189385).sum(-1)
        lp_c = lp_c - torch.log(x * (1 - x) + _EPS).sum(-1)
        logp = tl.gather(-1, tgt[..., None])[..., 0] + sl.gather(-1, sub[..., None])[..., 0] + lp_c
        ent = -(tl.exp() * tl).sum(-1) - (sl.exp() * sl).sum(-1) + (self.log_std + 1.4189385).sum()
        return logp, ent

    def evaluate_seq(self, obs, tgt, sub, u, h0=None):
        """Log-prob and entropy (B, T) of whole-episode sequences, hidden state from h0 (zeros)."""
        out, _ = self.forward_seq(obs, h0)
        tl, sl, mu = self.dist_out(out)
        return self.evaluate_out(tl, sl, mu, tgt, sub, u)


class _RecurrentValue(nn.Module):  # A-56
    """Critic / ensemble head: Linear(86,64)+ReLU6 -> GRU(64->32) -> Linear(32,1)."""

    def __init__(self, state_dim: int, trunk: int, hidden: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(state_dim, trunk), nn.ReLU6())
        self.gru = nn.GRU(trunk, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward_seq(self, state: torch.Tensor, h0=None):
        """state (B, T, D) -> values (B, T), final hidden (1, B, H)."""
        out, h = self.gru(self.trunk(state), h0)
        return self.head(out)[..., 0], h

    def step(self, state: torch.Tensor, h=None):
        """One slot: state (B, D) -> value (B,), h."""
        v, h = self.forward_seq(state[:, None], h)
        return v[:, 0], h


class FastLoopGRU(FastLoopMAPPO):
    """Recurrent fast loop (module docstring). Bind to the env it acts in (the factory does)."""

    name = "FastLoopGRU"

    def __init__(self, n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int):
        super().__init__(n_agents, obs_dim, state_dim, K, M, cfg, fos, seed)  # MLP nets built here are replaced
        ch = cfg["critic_hidden"]
        if len(ch) != 2:
            raise ValueError("critic_hidden must be [trunk, gru] for the recurrent critic (A-56)")
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actors = nn.ModuleList(
                _RecurrentPolicy(obs_dim, K, M, int(cfg["actor_hidden"]), fos, self.n_cont) for _ in range(n_agents))
            self.critic = _RecurrentValue(state_dim, int(ch[0]), int(ch[1]))
        with torch.random.fork_rng():
            torch.manual_seed(int(seed) * 7919 + 17)  # A-58: head seeds unchanged
            self.ensemble = nn.ModuleList(_RecurrentValue(state_dim, int(ch[0]), int(ch[1]))
                                          for _ in range(self.n_ens))
        self.actor_opt = torch.optim.Adam(self.actors.parameters(), lr=cfg["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])
        self.ens_opt = torch.optim.Adam(self.ensemble.parameters(), lr=cfg["critic_lr"])
        self.ens_gen = torch.Generator().manual_seed(int(seed) * 7919 + 18)
        self.HA: dict[int, list] = {}
        self.HV: dict[int, dict] = {}  # HV[t] = {"heads": [hidden per head]}: only the heads feed u_t
        self._store_env = None
        self._bound_env = None

    # ------------------------------------------------------------------------------------ hidden stores
    def bind_env(self, env) -> None:
        super().bind_env(env)
        self.HA, self.HV, self._store_env = {}, {}, None
        self._bound_env = env

    def _slot_index(self) -> int:
        if self.env is None:
            raise RuntimeError("FastLoopGRU needs bind_env(env) first")
        assert self.env is self._bound_env, "learner.env is not the env given to bind_env"  # at every call, t == 0 too
        return int(self.env.t)

    def _previous(self, store: dict, t: int):
        """H[t-1] from the store (None = zeros at t == 0, which also clears the store); raises if it is missing."""
        if t == 0:
            store.clear()
            self._store_env = self.env
            return None
        if (t - 1) not in store:
            raise RuntimeError(f"hidden state H[t-1] missing at t = {t}: act/uncertainty must run at every slot")
        assert self.env is self._store_env, "hidden states belong to another env object"
        return store[t - 1]

    # ----------------------------------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs, state, explore: bool):
        t = self._slot_index()
        prev = self._previous(self.HA, t)
        o = torch.as_tensor(np.stack(actor_observation(self.env, obs)), dtype=torch.float32)
        tgt, sub, u, logp, hs = [], [], [], [], []
        for i, actor in enumerate(self.actors):
            out, h = actor.step(o[i][None], None if prev is None else prev[i])
            tl, sl_raw, mu = actor.dist_out(out[0])
            sl = self._mask_sub_logits(i, sl_raw)  # sampling uses the directive-masked logits
            if explore:
                ti = torch.multinomial(tl.exp(), 1, generator=self.gen)[0]
                si = torch.multinomial(sl.exp(), 1, generator=self.gen)[0]
                c = mu + actor.log_std.exp() * torch.randn(self.n_cont, generator=self.gen)
            else:
                ti, si, c = tl.argmax(), sl.argmax(), mu
            logp.append(actor.evaluate_out(tl, sl_raw, mu, ti, si, c)[0])  # old log-prob: unmasked, as pd_es.py
            tgt.append(ti), sub.append(si), u.append(c), hs.append(h)
        self.HA[t] = hs
        tgt, sub, u, logp = torch.stack(tgt), torch.stack(sub), torch.stack(u), torch.stack(logp)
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

    @torch.no_grad()
    def uncertainty(self, state) -> float:
        """u_t = std over the 5 recurrent heads of V_m(s_t), hidden state carried over the slots (A-55, A-58)."""
        t = self._slot_index()
        prev = self._previous(self.HV, t)
        s = torch.as_tensor(np.asarray(state, np.float32))[None]
        vs, hh = [], []
        for m, head in enumerate(self.ensemble):
            v, h = head.step(s, None if prev is None else prev["heads"][m])
            vs.append(v[0]), hh.append(h)
        self.HV[t] = {"heads": hh}
        return float(torch.stack(vs).std(unbiased=False))

    # ------------------------------------------------------------------------------------------ learning
    def _sequences(self) -> dict:
        """The rollout as whole-episode tensors (E, H, ...)."""
        H = int(self.env.cfg.n_slots)
        if not self.rollout or len(self.rollout) % H:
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
        """GAE (as MAPPO.update) with the critic run over s_0..s_10: V(s_10) uses the hidden state after s_9."""
        c = self.cfg
        full = torch.cat([q["state"], q["next_state_last"][:, None]], dim=1)
        v_all, _ = self.critic.forward_seq(full, None)
        v, nv = v_all[:, :-1], v_all[:, 1:]
        rew, done = q["reward"], q["done"]
        delta, adv, last = rew + c["gamma"] * nv - v, torch.zeros_like(rew), torch.zeros(rew.shape[0])
        for t in reversed(range(rew.shape[1])):  # episode ends cut the trace, not the bootstrap
            last = delta[:, t] + c["gamma"] * c["gae_lambda"] * (1 - done[:, t]) * last
            adv[:, t] = last
        return adv, adv + v, v

    def update(self) -> dict[str, float]:
        c = self.cfg
        if self.episodes_in_rollout < c["rollout_episodes"]:
            return {}
        q = self._sequences()
        E, H = q["reward"].shape
        adv, ret, _ = self._gae(q)  # before the PPO step changes the critic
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
        ens_tot, n_ens_mb = 0.0, 0
        for _ in range(c["epochs"]):  # heads: own generator, regress on the critic's returns, no feedback
            perm = torch.randperm(E, generator=self.ens_gen)
            for idx in perm.split(mb):
                mask = bootstrap_mask(self.n_ens, len(idx), H, self.mask_p, self.ens_gen)
                loss = 0.0
                for m, h in enumerate(self.ensemble):
                    err = (h.forward_seq(q["state"][idx], None)[0] - ret[idx]) ** 2
                    loss = loss + (mask[m] * err).sum() / mask[m].sum().clamp(min=1.0)
                self.ens_opt.zero_grad()
                loss.backward()
                self.ens_opt.step()
                ens_tot += loss.item() / self.n_ens
                n_ens_mb += 1
        self.rollout, self.episodes_in_rollout = [], 0
        self.n_updates += 1
        return {**{k: x / n_mb for k, x in stats.items()}, "ensemble_loss": ens_tot / max(1, n_ens_mb)}

    # ------------------------------------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        d = super().state_dict()
        d["arch"] = "gru"  # the hidden stores HA/HV are episode-local and never saved (A-56)
        return d

    def load_state_dict(self, d: dict) -> None:
        if d.get("arch") != "gru":
            raise ValueError("not a FastLoopGRU checkpoint")
        super().load_state_dict(d)
        self.HA, self.HV, self._store_env = {}, {}, None
