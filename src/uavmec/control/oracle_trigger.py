"""Oracle trigger (A-90, spec 20.10). DIAGNOSTIC ONLY: it reads the true OOD window label, so it is never a method.

Exception to CLAUDE.md Rule 4 approved by the HUMAN on 2026-12-15: seeds 2000-2099 only (enforced here), never reported
as a method, never shown to an actor, a prompt or the frozen trigger. The label is read only by `build_schedule`, from an
environment of its own that is not the one being run; the trigger object holds just a list of (seed, start slot).

Synchronisation. `run_m4v2_episodes` calls `fires` once per slot, episodes in ascending seed order, and passes neither the
seed nor the slot. The trigger therefore counts its calls: call c is slot c % n_slots of episode c // n_slots. Every call
also checks the one observable that the run feeds back, `active_or_pending`: with a latency-0 rule arbiter the directive of a
fire at slot s is in force exactly on slots s .. s + ttl - 1, so `active` must be False on every slot except s + 1 ..
s + ttl - 1. A counter that is off by one slot, or a directive that is in force at the window start, makes the expected and
the reported value differ at the next call and raises. `check_complete` checks the total number of calls and fires.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

VAL = (2000, 2099)
TEST = (1000, 1099)  # unit tests only, reachable through the private keyword `_allow_test_seeds`
WINDOW = 3  # A-87: window length in slots


class OracleTrigger:
    """Fires once per O1-O3 episode at the first window slot, never in nominal mode. `schedule`: [(seed, start | None)]."""

    def __init__(self, schedule: Sequence[tuple[int, int | None]], n_slots: int = 10, ttl_slots: int = 5, *,
                 _allow_test_seeds: bool = False):
        lo, hi = TEST if _allow_test_seeds else VAL
        seeds = [int(s) for s, _ in schedule]
        if not seeds or any(b <= a for a, b in itertools.pairwise(seeds)):
            raise ValueError("the schedule needs a non-empty, strictly ascending seed list")
        if seeds[0] < lo or seeds[-1] > hi:
            raise ValueError(f"oracle trigger (A-90) is allowed on seeds {lo}-{hi} only"
                             + (" (1000-1099 is the unit-test allowance)" if _allow_test_seeds else ""))
        self.n_slots, self.ttl = int(n_slots), int(ttl_slots)
        self.seeds = seeds
        self.starts: list[int | None] = []
        for seed, start in schedule:
            if start is not None:
                start = int(start)
                if start < 0 or start + WINDOW > self.n_slots:
                    raise ValueError(f"seed {seed}: window {start}..{start + WINDOW - 1} is outside the episode")
                if start + self.ttl > self.n_slots:
                    raise ValueError(f"seed {seed}: the directive (ttl {self.ttl}) would end after the episode")
            self.starts.append(start)
        self.calls = self.n_fired = 0

    def fires(self, u_t, v_t, k_t, full, active) -> bool:  # u_t, v_t, k_t, full are ignored by design
        ep, t = divmod(self.calls, self.n_slots)
        if ep >= len(self.starts):
            raise RuntimeError(f"oracle trigger: more calls than {len(self.starts)} episodes x {self.n_slots} slots")
        self.calls += 1
        start = self.starts[ep]
        expected = start is not None and start < t < start + self.ttl
        if start is not None and t == start and active:
            raise RuntimeError(f"oracle trigger: a directive is still in force at the window start (episode {ep}, "
                               f"seed {self.seeds[ep]}, slot {t})")
        if bool(active) != expected:
            raise RuntimeError(f"oracle trigger desynchronised: episode {ep} (seed {self.seeds[ep]}) slot {t}, "
                               f"directive in force = {bool(active)}, expected {expected}")
        fire = start is not None and t == start
        self.n_fired += int(fire)
        return fire

    def check_complete(self) -> None:
        """After a run: exactly one call per slot and one fire per scheduled window."""
        want = len(self.starts) * self.n_slots
        if self.calls != want:
            raise RuntimeError(f"oracle trigger: {self.calls} calls, expected {want}")
        if self.n_fired != sum(s is not None for s in self.starts):
            raise RuntimeError("oracle trigger: number of fires differs from the number of windows")


def build_schedule(make_env: Callable, seeds: Sequence[int], mode: str, *, _allow_test_seeds: bool = False):
    """[(seed, start | None)] from a SEPARATE environment (`make_env()`, reset once per seed), as the A-87 metric does.
    Nominal mode must carry no label; O1-O3 must carry a window of 3 slots."""
    lo, hi = TEST if _allow_test_seeds else VAL
    seeds = [int(s) for s in seeds]
    if any(s < lo or s > hi for s in seeds):
        raise ValueError(f"oracle trigger (A-90) is allowed on seeds {lo}-{hi} only")
    env, out = make_env(), []
    for seed in seeds:
        _obs, info = env.reset(seed=seed)
        ood = info.get("ood")
        if mode == "nominal":
            if ood is not None:
                raise RuntimeError("nominal mode carries an OOD label")
            out.append((seed, None))
        else:
            if ood is None or int(ood["length"]) != WINDOW:
                raise RuntimeError(f"seed {seed}: no OOD window of {WINDOW} slots in mode {mode}")
            out.append((seed, int(ood["start"])))
    return out
