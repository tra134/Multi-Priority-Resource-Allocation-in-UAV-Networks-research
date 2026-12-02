"""Episode-level interleaving order and turnstile for the 12 A2 runs.

Spec docs/lin2025_spec.md 19.7c (f), A-66.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence


def run_order(n_runs: int, n_rounds: int) -> list[tuple[int, int]]:
    """Slots (round, run): round i starts at run (i mod n_runs) and wraps."""  # A-66
    if n_runs < 1 or n_rounds < 0:
        raise ValueError("n_runs must be >= 1 and n_rounds >= 0")
    return [(i, (i + k) % n_runs) for i in range(n_rounds) for k in range(n_runs)]  # A-66


class Turnstile:
    """Lets worker threads play their slots strictly in the given order."""  # A-66

    def __init__(self, order: Sequence[tuple[int, int]]) -> None:
        self._order = [tuple(s) for s in order]
        self._slots = set(self._order)
        self._pos = 0
        self._cond = threading.Condition()
        self._aborted: BaseException | None = None
        self._is_aborted = False

    @property
    def done(self) -> bool:
        with self._cond:
            return self._pos >= len(self._order)

    def wait(self, run: int, rnd: int) -> None:
        """Block until (rnd, run) is the current slot."""
        slot = (rnd, run)
        if slot not in self._slots:
            raise ValueError(f"slot (round={rnd}, run={run}) is not in the order")
        with self._cond:
            while not self._is_aborted and not (
                self._pos < len(self._order) and self._order[self._pos] == slot
            ):
                self._cond.wait()
            if self._is_aborted:
                raise RuntimeError("turnstile aborted") from self._aborted

    def advance(self) -> None:
        """Move to the next slot (called by the holder only)."""
        with self._cond:
            self._pos += 1
            self._cond.notify_all()

    def abort(self, exc: BaseException | None = None) -> None:
        """Wake all waiters; every wait then raises RuntimeError."""
        with self._cond:
            self._is_aborted = True
            self._aborted = exc
            self._cond.notify_all()


class TurnstileEnv:
    """Env wrapper: reset() of episode k waits for the run's turn; everything else is delegated."""  # A-66

    def __init__(self, env, turnstile: Turnstile, run: int) -> None:
        self._env = env
        self._ts = turnstile
        self._run = run
        self._k = 0

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        if self._k > 0:
            self._ts.advance()  # end the previous episode's turn
        self._ts.wait(self._run, self._k)
        self._k += 1
        return self._env.reset(*args, **kwargs)


def run_interleaved(runs: Sequence[dict], seeds: Sequence[int]) -> list:
    """Run every run in its own thread, one episode at a time in run_order; returns (rows, slot_records) per run.

    Any exception aborts the turnstile; the original exception is re-raised after all threads have joined."""  # A-66
    from uavmec.control import m4

    n = len(runs)
    ts = Turnstile(run_order(n, len(seeds)))
    results: list = [None] * n
    errors: list[BaseException] = []
    lock = threading.Lock()

    def work(i: int) -> None:
        r = runs[i]
        try:
            env = TurnstileEnv(r["env"], ts, i)
            args = (env, r["learner"], seeds, r["trigger"], r["arbiter"], r["fallback"])
            results[i] = m4.run_m4_episodes(*args, *((r["W"],) if "W" in r else ()))
            ts.advance()  # the last episode's turn ends
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)
            ts.abort(exc)

    threads = [threading.Thread(target=work, args=(i,), name=f"a2-run-{i}") for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results
