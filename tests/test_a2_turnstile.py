"""Tests for the A2 episode-level interleaving turnstile (spec 19.7c (f), A-66).

API under test, module src/uavmec/control/a2_interleave.py:
- run_order(n_runs, n_rounds) -> list[(round, run)], length n_runs * n_rounds.
  Round i (0-based) plays runs starting at run (i mod n_runs), wrapping.
- Turnstile(order):
    wait(run, rnd)  blocks until (rnd, run) is the current slot of order;
                    raises ValueError at once if (rnd, run) is not in order;
                    raises RuntimeError if the turnstile was aborted.
    advance()       moves to the next slot (only the holder calls it).
    abort(exc)      wakes all waiters; every wait then raises RuntimeError.
    .done           True after the last advance.
"""

from __future__ import annotations

import random
import threading

import pytest

from uavmec.control.a2_interleave import Turnstile, run_order

TIMEOUT = 5.0


def _expected(n_runs: int, n_rounds: int) -> list[tuple[int, int]]:
    return [(i, (i + k) % n_runs) for i in range(n_rounds) for k in range(n_runs)]


def test_run_order_three_runs_exact():
    assert run_order(3, 4) == [
        (0, 0), (0, 1), (0, 2),
        (1, 1), (1, 2), (1, 0),
        (2, 2), (2, 0), (2, 1),
        (3, 0), (3, 1), (3, 2),
    ]  # fmt: skip


@pytest.mark.parametrize("rnd", [0, 1, 11, 12, 13])
def test_run_order_twelve_runs_round_exact(rnd):
    order = run_order(12, 14)
    assert len(order) == 12 * 14
    got = [slot for slot in order if slot[0] == rnd]
    assert got == [(rnd, (rnd + k) % 12) for k in range(12)]


def test_run_order_rounds_ascending_and_complete():
    n_runs, n_rounds = 12, 14
    order = run_order(n_runs, n_rounds)
    assert order == _expected(n_runs, n_rounds)
    for run in range(n_runs):
        rounds = [r for (r, u) in order if u == run]
        assert rounds == list(range(n_rounds))
    # episode i of every run before episode i+1 of any run
    rounds_seq = [r for (r, _) in order]
    assert rounds_seq == sorted(rounds_seq)


def _worker(ts, run, n_rounds, log, lock, errors):
    try:
        for rnd in range(n_rounds):
            ts.wait(run, rnd)
            with lock:
                log.append((rnd, run))
            ts.advance()
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)


def _play(start_order, n_runs=3, n_rounds=4):
    ts = Turnstile(run_order(n_runs, n_rounds))
    log: list[tuple[int, int]] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    threads = [
        threading.Thread(
            target=_worker, args=(ts, r, n_rounds, log, lock, errors), daemon=True
        )
        for r in start_order
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=TIMEOUT)
    assert not any(t.is_alive() for t in threads), "threads hung"
    assert not errors, errors
    assert ts.done
    return log


def test_turnstile_order_forward_start():
    assert _play([0, 1, 2]) == run_order(3, 4)


def test_turnstile_order_reverse_start():
    assert _play([2, 1, 0]) == run_order(3, 4)


def test_turnstile_order_random_start_seeded():
    rng = random.Random(1234)
    for _ in range(5):
        start = [0, 1, 2]
        rng.shuffle(start)
        assert _play(start) == run_order(3, 4)


def test_turnstile_deterministic_over_repeats():
    results = [tuple(_play([2, 0, 1])) for _ in range(5)]
    assert len(set(results)) == 1
    assert list(results[0]) == run_order(3, 4)


def test_abort_wakes_waiters_and_all_finish():
    n_runs, n_rounds = 3, 4
    ts = Turnstile(run_order(n_runs, n_rounds))
    errors: dict[int, BaseException] = {}

    def worker(run):
        try:
            for rnd in range(n_rounds):
                ts.wait(run, rnd)
                if run == 0 and rnd == 1:
                    ts.abort(RuntimeError("boom"))
                    raise RuntimeError("boom")
                ts.advance()
        except BaseException as exc:  # noqa: BLE001
            errors[run] = exc

    threads = [threading.Thread(target=worker, args=(r,), daemon=True) for r in (2, 1, 0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=TIMEOUT)
    assert not any(t.is_alive() for t in threads), "abort left threads blocked"
    assert set(errors) == {0, 1, 2}
    assert all(isinstance(e, RuntimeError) for e in errors.values())


def test_wait_after_abort_raises():
    ts = Turnstile(run_order(2, 2))
    ts.abort(ValueError("x"))
    with pytest.raises(RuntimeError):
        ts.wait(0, 0)


def test_invalid_slot_raises_value_error_immediately():
    ts = Turnstile(run_order(3, 2))
    with pytest.raises(ValueError):
        ts.wait(5, 0)
    with pytest.raises(ValueError):
        ts.wait(0, 99)
    with pytest.raises(ValueError):
        ts.wait(0, -1)
