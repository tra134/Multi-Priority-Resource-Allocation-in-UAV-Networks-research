"""Single-CPU EDF scheduler of a UAV (A-46, A-47; docs/lin2025_spec.md Section 15)."""

from __future__ import annotations

import numpy as np


def edf_schedule(
    arrival: np.ndarray, proc: np.ndarray, deadline: np.ndarray, priority: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Non-preemptive, work-conserving EDF on one CPU. Returns (completion, served).

    priority (env-v3.3 class-first mode, design 14.1): if given, the ready task with the smallest
    (priority, deadline, index) goes first; None = plain EDF (A-47), unchanged.

    A-47: among tasks that have arrived by the current time the earliest deadline goes first (ties:
    lower index). When the CPU is idle and nothing has arrived, time jumps to the next arrival.
    Discard rule: a task that would start at s with s + proc > deadline is dropped without using the
    CPU. completion is nan for dropped tasks; served is True for tasks completed on time.
    """
    a, p, d = (np.asarray(x, dtype=float) for x in (arrival, proc, deadline))
    n = a.size
    completion = np.full(n, np.nan)
    served = np.zeros(n, dtype=bool)
    pr = np.zeros(n) if priority is None else np.asarray(priority, dtype=float)
    pending = list(range(n))
    t = 0.0
    while pending:
        ready = [i for i in pending if a[i] <= t]
        if not ready:  # idle: jump to the next arrival
            t = float(min(a[i] for i in pending))
            continue
        i = min(ready, key=lambda j: (pr[j], d[j], j))
        pending.remove(i)
        if t + p[i] > d[i]:  # A-47: discard, the CPU is not used
            continue
        t += p[i]
        completion[i], served[i] = t, True
    return completion, served
