"""edf_schedule hand cases (A-47, docs/lin2025_spec.md Section 15). Values are powers of two: exact floats."""

import numpy as np

from uavmec.env.uav_compute import edf_schedule


def run(a, p, d):
    return edf_schedule(np.array(a, float), np.array(p, float), np.array(d, float))


def test_idle_gap_jumps_to_next_arrival():
    c, s = run([0.0, 0.5], [0.125, 0.125], [1.0, 1.0])
    assert list(c) == [0.125, 0.625] and list(s) == [True, True]


def test_tie_by_index():
    c, _s = run([0.0, 0.0], [0.125, 0.125], [1.0, 1.0])
    assert list(c) == [0.125, 0.25]
    c, _s = run([0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [1.0, 1.0, 1.0])
    assert list(c) == [0.25, 0.5, 0.75]


def test_edf_order_non_preemptive_with_later_arrival():
    # task 0 starts alone at 0 (non-preemptive); at 0.5 tasks 1 (D=1) and 2 (D=0.75) wait: 2 first
    c, s = run([0.0, 0.125, 0.25], [0.5, 0.125, 0.125], [10.0, 1.0, 0.75])
    assert list(c) == [0.5, 0.75, 0.625] and s.all()


def test_discard_rule_does_not_use_cpu():
    # task 0 (earliest deadline) cannot finish: dropped, task 1 starts at 0
    c, s = run([0.0, 0.0], [0.75, 0.25], [0.5, 1.0])
    assert np.isnan(c[0]) and c[1] == 0.25
    assert list(s) == [False, True]


def test_discard_after_wait():
    c, s = run([0.0, 0.0], [0.5, 0.5], [0.5, 0.75])
    assert c[0] == 0.5 and np.isnan(c[1]) and list(s) == [True, False]


def test_empty_and_single():
    c, s = run([], [], [])
    assert c.size == 0 and s.size == 0
    c, s = run([0.25], [0.25], [0.5])
    assert c[0] == 0.5 and s[0]  # completion exactly at the deadline is served
