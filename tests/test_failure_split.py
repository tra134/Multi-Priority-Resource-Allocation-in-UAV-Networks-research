"""Spec 16.7: classes of failed tasks (skip, interference, weak_link, compute, local_fail, energy)."""

import pytest

from uavmec.config import load_config
from uavmec.env.types import SensorAction, TaskOutcome
from uavmec.eval.failure_split import CLASSES, classify_failure

CFG = load_config("configs/lin2025_v3_2e_eta005_rho16.yaml")


def out(mode="offload", reason="decode", success=False, bits=8e5, ddl=0.03):
    return TaskOutcome(bits, ddl, mode, 0 if mode == "offload" else None, 0, None, None, None, 0.01, 0.0,
                       success, reason)


def test_classes_listed():
    assert set(CLASSES) == {"skip", "interference", "weak_link", "compute", "local_fail", "energy"}


def test_success_is_none():
    assert classify_failure(CFG, out(reason=None, success=True), SensorAction(1, 0, 1.0, 1.0), 1e-9) is None


def test_simple_labels():
    a = SensorAction(1, 0, 1.0, 1.0)
    assert classify_failure(CFG, out(reason="compute"), a, 1e-9) == "compute"
    assert classify_failure(CFG, out(reason="energy"), a, 1e-9) == "energy"
    assert classify_failure(CFG, out(mode="local", reason="deadline"), SensorAction(0, 0, 0.0, 0.0), 1e-9) == \
        "local_fail"
    assert classify_failure(CFG, out(reason="decode"), SensorAction(1, 0, 0.0, 0.0), 1e-9) == "skip"


@pytest.mark.parametrize("reason", ["decode", "rate", "deadline"])
def test_interference_vs_weak_link(reason):
    a = SensorAction(1, 0, 1.0, 1.0)
    # strong gain: alone rate = 250e6 * log2(1 + 1e-9 / 1e-10) ~ 865 Mbit/s >= R_0 and 0.8 Mbit / rate << 30 ms
    assert classify_failure(CFG, out(reason=reason), a, 1e-9) == "interference"
    # very weak gain: alone rate ~ 250e6 * log2(1 + 1e-14 / 1e-10) ~ 36 kbit/s < R_0
    assert classify_failure(CFG, out(reason=reason), a, 1e-14) == "weak_link"
    # alone rate meets R_0 but the transmission misses a 1 ms deadline: weak link
    g = 1e-11  # ~ 34 Mbit/s alone; 0.8 Mbit takes ~ 23 ms
    assert classify_failure(CFG, out(reason=reason, ddl=0.001), a, g) == "weak_link"
