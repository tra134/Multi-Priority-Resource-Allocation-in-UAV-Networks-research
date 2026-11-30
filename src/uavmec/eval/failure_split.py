"""Classes of failed tasks for the R-C follow-up (docs/lin2025_spec.md Section 16.7). Metrics only."""

from __future__ import annotations

import math

CLASSES = ("skip", "interference", "weak_link", "compute", "local_fail", "energy")


def classify_failure(cfg, outcome, action, gain: float) -> str | None:
    """Class of one task outcome (None if it succeeded).

    gain = |h|^2 of the sensor to the UAV it chose (A-1, A-44). A transmission failure (decode/rate/deadline) with
    power > 0 is "interference" if the same power and bandwidth fraction alone on the carrier would have met R_0
    and T^0 <= D, else "weak_link". Power 0 is a deliberate "skip".
    """
    if outcome.success:
        return None
    if outcome.fail_reason == "compute":
        return "compute"
    if outcome.fail_reason == "energy":
        return "energy"
    if outcome.mode == "local":
        return "local_fail"
    if action.power_frac <= 0.0:
        return "skip"
    p = action.power_frac * cfg.p_max_w
    rate = action.bw_frac * cfg.subcarrier_bw_hz * math.log2(1.0 + gain * p / cfg.noise_w)
    ok = rate >= cfg.rate_req_bps and rate > 0 and outcome.size_bits / rate <= outcome.deadline_s
    return "interference" if ok else "weak_link"
