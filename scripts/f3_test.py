"""F3 final test runner: preflight checks only (spec 19.7c (h)). No runner yet."""

import hashlib
from pathlib import Path


class PreflightError(Exception):
    """Raised on any preflight violation."""


ARMS = ("A0", "A1", "A2", "S5")  # 19.7c (h)
TEST_SEEDS = list(range(8000, 8100))  # 19.7c (h)


def preflight(out_dir, counter_path, thresholds_path, frozen_thresholds_sha256, seeds, final_test, arms) -> None:
    """Pure checks; creates nothing, reads no seed data, builds no client. # 19.7c (h)"""
    if not final_test:
        raise PreflightError("final test flag is required")
    if list(seeds) != TEST_SEEDS:
        raise PreflightError("seeds must equal list(range(8000, 8100))")
    arms = list(arms)
    if not arms:
        raise PreflightError("arms list is empty")
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise PreflightError(f"unknown arms: {bad}")
    if len(set(arms)) != len(arms):
        raise PreflightError("duplicate arms")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise PreflightError(f"output directory already exists: {out_dir}")
    if "A2" in arms and Path(counter_path).exists():
        raise PreflightError(f"request counter already exists: {counter_path}")
    thr = Path(thresholds_path)
    if not thr.is_file():
        raise PreflightError(f"thresholds file missing: {thr}")
    if hashlib.sha256(thr.read_bytes()).hexdigest() != frozen_thresholds_sha256:
        raise PreflightError("thresholds sha256 does not match the frozen value")
