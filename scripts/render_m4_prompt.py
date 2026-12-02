"""Spec 19.7c (j) / A-68: render the M4 prompts offline for the frozen record.

No client is built, no network is used, no request cap is consumed. Writes only under --out, which must be new or
empty (otherwise exit 2): prompt_m4_fixture.txt, prompt_m4_worstcase.txt, system_message.txt, prompt_report.json.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from uavmec.config import load_config
from uavmec.control import m4
from uavmec.control.arbiter import RuleArbiter, arbiter_summary
from uavmec.control.llm_client import SYSTEM
from uavmec.control.m4 import TriggerStats, build_m4_prompt
from uavmec.env.lin_env import LinMECEnv

GATE_CHARS = 1800  # A-54
FIXTURE_SEED = 1003  # calibration seed (A-68); never a test seed
TTL_HINT = 2
# A-68: fixed TriggerStats of the rendered fixtures (pipeline fixture, not a measurement)
STATS = TriggerStats(u=0.123456, v=0.045678, k=3)
LABELS = {"tokens_est_4": "estimate: ceil(characters / 4), optimistic, no tokenizer offline",
          "tokens_est_3": "estimate: ceil(characters / 3), basis of the 1800-character gate (A-54)"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_reference(path):
    """Reference directive = the selected rule (selection_rule.json: choice.a_I, a_N, r), EDF (class_first False)."""
    ch = json.loads(Path(path).read_text())["choice"]
    return RuleArbiter(ch["a_I"], ch["a_N"], ch["r"], class_first=False).decide(
        _fixture_summary())  # the rule does not depend on the summary beyond n_subcarriers


def _fixture_summary() -> dict:
    # A-68: slot 0 of seed 1003, right after reset with empty history (spec text; differs from the 3-step test fixture)
    e = LinMECEnv(load_config(str(ROOT / "configs" / "lin2025_v3_3.yaml")), sic=True, mode="POS")
    e.reset(seed=FIXTURE_SEED)
    return arbiter_summary(e, [])


def _worst_summary() -> dict:
    # A-68: N = 24, all counts non-zero, 5-digit numbers (same construction as worst_summary() of the M4 prompt test)
    c5 = [[12345, 12345], [12345, 12345], [12345, 12345]]
    return {"slot": 9, "slots_left": 1, "n_slots": 10, "n_sensors": 24, "n_uavs": 2, "n_subcarriers": 4,
            "uav_prev_arrivals": [12345.678901, 23456.789012], "uav_prev_missed": [12345.678901, 23456.789012],
            "tasks_now_by_class": [12345, 12345, 12345],
            "energy_frac_by_class": [0.999999, 0.888888, 0.777777],
            "last_slot_tasks_success_by_class": c5, "cycle_tasks_success_by_class": c5, "uncertainty": 12345.6789}


def render_fixture(reference) -> str:
    return build_m4_prompt(_fixture_summary(), STATS, reference, ttl_hint=TTL_HINT)


def render_worstcase(reference) -> str:
    return build_m4_prompt(_worst_summary(), STATS, reference, ttl_hint=TTL_HINT)


def file_report(text: str) -> dict:
    n = len(text)
    return {"characters": n, "ratio_to_gate": n / GATE_CHARS, "tokens_est_4": math.ceil(n / 4),
            "tokens_est_3": math.ceil(n / 3), "sha256": sha(text.encode("utf-8"))}


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule-selection", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print(f"refusing existing non-empty --out: {out}", file=sys.stderr)
        return 2
    sel = Path(args.rule_selection)
    ref = load_reference(sel)
    texts = {"prompt_m4_fixture.txt": render_fixture(ref), "prompt_m4_worstcase.txt": render_worstcase(ref),
             "system_message.txt": SYSTEM}
    m4_path = Path(m4.__file__)
    report = {
        "files": {k: file_report(v) for k, v in texts.items()},
        "system_message_sha256": sha(SYSTEM.encode("utf-8")),
        "role_sha256": sha(m4.ROLE.encode()), "rules_sha256": sha(m4.RULES.encode()),
        "output_sha256": sha(m4.OUTPUT.encode()),
        "gate_chars": GATE_CHARS, "labels": LABELS,
        "fixture": {"calibration_seed": FIXTURE_SEED, "slot": 0, "ttl_hint": TTL_HINT,
                    "trigger_stats": {"u": STATS.u, "v": STATS.v, "k": STATS.k},
                    "reference": {"a_E": ref.alpha_cap[0], "a_I": ref.alpha_cap[1], "a_N": ref.alpha_cap[2],
                                  "reserved": sorted(ref.reserved_subcarriers)}},
        "manifest": {"git_commit": _git("rev-parse", "HEAD").strip(),
                     "porcelain_clean": _git("status", "--porcelain") == "",
                     "m4_py_sha256": sha(m4_path.read_bytes()),
                     "rule_selection_sha256": sha(sel.read_bytes()),
                     "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    out.mkdir(parents=True, exist_ok=True)
    for k, v in texts.items():
        (out / k).write_bytes(v.encode("utf-8"))
    (out / "prompt_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
