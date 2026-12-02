"""M4 upgrade, spec 19.6b (f), (g) and test (k)(5): 5-block prompt. E3 prompts and arbiter_summary stay unchanged."""

import copy
import hashlib
import inspect
import re

import numpy as np

from uavmec.config import load_config
from uavmec.control.arbiter import (
    RuleArbiter,
    arbiter_summary,
    build_prompt,
)
from uavmec.control.m4 import FORBIDDEN_RE, TriggerStats, build_m4_prompt, post_estimates
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.types import SensorAction

HEADERS = ["ROLE", "CONSTRAINTS", "STATE", "RULES", "OUTPUT"]
REF = {"a_E": 2.5, "a_I": 1.5, "a_N": 0.25, "reserved": 0}
# sha256 of the E3 templates on the slot-0 summary of calibration seed 1003 (fixture of results/e3_frozen_2026-12-01:
# frozen.json prompts_rendered v6 / v4; P1 and P2 pinned on the code of commit c27b2c1)
SHA = {("P1", 3): "4962d34bf62ee123f9410e0a3d3ca9a0da81c9f0bf140fe267136cdb8c9db305",
       ("P2", 3): "4f4477bce1edccf082b1c238d46f01683c68b73fe95a453182f55cfa9880f5b3",
       ("P3", 2): "a79b807215299da6dde58b762890eeced00b761c683a1796b9c326742b823cab",
       ("P3", 10): "426c519e69ed067fd73e8003709b18227bf6a61b164783af0b0a4cb39709aecc"}


def env33():
    return LinMECEnv(load_config("configs/lin2025_v3_3.yaml"), sic=True, mode="POS")


def fixture_summary(slots=3):
    e = env33()
    e.reset(seed=1003)
    hist = []
    for _ in range(slots):
        hist.append(e.step([SensorAction(1, 0, 0.0, 0.0)] * e.cfg.n_sensors)[4]["outcomes"])
    return arbiter_summary(e, hist)


def ref_directive(summary):
    return RuleArbiter(1.5, 0.25, 0, class_first=False).decide(summary)


def worst_summary():
    c5 = [[12345, 12345], [12345, 12345], [12345, 12345]]
    return {"slot": 9, "slots_left": 1, "n_slots": 10, "n_sensors": 24, "n_uavs": 2, "n_subcarriers": 4,
            "uav_prev_arrivals": [12345.678901, 23456.789012], "uav_prev_missed": [12345.678901, 23456.789012],
            "tasks_now_by_class": [12345, 12345, 12345],
            "energy_frac_by_class": [0.999999, 0.888888, 0.777777],
            "last_slot_tasks_success_by_class": c5, "cycle_tasks_success_by_class": c5, "uncertainty": 12345.6789}


STATS = TriggerStats(u=0.123456, v=0.045678, k=3)


# ------------------------------------------------------------------------------------------------ E3 unchanged
def test_arbiter_summary_signature_and_keys_unchanged():
    assert list(inspect.signature(arbiter_summary).parameters) == ["env", "history", "u_t"]
    assert sorted(fixture_summary()) == [
        "cycle_tasks_success_by_class", "energy_frac_by_class", "last_slot_tasks_success_by_class", "n_sensors",
        "n_slots", "n_subcarriers", "n_uavs", "slot", "slots_left", "tasks_now_by_class", "uav_prev_arrivals",
        "uav_prev_missed", "uncertainty"]


def test_m4_builder_does_not_mutate_summary_and_stats_are_separate():
    s = fixture_summary()
    before = copy.deepcopy(s)
    build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    assert s == before and not any(k in s for k in ("v_t", "k_t", "v", "k"))


def test_e3_templates_byte_identical():
    e = env33()
    e.reset(seed=1003)
    s = arbiter_summary(e, [])
    for (variant, ttl), want in SHA.items():
        got = hashlib.sha256(build_prompt(s, variant, ttl, REF).encode()).hexdigest()
        assert got == want, (variant, ttl)


# ------------------------------------------------------------------------------------------------ structure
def test_five_headers_in_order_each_on_its_own_line():
    s = fixture_summary()
    p = build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    lines = p.split("\n")
    idx = [lines.index(h) for h in HEADERS]
    assert idx == sorted(idx) and len(set(idx)) == 5
    assert lines[0] == "ROLE"
    assert sum(1 for ln in lines if ln in HEADERS) == 5


def test_constraints_block_has_schema_bounds_and_bound_range():
    s = fixture_summary()
    p = build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    block = p.split("\nCONSTRAINTS\n")[1].split("\nSTATE\n")[0]
    for key in ("alpha_cap", "reserved_subcarriers", "class_first", "ttl_slots", "source"):
        assert key in block
    assert "[0.0, 2.5]" in block and "false" in block and '"llm"' in block
    assert "at most 3" in block and "[0, 3]" in block  # M - 1 = 3, indices 0..M-1
    assert "Emergency, Important, Normal" in block
    role = p.split("\nCONSTRAINTS\n")[0]
    body = role.split("\n", 1)[1]
    assert "\n" not in body and body.count(". ") == 0 and body.endswith(".") and body.count(".") == 1  # one sentence
    assert "Emergency (weight 3)" in role and "Important (2)" in role and "Normal (1)" in role


def test_state_block_has_reference_caps_trigger_stats_and_counts():
    s = fixture_summary()
    p = build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    state = p.split("\nSTATE\n")[1].split("\nRULES\n")[0]
    assert "reference" in state.lower() and "a_E=2.5" in state and "a_I=1.5" in state and "a_N=0.25" in state
    assert "u_t=0.1235" in state and "v_t=0.0457" in state and "k_t=3" in state
    assert f"slot={s['slot']}" in state and f"slots_left={s['slots_left']}" in state
    assert f"n_subcarriers={s['n_subcarriers']}" in state
    # the hard range is NOT in STATE (it is in CONSTRAINTS), the reference caps are
    assert "[0.0, 2.5]" not in state


def test_rules_block_at_most_five_lines_and_output_block():
    s = fixture_summary()
    p = build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    rules = [ln for ln in p.split("\nRULES\n")[1].split("\nOUTPUT\n")[0].split("\n") if ln.strip()]
    assert 1 <= len(rules) <= 5 and len(rules) == 4  # four content classes of 19.6b (f); no unapproved line
    assert "u_t or v_t" not in p
    out = p.split("\nOUTPUT\n")[1]
    assert out.startswith("Answer with exactly one JSON object with the keys alpha_cap, reserved_subcarriers, "
                          "class_first, ttl_slots, source.")
    assert "No explanation, no other text, no markdown." in out


def test_forbidden_words_absent_whole_word_case_insensitive():
    assert FORBIDDEN_RE.pattern == r"\b(window|surge|drop|concentration|scenario|OOD|seed|fault|attack)\b"
    assert FORBIDDEN_RE.flags & re.IGNORECASE
    assert FORBIDDEN_RE.search("A Window of slots") and not FORBIDDEN_RE.search("default windows dropped")
    for s in (fixture_summary(), worst_summary()):
        for st in (STATS, TriggerStats(0.0, 0.0, 0), TriggerStats(99.0, 0.25, 10)):
            p = build_m4_prompt(s, st, ref_directive(s), ttl_hint=2)
            assert FORBIDDEN_RE.search(p) is None, FORBIDDEN_RE.search(p)


def test_length_gate_1800_characters_worst_case():
    s = worst_summary()
    p = build_m4_prompt(s, TriggerStats(12345.678912, 0.249999, 10), ref_directive(s), ttl_hint=10)
    assert len(p) <= 1800, len(p)
    assert len(build_m4_prompt(fixture_summary(), STATS, ref_directive(fixture_summary()), 2)) <= 1800


def test_estimates_are_F_times_min_1_a_over_R():
    s = fixture_summary(slots=3)  # slots_left = 7
    s["energy_frac_by_class"] = [0.9, 0.5, 0.25]
    R = s["slots_left"]
    ref = ref_directive(s)
    caps = ref.alpha_cap
    est = post_estimates(s, ref)
    assert est["default"] == [round(f * min(1.0, 2.5 / R), 3) for f in s["energy_frac_by_class"]]
    assert est["reference"] == [round(f * min(1.0, a / R), 3) for f, a in zip(s["energy_frac_by_class"], caps,
                                                                              strict=True)]
    p = build_m4_prompt(s, STATS, ref, ttl_hint=2)
    state = p.split("\nSTATE\n")[1].split("\nRULES\n")[0]
    for v in est["default"] + est["reference"]:
        assert f"{v:.3f}" in state
    s2 = copy.deepcopy(s)
    s2["slots_left"] = 1  # cap above R: min(1, a / R) = 1
    assert post_estimates(s2, ref)["default"] == [round(f, 3) for f in s["energy_frac_by_class"]]


def test_pre_estimates_n_a_when_no_task():
    s = fixture_summary(slots=0)
    s["last_slot_tasks_success_by_class"] = [[0, 0], [2, 1], [4, 4]]
    p = build_m4_prompt(s, STATS, ref_directive(s), ttl_hint=2)
    state = p.split("\nSTATE\n")[1].split("\nRULES\n")[0]
    assert "n/a" in state and "0.500" in state and "1.000" in state
    assert np.isfinite(len(state))
