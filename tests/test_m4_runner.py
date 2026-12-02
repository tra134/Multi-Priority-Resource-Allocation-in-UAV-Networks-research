"""M4 upgrade, spec 19.6b (d), (i) and tests (k)(6), (7), (12), (13): the M4 run loop (one continuous run, runtime
created once, timeout_slots = 1, ceil discard rule) and G-E4 under faults and budget refusals. Mock / fake only."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from uavmec.agents.factory import make_learner
from uavmec.config import load_config
from uavmec.control.arbiter import FaultInjector, MockLLMClient, RuleArbiter
from uavmec.control.llm_client import OpenAICompatClient
from uavmec.control.m4 import FORBIDDEN_RE, HybridTrigger, M4LLMArbiter, run_m4_episodes
from uavmec.env.lin_env import LinMECEnv

TCFG = yaml.safe_load(Path("configs/train_lin2025.yaml").read_text())
SEEDS = [1000, 1001, 1002]
RULE = RuleArbiter(1.5, 0.25, 1, ttl_slots=3, class_first=False)
ALWAYS = HybridTrigger(-1.0, 1e9, 99)  # fires whenever u exists and nothing is active (u > -1)


def setup(**ov):
    e = LinMECEnv(load_config("configs/lin2025_v3_3.yaml", **ov), sic=True, mode="POS")
    return e, make_learner("fast_loop", e, TCFG, fos=False, seed=0)


class Recording(MockLLMClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return super().complete(prompt)


def fired_abs(slots):
    return [10 * SEEDS.index(s["seed"]) + s["t"] for s in slots if s["fired"]]


# ------------------------------------------------------------------------------------------------ continuity (7)
def test_runtime_and_window_are_carried_across_cycles():
    e, lrn = setup()
    rows, slots = run_m4_episodes(e, lrn, SEEDS, ALWAYS, RULE, RULE)
    # rule directive (L = 0, ttl 3): fires at absolute slots 0, 3, 6, 9, 12, ... (not at the start of every cycle)
    assert fired_abs(slots) == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    assert [s["t"] for s in slots if s["seed"] == 1001 and s["fired"]] == [2, 5, 8]
    assert not slots[0]["full"] and not slots[9]["full"] and all(s["full"] for s in slots[10:])
    # the window of the 2nd cycle is not empty at its first slot; in a separate call it is
    _, alone = run_m4_episodes(e, lrn, SEEDS[1:2], ALWAYS, RULE, RULE)
    assert not alone[0]["full"] and slots[10]["full"]
    assert [r["seed"] for r in rows] == SEEDS


def test_runner_refuses_unordered_seed_list():
    e, lrn = setup()
    with pytest.raises(ValueError):
        run_m4_episodes(e, lrn, [1001, 1000], ALWAYS, RULE, RULE)


# ------------------------------------------------------------------------------------------------ latency rule (6)
def run_llm(latency, invalid_rate=0.0, seeds=SEEDS[:1]):
    e, lrn = setup()
    arb = M4LLMArbiter(MockLLMClient(latency, invalid_rate=invalid_rate), RULE, ttl_hint=2,
                       reference=RULE.decide({"n_subcarriers": 4}))
    return run_m4_episodes(e, lrn, seeds, ALWAYS, arb, RULE)


def test_1000ms_accepted_at_t_plus_1_with_source_llm_edf():
    rows, slots = run_llm(1.0)
    assert slots[0]["source"] == "default" and slots[1]["source"] == "llm"
    assert rows[0]["n_fallbacks"] == 0 and all(s["class_first"] is False for s in slots)


def test_1001ms_is_discarded_and_rule_applied_at_t_plus_1():
    rows, slots = run_llm(1.001)
    assert slots[0]["source"] == "default" and slots[1]["source"] == "fallback_rule"
    assert rows[0]["n_fallbacks"] == rows[0]["n_calls"] > 0
    # pending fallback blocks a second trigger: calls at t = 0, 4, 8 (rule ttl 3, effective from t + 1)
    assert [s["t"] for s in slots if s["fired"]] == [0, 4, 8]


def test_invalid_json_falls_back_at_t_plus_L():
    _rows, slots = run_llm(0.4, invalid_rate=1.0)  # L = 1
    assert slots[0]["source"] == "default" and slots[1]["source"] == "fallback_rule"
    _rows0, slots0 = run_llm(0.0, invalid_rate=1.0)  # L = 0: the fallback applies in the same slot
    assert slots0[0]["source"] == "fallback_rule"


def test_timeout_2500ms_falls_back_at_t_plus_1():
    e, lrn = setup()
    inj = FaultInjector(MockLLMClient(0.5), timeout_rate=1.0)
    arb = M4LLMArbiter(inj, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
    _rows, slots = run_m4_episodes(e, lrn, SEEDS[:1], ALWAYS, arb, RULE)
    assert slots[0]["source"] == "default" and slots[1]["source"] == "fallback_rule"


# ------------------------------------------------------------------------------------------------ causes per slot
def causes(slots):
    return [s["cause"] for s in slots if s["fired"]]


def test_slot_cause_none_when_no_call_and_discard_and_invalid_json():
    _r, slots = run_llm(1.001)
    assert all(s["cause"] is None for s in slots if not s["fired"]) and set(causes(slots)) == {"discard"}
    _r, slots = run_llm(0.4, invalid_rate=1.0)
    assert set(causes(slots)) == {"invalid_json"}
    _r, slots = run_llm(0.4)
    assert set(causes(slots)) == {"ok"}


@pytest.mark.parametrize("exc,want", [(TimeoutError("slow"), "infra_timeout"), (RuntimeError("500"), "infra_other"),
                                      ("429", "infra_429")])
def test_slot_cause_infrastructure_from_client_log(exc, want, tmp_path):
    if exc == "429":
        exc = OSError("429")
        exc.response = type("R", (), {"status_code": 429})()

    def tr(url, headers, payload, timeout):
        raise exc

    clk = iter(x * 0.1 for x in range(10**6))
    c = OpenAICompatClient("https://example.invalid/v1", "k", "m", transport=tr, clock=lambda: next(clk),
                           sleep=lambda s: None)
    e, lrn = setup()
    arb = M4LLMArbiter(c, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
    _rows, slots = run_m4_episodes(e, lrn, SEEDS[:1], ALWAYS, arb, RULE)
    assert set(causes(slots)) == {want}


def test_slot_cause_budget_cap(tmp_path):
    e, lrn = setup()
    client, _T = fake_client(0, tmp_path)
    arb = M4LLMArbiter(client, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
    _rows, slots = run_m4_episodes(e, lrn, SEEDS[:1], ALWAYS, arb, RULE)
    assert set(causes(slots)) == {"budget_cap"}


def test_rule_arbiter_slots_have_no_call_cause():
    e, lrn = setup()
    _r, slots = run_m4_episodes(e, lrn, SEEDS[:1], ALWAYS, RULE, RULE)
    assert all(s["cause"] is None for s in slots)


# ------------------------------------------------------------------------------------------------ G-E4 (12)
def fake_client(cap, tmp_path):
    class T:
        calls = 0

        def __call__(self, url, headers, payload, timeout):
            T.calls += 1
            ans = {"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [3], "class_first": True, "ttl_slots": 2,
                   "source": "llm"}
            return {"model": "m", "choices": [{"message": {"content": json.dumps(ans)}}], "usage": {}}

    clk = iter(x * 0.1 for x in range(10**6))
    c = OpenAICompatClient("https://example.invalid/v1", "k", "m", transport=T(), clock=lambda: next(clk),
                           sleep=lambda s: None, counter_path=tmp_path / "n.count", call_cap=cap)
    return c, T


def test_g_e4_under_fault_injector_full_episodes():
    e, lrn = setup()
    inj = FaultInjector(MockLLMClient(0.5), timeout_rate=0.25, invalid_rate=0.25, seed=0)
    arb = M4LLMArbiter(inj, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
    rows, slots = run_m4_episodes(e, lrn, SEEDS, ALWAYS, arb, RULE)
    assert all(r["violations"] == 0 and r["reserved_violations"] == 0 for r in rows)
    assert all(s["class_first"] is False for s in slots) and sum(r["n_calls"] for r in rows) > 3


def test_g_e4_under_budget_cap_refusals(tmp_path):
    e, lrn = setup()
    client, T = fake_client(2, tmp_path)
    arb = M4LLMArbiter(client, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
    rows, slots = run_m4_episodes(e, lrn, SEEDS, ALWAYS, arb, RULE)
    assert T.calls == 2 and client.stats()["budget_refused"] > 0
    assert sum(r["n_refused"] for r in rows) == client.stats()["budget_refused"]
    assert sum(r["n_calls"] for r in rows) == 2 + client.stats()["budget_refused"]
    assert all(r["violations"] == 0 and r["reserved_violations"] == 0 for r in rows)
    assert all(s["class_first"] is False for s in slots)
    assert "fallback_rule" in {s["source"] for s in slots}  # the refusal is answered by the rule
    assert client.stats()["failures"] == 0 and client.stats()["http_429_failures"] == 0


# ------------------------------------------------------------------------------------------------ OOD blindness (13)
class NoOod:
    """Same environment, but the ground-truth key is removed from every info dict (metrics-only key)."""

    def __init__(self, env):
        self._e = env

    def __getattr__(self, n):
        return getattr(self._e, n)

    def reset(self, seed=None):
        o, info = self._e.reset(seed=seed)
        info.pop("ood", None)
        return o, info

    def step(self, a):
        r = self._e.step(a)
        r[4].pop("ood", None)
        return r


@pytest.mark.parametrize("scenario", ["emergency_surge", "cpu_drop", "load_concentration"])
def test_trigger_and_prompt_identical_with_and_without_ood_key(scenario):
    runs = []
    for strip in (False, True):
        e, lrn = setup(ood_scenario=scenario)
        rec = Recording(0.5)
        arb = M4LLMArbiter(rec, RULE, ttl_hint=2, reference=RULE.decide({"n_subcarriers": 4}))
        env = NoOod(e) if strip else e
        rows, slots = run_m4_episodes(env, lrn, SEEDS, HybridTrigger(0.0, 0.0, 1), arb, RULE)
        runs.append((rec.prompts, [(s["fired"], s["u"], s["v"], s["k"], s["source"]) for s in slots],
                     [r["ws"] for r in rows], [r["window_success_E"] for r in rows]))
    assert runs[0][0] == runs[1][0] and len(runs[0][0]) > 0
    assert runs[0][1] == runs[1][1] and runs[0][2] == runs[1][2]
    assert all(FORBIDDEN_RE.search(p) is None for p in runs[0][0])
    assert not any(re.search(r"\bood\b", p, re.IGNORECASE) for p in runs[0][0])
    # the ground-truth label is metrics only: it exists in the window metric of the run that can see it
    assert all(np.isnan(x) for x in runs[1][3])
