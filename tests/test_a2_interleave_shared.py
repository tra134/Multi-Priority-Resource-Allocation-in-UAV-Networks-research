"""Spec 19.7c (f) (A-66), equivalence test (2): ONE shared client, a mid-run budget refusal and an injected 429.

Three runs (3 GRU checkpoints, own env and learner each) share one OpenAICompatClient (fake transport, fake clock, no
network, cache off, retry_429_s = (), p_base_s = 1.0) through IndexedClient(client, shared CallIndex, run_id). The
transport answers a valid directive JSON, except for one scripted HTTP 429; call_cap makes the last calls refused.
Seeds 2000-2002 only (validation). Checked: interleaved order, rotation by round mod n, global_call_index, refusals last,
counter file, fallback_reason labels, per-run results equal to the same run alone with a private client scripted by the
global position of its calls, and G-E4 (viol == 0, reserved_violations == 0, class_first False).
"""

import json

import pytest
from test_a2_interleave_equiv import RUNS, SEEDS, THR, build_run, run_with_timeout, same  # noqa: F401 (skips the module if results/ absent)

from uavmec.control import m4
from uavmec.control.a2_interleave import run_interleaved, run_order
from uavmec.control.a2_log import CallIndex, IndexedClient, annotate_slots
from uavmec.control.llm_client import BudgetRefusal, OpenAICompatClient

GOOD = json.dumps({"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
                   "source": "llm"})
N_RUNS = 3
N_REFUSED = 3  # the last calls of the global order are refused


class FakeTime:
    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def scripted_transport(ft, outcome):
    """outcome(i) -> 'ok' or '429' for the i-th HTTP request actually sent (0-based)."""
    state = {"n": 0}

    def tr(url, headers, payload, timeout):
        i = state["n"]
        state["n"] += 1
        ft.t += 0.1
        if outcome(i) == "429":
            e = OSError("429")
            e.response = type("R", (), {"status_code": 429, "headers": {}})()
            raise e
        return {"model": "m", "choices": [{"message": {"content": GOOD}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440}}

    tr.state = state
    return tr


def make_client(outcome, cap, counter):
    ft = FakeTime()
    tr = scripted_transport(ft, outcome)
    c = OpenAICompatClient("https://example.invalid/v1", "sk-test", "m", transport=tr, clock=ft.clock, sleep=ft.sleep,
                           cache_dir=None, retry_429_s=(), p_base_s=1.0, call_cap=cap, counter_path=counter)
    return c, tr


class Recorder:
    """Outermost wrapper: records (run_id, refused) in global call order; delegates log etc. to the wrapped client."""

    def __init__(self, inner, run_id, order):
        self._inner, self._run_id, self._order = inner, run_id, order

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_inner", "_run_id", "_order"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def complete(self, prompt):
        res = self._inner.complete(prompt)
        self._order.append((self._run_id, isinstance(res, BudgetRefusal)))
        return res


def build_llm_run(i, client):
    env_run = build_run(i, "rule")  # own env + learner + rule fallback
    rule = env_run["fallback"]
    env_run["arbiter"] = m4.M4LLMArbiter(client, rule, reference=None)
    return env_run


def per_run_calls(runs_out):
    """Per run: list of (episode index, slot) of its fired slots, in order."""
    return [[(SEEDS.index(s["seed"]), s) for s in slots if s["fired"]] for _rows, slots in runs_out]


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shared")
    # pass 1: count the calls of the uncapped interleaved pass (no 429, no cap) to place the 429 and the cap
    c0, _ = make_client(lambda i: "ok", None, None)
    ci0 = CallIndex()
    runs0 = [build_llm_run(i, IndexedClient(c0, ci0, i)) for i in range(N_RUNS)]
    run_with_timeout(run_interleaved, runs0, SEEDS)
    total = len(c0.log)
    assert total > N_REFUSED + 4, f"too few LLM calls ({total}) for a meaningful test"
    cap, bad = total - N_REFUSED, (total - N_REFUSED) // 2
    # pass 2: the real test pass
    counter = tmp / "shared.count"
    client, tr = make_client(lambda i: "429" if i == bad else "ok", cap, counter)
    ci, order = CallIndex(), []
    wraps = [IndexedClient(client, ci, i) for i in range(N_RUNS)]
    runs = [build_llm_run(i, Recorder(w, i, order)) for i, w in enumerate(wraps)]
    out = run_with_timeout(run_interleaved, runs, SEEDS)
    annotated = [annotate_slots(slots, wraps[i], i) for i, (_r, slots) in enumerate(out)]
    return {"out": out, "annotated": annotated, "wraps": wraps, "order": order, "cap": cap, "bad": bad,
            "total": total, "counter": counter, "tr": tr, "client": client}


def test_mock_setup_fires_at_least_one_slot_in_each_run(shared):
    """Guard against a vacuous test: every run fires, and the run with the 429 and the refusals is exercised."""
    for i, (_rows, slots) in enumerate(shared["out"]):
        assert sum(1 for s in slots if s["fired"]) > 0, f"run {i} never fired"
    assert shared["total"] > N_REFUSED + 4
    assert any(s["fallback_reason"] == "rate_limit_429" for a in shared["annotated"] for s in a)
    assert any(s["fallback_reason"] == "quota_exhausted" for a in shared["annotated"] for s in a)


def test_sent_requests_follow_run_order_rotation(shared):
    rank = {(k, r): n for n, (k, r) in enumerate(run_order(N_RUNS, len(SEEDS)))}
    assert [r for k, r in run_order(N_RUNS, len(SEEDS)) if k == 1] == [1, 2, 0]
    sent = sorted((s["global_call_index"], r, ep) for r, a in enumerate(shared["annotated"])
                  for ep, s in ((SEEDS.index(x["seed"]), x) for x in a) if s["global_call_index"] is not None)
    ranks = [rank[(ep, r)] for _gi, r, ep in sent]
    assert ranks == sorted(ranks), "sent requests are not in run_order (round k before k+1, rotation k mod 3)"
    # one run's episode is never split by another run's request
    seen = []
    for _gi, r, ep in sent:
        if not seen or seen[-1] != (r, ep):
            seen.append((r, ep))
    assert len(seen) == len(set(seen))


def test_global_call_index_contiguous_and_refusals_none(shared):
    gis = [s["global_call_index"] for a in shared["annotated"] for s in a if s["fired"]]
    sent = sorted(g for g in gis if g is not None)
    assert sent == list(range(len(sent))) and len(sent) == shared["cap"]
    assert sum(g is None for g in gis) == N_REFUSED
    assert all(s["global_call_index"] is None for a in shared["annotated"] for s in a if not s["fired"])


def test_refusals_are_the_last_calls_and_counter_equals_cap(shared):
    order = shared["order"]
    assert len(order) == shared["total"]
    refused = [x[1] for x in order]
    assert refused == [False] * shared["cap"] + [True] * N_REFUSED
    assert shared["counter"].read_text().strip() == str(shared["cap"])
    assert shared["tr"].state["n"] == shared["cap"]  # a refused call never reaches the transport
    assert shared["client"].stats()["budget_refused"] == N_REFUSED
    # the global order of the sent calls matches global_call_index (position in `order` == index)
    pos = {}
    for n, (r, _ref) in enumerate(order):
        pos.setdefault(r, []).append(n)
    for r, a in enumerate(shared["annotated"]):
        got = [s["global_call_index"] for s in a if s["fired"]]
        assert [g for g in got if g is not None] == pos[r][:len(got) - got.count(None)]


def test_fallback_reasons_of_429_and_refused_slots(shared):
    bad = shared["bad"]
    flat = [s for a in shared["annotated"] for s in a if s["fired"]]
    by_gi = {s["global_call_index"]: s for s in flat if s["global_call_index"] is not None}
    assert by_gi[bad]["fallback_reason"] == "rate_limit_429" and by_gi[bad]["cause"] == "infra_429"
    assert [g for g, s in by_gi.items() if s["fallback_reason"] == "rate_limit_429"] == [bad]
    refused = [s for s in flat if s["global_call_index"] is None]
    assert len(refused) == N_REFUSED and all(s["fallback_reason"] == "quota_exhausted" for s in refused)
    assert all(s["cause"] == "budget_cap" for s in refused)
    assert all(s["fallback_reason"] in ("none", "timeout_or_error") for s in flat
               if s["global_call_index"] is not None and s["global_call_index"] != bad)


def test_each_run_equals_the_same_run_alone_with_a_private_scripted_client(shared, tmp_path):
    """The shared client's answers depend only on the global position of a call, which is known per run from the
    wrapper records; a private client scripted with the same per-call outcomes must give identical rows and slots."""
    bad = shared["bad"]
    for i, (rows, slots) in enumerate(shared["out"]):
        gis = [r["global_call_index"] for r in shared["wraps"][i].records]
        sent = [g for g in gis if g is not None]
        script = ["429" if g == bad else "ok" for g in sent]
        c, _tr = make_client(lambda k, script=script: script[k], len(sent), tmp_path / f"alone{i}.count")
        r = build_run(i, "rule")
        arb = m4.M4LLMArbiter(c, r["fallback"], reference=None)
        a_rows, a_slots = m4.run_m4_episodes(r["env"], r["learner"], SEEDS, r["trigger"], arb, r["fallback"])
        assert same(rows, a_rows), f"run {i}: per-episode rows differ from the run alone"
        assert same(slots, a_slots), f"run {i}: slot records differ from the run alone"


def test_per_run_state_seeds_ascending_and_t_abs_continuous(shared):
    for i, (rows, slots) in enumerate(shared["out"]):
        assert [r["seed"] for r in rows] == SEEDS
        assert [s["t_abs"] for s in slots] == list(range(len(slots))), f"run {i}: t_abs not continuous"
        seeds_seq = [s["seed"] for s in slots]
        assert seeds_seq == sorted(seeds_seq)
        assert slots[0]["t"] == 0


def test_g_e4_holds_in_every_run(shared):
    for i, (rows, slots) in enumerate(shared["out"]):
        assert all(r["violations"] == 0 and r["reserved_violations"] == 0 for r in rows), f"run {i}"
        assert all(s["class_first"] is False for s in slots), f"run {i}"
