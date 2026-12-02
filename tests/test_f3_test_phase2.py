"""scripts/f3_test.py phase 2 (arm A2): client factory, 12-run builder and runner (spec 19.7c (a)-(h), 19.7d, A-64..A-71).
Written before the code. Validation seeds 2000-2001 only (never 8000-8099); fake transport only (no network, no real
endpoint, no .env of the repo, no real key); output only under tmp_path.

API under test (module scripts/f3_test.py), to be written at the top of the module:
  make_a2_client(env_file, counter_path, transport=None) -> OpenAICompatClient
      reads LLM_BASE_URL / LLM_API_KEY / LLM_MODEL of env_file (OpenAICompatClient.from_env) with EXACTLY the 19.7c
      settings: retry_429_s=(), backoff_base_s=None, p_base_s=1.0, p_max_s=8.0, halve_after=5, call_cap=2500,
      counter_path=counter_path, cache_dir=None, timeout_s=2.5 (max_tokens 200, temperature 0.0 are the defaults).
      Raises (ValueError or PreflightError, message without the key) if client.model != "qwen/qwen3.8-27b" (A-70).
      Sends no request. The tests lower client.call_cap / replace client.sleep AFTER construction.
  build_a2_runs(client, call_index, *, checkpoints=None, thresholds_path=None, rule_conf=None, select=None)
      -> list of run dicts, base order mode outer (nominal, O1, O2, O3), checkpoint inner (0, 1, 2) = 12 runs; `select`
      (list of indices into that base list, default all) is the reduced-run parameter for tests; checkpoints, thresholds
      and rule_conf default to the frozen ones (module constants). Each dict has the keys of build_run (env, learner,
      trigger, arbiter, fallback) plus run_id (unique str), checkpoint (f3_reselect.norm_run), mode (CLI key),
      client (IndexedClient(client, call_index, run_id)). arbiter is an m4.M4LLMArbiter around that IndexedClient whose
      `rule` is `fallback` (ONE selected rule object, reference None); trigger is the A1 trigger of the checkpoint;
      one env and one learner per run.
  run_phase2(out_dir, seeds, client, phase1_dir, runs=None, call_index=None, git=None) -> manifest dict
      (phase1_dir: required, the gate of 19.7d is checked with the other refusals)
      git: None (query the repository) or a dict {"dirty": bool, "head": str, "frozen": str}. Refuses with
      PreflightError, before creating anything and before any request: dirty tracked tree; head != frozen; out_dir
      exists; client.counter_path exists. runs=None builds all 12 (then call_index is created inside). Writes
      out_dir/{per_episode.csv, slots.csv, llm_calls.csv, manifest.json}; manifest.json is written at start with
      completed False and rewritten at the end with completed True (no resume: a crash leaves False).
      Does NOT check the seeds (main() calls check_test_seeds)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CKS = [f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
THR = ROOT / "results/m4_thresholds_2026-12-02_frozen/thresholds.json"
SEL = ROOT / "results/f3_reselect_2026-12-02"
HAVE = all((ROOT / c / "final.pt").exists() for c in CKS) and THR.exists() and (SEL / "rule/selection_rule.json").exists()
needs_ck = pytest.mark.skipif(not HAVE, reason="results/ checkpoints or thresholds absent")
SEEDS = [2000, 2001]
MODEL = "qwen/qwen3.8-27b"
KEY = "sk-test-SECRET-987"
# GOOD is accepted by the real validator (arbiter.validate_directive: 3 caps in [0, 2.5], <= M-1 distinct reserved ids,
# bool class_first, int ttl >= 1, source in SOURCES, exactly these 5 fields). INVALID is valid JSON the validator rejects.
GOOD = json.dumps({"alpha_cap": [2.5, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
                   "source": "llm"})
INVALID = json.dumps({"alpha_cap": [3.0, 1.0, 0.5], "reserved_subcarriers": [], "class_first": False, "ttl_slots": 3,
                      "source": "llm"})  # a_E 3.0 > 2.5
# Real llm_client log record fields (non-cached entries): ok -> served_model, prompt_tokens, completion_tokens,
# total_tokens, latency_s + the common ones; failure / refusal -> the common ones + latency_s.
LOG_FIELDS = {"served_model", "prompt_tokens", "completion_tokens", "total_tokens", "latency_s", "p_s", "streak",
              "cached", "error", "http_status", "wait_s", "retries", "key", "inference_latency_ms",
              "rate_limit_wait_ms"}
CLEAN = {"dirty": False, "head": "abc123", "frozen": "abc123"}


@pytest.fixture(scope="module")
def f3t():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("f3_test", ROOT / "scripts" / "f3_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Transport:
    """Fake HTTP transport. script: list of 'ok' | '429' | '500' | 'bad' (200, text not JSON) | 'invalid' (200, JSON
    the validator rejects); the last one repeats. dur: if given, a fake clock (self.now) advances by dur per request, so
    the client measures latency = dur (use c.clock = tr.clock). Never touches a network."""

    def __init__(self, script=("ok",), dur=None):
        self.script, self.calls, self.dur, self.now = list(script), 0, dur, 0.0

    def clock(self):
        return self.now

    def __call__(self, url, headers, payload, timeout):
        assert url.startswith("https://example.invalid"), url
        kind = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if self.dur is not None:
            self.now += self.dur
        if kind in ("429", "500"):
            e = OSError(kind)
            e.response = type("R", (), {"status_code": int(kind), "headers": {}})()
            raise e
        text = {"bad": "not json at all", "invalid": INVALID}.get(kind, GOOD)
        return {"model": MODEL, "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 40, "total_tokens": 440}}


def env_file(tmp_path, model=MODEL):
    p = tmp_path / "fake.env"
    p.write_text(f"LLM_BASE_URL=https://example.invalid/v1\nLLM_API_KEY={KEY}\nLLM_MODEL={model}\n")
    return p


def client(f3t, tmp_path, script=("ok",), cap=None, name="counter.txt", dur=None):
    tr = Transport(script, dur)
    c = f3t.make_a2_client(env_file(tmp_path), tmp_path / name, transport=tr)
    c.sleep = lambda dt: None  # pacing waits are not slept in tests (the waits themselves are tested elsewhere)
    if dur is not None:
        c.clock = tr.clock
    if cap is not None:
        c.call_cap = cap
    return c, tr


def always_fire():
    from uavmec.control import m4

    return m4.HybridTrigger(float("nan"), -1.0, 1, inert={"u"})  # v > -1 on every full window: fires when no directive


def runs3(f3t, c, fire=True):
    from uavmec.control.a2_log import CallIndex

    ci = CallIndex()
    conf = json.loads((SEL / "rule/selection_rule.json").read_text())["choice"]
    runs = f3t.build_a2_runs(c, ci, checkpoints=[str(ROOT / k) for k in CKS], thresholds_path=THR, rule_conf=conf,
                             select=[0, 1, 2])
    if fire:
        for r in runs:
            r["trigger"] = always_fire()
    return runs, ci


def p1_dir(tmp_path, name="p1", **over):
    """A phase-1 folder with a valid manifest (completed, g_e4 safe, CLEAN head, SEEDS); `over` overrides keys, a value
    of None deletes the key; name 'missing' creates nothing."""
    d = tmp_path / name
    if name == "missing":
        return d
    d.mkdir()
    m = {"git_commit": CLEAN["head"], "seeds": SEEDS, "completed": True, "g_e4": "safe"}
    for k, v in over.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    (d / "manifest.json").write_text(json.dumps(m, indent=2))
    return d


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def phase2(f3t, tmp_path, script=("ok",), cap=None, fire=True, dur=None):
    c, tr = client(f3t, tmp_path, script, cap, dur=dur)
    runs, ci = runs3(f3t, c, fire)
    out = tmp_path / "out"
    man = f3t.run_phase2(out, SEEDS, c, p1_dir(tmp_path), runs=runs, call_index=ci, git=CLEAN)
    return c, tr, out, man


# ------------------------------------------------------------------------------------------------ client settings
def test_make_a2_client_has_exactly_the_196_settings(f3t, tmp_path):
    from uavmec.control.llm_client import OpenAICompatClient

    tr = Transport()
    c = f3t.make_a2_client(env_file(tmp_path), tmp_path / "ctr.txt", transport=tr)
    assert isinstance(c, OpenAICompatClient) and tr.calls == 0
    assert c.retry_429 == () and c._waits == ()  # no retry, no back-off (19.7c (b))
    assert (c.p_base, c.p_max, c.halve_after) == (1.0, 8.0, 5) and c._p == 1.0 and c.min_interval == 0.0  # (c)
    assert c.call_cap == 2500 and Path(c.counter_path) == tmp_path / "ctr.txt"
    assert c.cache_dir is None and c.timeout == 2.5 and c.url == "https://example.invalid/v1/chat/completions"
    assert c.max_tokens == 200 and c.temperature == 0.0 and c.model == MODEL  # A-70
    assert c.lock_path is None or Path(c.lock_path).parent == tmp_path  # a lock, if any, is next to the counter
    assert not (tmp_path / "ctr.txt").exists()  # the counter file is created by the first request only


def test_wrong_model_is_refused_without_printing_the_key(f3t, tmp_path, capsys):
    with pytest.raises((ValueError, f3t.PreflightError)) as ei:
        f3t.make_a2_client(env_file(tmp_path, model="other/model"), tmp_path / "ctr.txt", transport=Transport())
    out = capsys.readouterr()
    assert KEY not in str(ei.value) and KEY not in out.out and KEY not in out.err
    assert "qwen/qwen3.8-27b" in str(ei.value) or "model" in str(ei.value).lower()
    assert not (tmp_path / "ctr.txt").exists()


# ------------------------------------------------------------------------------------------------ run builder
@needs_ck
def test_build_a2_runs_gives_12_runs_in_base_order(f3t, tmp_path):
    from uavmec.control import m4
    from uavmec.control.a2_log import IndexedClient

    c, _ = client(f3t, tmp_path)
    runs, _ci = runs3(f3t, c, fire=False)  # 3 runs via select, structure checked below on all 12 via the full builder
    assert [r["mode"] for r in runs] == ["nominal"] * 3 and len({r["run_id"] for r in runs}) == 3
    from uavmec.control.a2_log import CallIndex

    conf = json.loads((SEL / "rule/selection_rule.json").read_text())["choice"]
    full = f3t.build_a2_runs(c, CallIndex(), checkpoints=[str(ROOT / k) for k in CKS], thresholds_path=THR,
                             rule_conf=conf)
    assert len(full) == 12 and len({r["run_id"] for r in full}) == 12
    assert [r["mode"] for r in full] == ["nominal"] * 3 + ["O1"] * 3 + ["O2"] * 3 + ["O3"] * 3  # mode outer
    cks = [r["checkpoint"] for r in full]
    assert cks[:3] == cks[3:6] == cks[6:9] == cks[9:] == CKS  # checkpoint inner, in the order 0, 1, 2
    for r in full:  # the A1 trigger of the checkpoint (per-checkpoint thresholds)
        ref = m4.trigger_from_thresholds(THR, r["checkpoint"])
        got = r["trigger"]
        assert isinstance(got, m4.HybridTrigger) and got.inert == ref.inert
        assert (got.tau_u, got.tau_v, got.tau_k) == pytest.approx((ref.tau_u, ref.tau_v, ref.tau_k), nan_ok=True)
    assert len({id(r["env"]) for r in full}) == 12 and len({id(r["learner"]) for r in full}) == 12
    for r in full:
        assert isinstance(r["client"], IndexedClient) and r["client"].run_id == r["run_id"]
        assert isinstance(r["arbiter"], m4.M4LLMArbiter) and r["arbiter"].client is r["client"]
        assert r["arbiter"].rule is r["fallback"] and r["arbiter"].reference is None  # ONE selected rule object
        assert r["client"]._client is c  # only the client is shared


# ------------------------------------------------------------------------------------------------ refusals
def _refuse(f3t, tmp_path, *, git=CLEAN, make_out=False, make_counter=False, p1=None):
    c, tr = client(f3t, tmp_path)
    out = tmp_path / "out"
    if make_out:
        out.mkdir()
    if make_counter:
        Path(c.counter_path).write_text("0")
    with pytest.raises(f3t.PreflightError):
        f3t.run_phase2(out, SEEDS, c, p1_dir(tmp_path) if p1 is None else p1, runs=[], call_index=None, git=git)
    assert tr.calls == 0
    return out, c


def test_refuses_dirty_tree(f3t, tmp_path):
    out, c = _refuse(f3t, tmp_path, git={"dirty": True, "head": "a", "frozen": "a"})
    assert not out.exists() and not Path(c.counter_path).exists()


def test_refuses_head_not_f3_frozen(f3t, tmp_path):
    out, c = _refuse(f3t, tmp_path, git={"dirty": False, "head": "a", "frozen": "b"})
    assert not out.exists() and not Path(c.counter_path).exists()


def test_refuses_existing_out_dir(f3t, tmp_path):
    out, _ = _refuse(f3t, tmp_path, make_out=True)
    assert list(out.iterdir()) == []  # untouched


def test_refuses_existing_counter_path(f3t, tmp_path):
    out, c = _refuse(f3t, tmp_path, make_counter=True)
    assert not out.exists() and Path(c.counter_path).read_text() == "0"


# ------------------------------------------------------------------------------------------------ runs with a fake transport
def called_slots(sl):
    return [r for r in sl if r["global_call_index"] != ""]


def is_fired(r):
    return r["fired"] in ("True", "true", "1")


@needs_ck
def test_files_columns_and_counts(f3t, tmp_path):
    c, _tr, out, man = phase2(f3t, tmp_path)
    assert {p.name for p in out.iterdir()} >= {"per_episode.csv", "slots.csv", "llm_calls.csv", "manifest.json"}
    ep = read_csv(out / "per_episode.csv")
    assert len(ep) == 3 * len(SEEDS) and {r["arm"] for r in ep} == {"A2"}
    # real run_m4_episodes row keys + the annotations of f3_test
    assert {"arm", "run_id", "checkpoint", "mode", "seed", "ws", "success_E", "success_I", "success_N", "miss_E", "n_E",
            "violations", "reserved_violations", "n_directive_slots", "n_triggers", "n_calls", "n_refused",
            "n_fallbacks", "window_success_E", "window_n_E"} <= set(ep[0])
    assert {r["mode"] for r in ep} == {"nominal"} and sorted({int(r["seed"]) for r in ep}) == SEEDS
    sl = read_csv(out / "slots.csv")
    # real slot-record keys of run_m4_episodes + annotate_slots
    assert {"run_id", "global_call_index", "fallback_reason", "cause", "seed", "t", "t_abs", "u", "v", "k", "full",
            "fired", "comp_u", "comp_v", "comp_k", "source", "class_first"} <= set(sl[0])
    n_slots = f3t.make_env("nominal").cfg.n_slots
    assert len(sl) == len(ep) * n_slots and {r["run_id"] for r in sl} == {r["run_id"] for r in ep}
    n_fired = sum(is_fired(r) for r in sl)
    assert n_fired > 0 and n_fired == len(called_slots(sl))  # every fired slot has a call index (nothing refused)
    assert sum(int(r["n_calls"]) for r in ep) == n_fired
    calls = read_csv(out / "llm_calls.csv")
    assert LOG_FIELDS <= set(calls[0])  # the real client log record fields, as written
    m = json.loads((out / "manifest.json").read_text())
    for k in ("completed", "counter_final", "calls_made", "calls_refused", "p_base_s", "p_max_s", "halve_after",
              "call_cap", "final_p_s", "doublings", "halvings", "http_status_hist", "not_measured", "infra_fraction",
              "model", "cache_dir", "max_tokens", "temperature", "run_order", "git"):
        assert k in m, k
    assert m["completed"] is True and m == json.loads(json.dumps(man))
    assert (m["p_base_s"], m["p_max_s"], m["halve_after"], m["call_cap"]) == (1.0, 8.0, 5, 2500)
    assert m["model"] == MODEL and m["cache_dir"] is None and (m["max_tokens"], m["temperature"]) == (200, 0.0)
    assert len(m["run_order"]) == 3 and m["git"]["head"] == CLEAN["head"]
    # all successes: no 429, p stays at base; no slot is labelled as a fallback (the fake answer is valid)
    assert m["doublings"] == 0 and m["final_p_s"] == 1.0 and m["http_status_hist"] == {} and m["halvings"] == 0
    assert m["not_measured"] is False and m["infra_fraction"] == 0.0
    assert {r["fallback_reason"] for r in sl} == {"none"} and {r["cause"] for r in called_slots(sl)} == {"ok"}
    assert all(r["source"] != "fallback_rule" for r in sl)
    for f in out.iterdir():  # the key is never written
        assert KEY not in f.read_text()
    assert KEY not in repr(c) and KEY not in json.dumps(man)


@needs_ck
def test_counter_file_equals_requests_sent(f3t, tmp_path):
    c, tr, out, m = phase2(f3t, tmp_path)
    n = int(Path(c.counter_path).read_text())
    assert n == tr.calls > 0 and m["counter_final"] == n == m["calls_made"] and m["calls_refused"] == 0
    assert len(read_csv(out / "llm_calls.csv")) == n == len(c.log)  # cache off, no retry: one request per call
    idx = sorted(int(r["global_call_index"]) for r in called_slots(read_csv(out / "slots.csv")))
    assert idx == list(range(n))  # global indices 0..n-1, each once


@needs_ck
def test_interleaved_order_of_calls_rotates(f3t, tmp_path):
    # the slot window (W 10) is full only after 10 slots = one episode, so no call happens in round 0
    seeds = [2000, 2001, 2002]  # validation seeds; rounds 1 and 2 must call
    c, _tr = client(f3t, tmp_path)
    runs, ci = runs3(f3t, c)
    out = tmp_path / "out"
    m = f3t.run_phase2(out, seeds, c, p1_dir(tmp_path, seeds=seeds), runs=runs, call_index=ci, git=CLEAN)
    ids = m["run_order"]  # base order of run_ids
    n = len(ids)
    assert n == 3 and len(set(ids)) == 3
    called = sorted((int(r["global_call_index"]), seeds.index(int(r["seed"])), ids.index(r["run_id"]))
                    for r in called_slots(read_csv(out / "slots.csv")))
    assert {rnd for _, rnd, _ in called} >= {1, 2}  # not vacuous: calls in rounds 1 and 2
    for rnd in sorted({rnd for _, rnd, _ in called}):
        seq = []  # the runs in order of their first call of this round
        for _, r_, run in called:
            if r_ == rnd and run not in seq:
                seq.append(run)
        assert seq[0] == rnd % n  # the first run that calls is the earliest in the order starting at run rnd % n
        if rnd >= 1:
            assert seq == [(rnd + k) % n for k in range(n)]  # the full per-round order is the rotation
    rounds = [rnd for _, rnd, _ in called]
    assert rounds == sorted(rounds)  # episodes of round r+1 never call before round r is done


@needs_ck
def test_all_429_gives_rate_limit_labels_pacing_and_hist(f3t, tmp_path):
    _c, tr, out, m = phase2(f3t, tmp_path, script=("429",))
    sl = read_csv(out / "slots.csv")
    called = called_slots(sl)
    assert len(called) >= 3 and all(r["cause"] == "infra_429" and r["fallback_reason"] == "rate_limit_429" for r in called)
    assert all(r["fallback_reason"] == "none" for r in sl if not is_fired(r))
    assert tr.calls == len(called) == m["calls_made"]  # no retry after a 429
    assert m["doublings"] == 3 and m["final_p_s"] == 8.0 and m["halvings"] == 0  # 1 -> 2 -> 4 -> 8, no count at max
    assert m["http_status_hist"] == {"429": tr.calls}
    assert m["not_measured"] is True and m["infra_fraction"] == 1.0
    log = read_csv(out / "llm_calls.csv")
    assert [float(r["p_s"]) for r in log[:4]] == [1.0, 2.0, 4.0, 8.0] and {r["http_status"] for r in log} == {"429"}


@needs_ck
def test_single_429_labels_only_that_slot(f3t, tmp_path):
    _c, tr, out, m = phase2(f3t, tmp_path, script=("429", "ok"))
    sl = read_csv(out / "slots.csv")
    assert len(called_slots(sl)) > 1  # not vacuous: other calls exist and are answered
    rl = [r for r in sl if r["fallback_reason"] == "rate_limit_429"]
    assert len(rl) == 1 and rl[0]["global_call_index"] == "0" and rl[0]["cause"] == "infra_429"
    assert all(r["fallback_reason"] == "none" for r in sl if r is not rl[0])  # the fake answer is valid: no other label
    assert {r["cause"] for r in called_slots(sl) if r is not rl[0]} == {"ok"}
    assert m["http_status_hist"] == {"429": 1} and m["doublings"] == 1 and m["calls_made"] == tr.calls
    assert m["not_measured"] is False and m["infra_fraction"] == pytest.approx(1 / tr.calls)


@needs_ck
@pytest.mark.parametrize("kind", ["bad", "invalid"])  # non-JSON text / JSON the validator rejects (a_E 3.0 > 2.5)
def test_ok_but_invalid_answer_is_invalid_json_not_infrastructure(f3t, tmp_path, kind):
    _c, tr, out, m = phase2(f3t, tmp_path, script=(kind,))
    sl = read_csv(out / "slots.csv")
    called = called_slots(sl)
    assert called and all(r["cause"] == "invalid_json" and r["fallback_reason"] == "timeout_or_error" for r in called)
    assert all(r["fallback_reason"] == "none" for r in sl if not is_fired(r))
    assert m["infra_fraction"] == 0.0 and m["not_measured"] is False  # an LLM outcome, not infrastructure
    assert m["http_status_hist"] == {} and m["doublings"] == 0 and m["final_p_s"] == 1.0
    assert tr.calls == len(called)  # a request was sent and answered: one request per call, success for the streak
    assert m["halvings"] == 0 and m["calls_refused"] == 0
    ep = read_csv(out / "per_episode.csv")
    assert sum(int(r["n_fallbacks"]) for r in ep) == len(called)


@needs_ck
def test_late_answer_is_discard_not_infrastructure(f3t, tmp_path):
    _c, _tr, out, m = phase2(f3t, tmp_path, dur=1.5)  # measured latency 1.5 s > 1000 ms rule, below the 2.5 s timeout
    sl = read_csv(out / "slots.csv")
    called = called_slots(sl)
    assert called and all(r["cause"] == "discard" and r["fallback_reason"] == "timeout_or_error" for r in called)
    assert m["infra_fraction"] == 0.0 and m["not_measured"] is False and m["http_status_hist"] == {}


@needs_ck
def test_not_measured_fraction_definition_and_strict_threshold(f3t, tmp_path):
    c, tr, _out, m = phase2(f3t, tmp_path, script=("429", "ok", "ok") * 400)
    assert tr.calls > 6
    exp = sum(e["error"] is not None for e in c.log) / sum(not e["cached"] and e["error"] != "budget_cap" for e in c.log)
    assert 0.3 < exp < 0.5 and m["infra_fraction"] == pytest.approx(exp) and m["not_measured"] is False
    (tmp_path / "b").mkdir()
    c2, _tr2, _out2, m2 = phase2(f3t, tmp_path / "b", script=("429", "429", "ok") * 400)
    exp2 = sum(e["error"] is not None for e in c2.log) / len(c2.log)
    assert exp2 > 0.5 and m2["infra_fraction"] == pytest.approx(exp2) and m2["not_measured"] is True  # strictly above


@needs_ck
def test_cap_gives_quota_exhausted_and_no_extra_request(f3t, tmp_path):
    c, tr, out, m = phase2(f3t, tmp_path, cap=2)
    sl = read_csv(out / "slots.csv")
    q = [r for r in sl if r["fallback_reason"] == "quota_exhausted"]
    assert q and all(r["cause"] == "budget_cap" and r["global_call_index"] == "" for r in q)  # refused: no index
    assert tr.calls == 2 == int(Path(c.counter_path).read_text()) == m["counter_final"] == m["calls_made"]
    assert m["calls_refused"] == len(q) == sum(e["error"] == "budget_cap" for e in c.log) and m["call_cap"] == 2
    assert sorted(int(r["global_call_index"]) for r in called_slots(sl)) == [0, 1]
    assert all(r["fallback_reason"] == "none" for r in called_slots(sl))  # the two real requests were answered
    assert all(r["fallback_reason"] == "none" for r in sl if r["cause"] != "budget_cap")
    assert len(read_csv(out / "llm_calls.csv")) == 2 + len(q)  # refusals are logged, never sent
    assert m["http_status_hist"] == {}  # refusals are not failed requests
    assert m["not_measured"] is False and m["infra_fraction"] == 0.0  # budget_cap is not in numerator or denominator
    assert m["doublings"] == 0 and m["final_p_s"] == 1.0  # a refused call changes nothing


@needs_ck
def test_not_measured_computed_and_stored_for_non_429_errors(f3t, tmp_path):
    _c, tr, out, m = phase2(f3t, tmp_path, script=("500",))
    sl = read_csv(out / "slots.csv")
    assert called_slots(sl) and {r["cause"] for r in called_slots(sl)} == {"infra_other"}
    assert {r["fallback_reason"] for r in called_slots(sl)} == {"timeout_or_error"}
    assert m["http_status_hist"] == {"500": tr.calls} and m["doublings"] == 0 and m["final_p_s"] == 1.0
    assert m["infra_fraction"] == 1.0 and m["not_measured"] is True


@needs_ck
def test_crash_leaves_completed_false_and_no_resume(f3t, tmp_path):
    c, tr = client(f3t, tmp_path)
    runs, ci = runs3(f3t, c)
    boom = runs[1]["learner"]
    orig = boom.act
    state = {"n": 0}

    def act(*a, **k):
        state["n"] += 1
        if state["n"] > 15:  # mid second episode (10 slots each; 20 calls in all)
            raise RuntimeError("boom")
        return orig(*a, **k)

    boom.act = act
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="boom"):
        f3t.run_phase2(out, SEEDS, c, p1_dir(tmp_path), runs=runs, call_index=ci, git=CLEAN)
    m = json.loads((out / "manifest.json").read_text())
    assert m["completed"] is False
    n_sent = tr.calls
    assert n_sent == int(Path(c.counter_path).read_text())  # the counter keeps what was spent
    runs2, ci2 = runs3(f3t, c)
    with pytest.raises(f3t.PreflightError):  # the folder exists and the counter file exists: nothing is resumed
        f3t.run_phase2(out, SEEDS, c, tmp_path / "p1", runs=runs2, call_index=ci2, git=CLEAN)
    assert tr.calls == n_sent and json.loads((out / "manifest.json").read_text())["completed"] is False


# ------------------------------------------------------------------------------------------------ phase-1 gate (19.7d)
def test_phase1_manifest_stores_g_e4(f3t, tmp_path):
    """run_phase1 writes g_e4 into its manifest (the phase-2 gate reads it), also in the failure case."""
    def runner(job, seeds):
        rows = [{"arm": job[0], "mode": "nominal", "checkpoint": job[2], "seed": s, "violations": 0,
                 "reserved_violations": 0} for s in seeds]
        return rows, []

    def git(args):
        return {"status": "", "rev-parse": "a" * 40 + "\n"}[args[0]]

    ck = CKS[0]
    kw = {"seeds": SEEDS, "jobs": [("A1", "O1", ck)], "git": git, "check_seeds": False, "thresholds_path": THR}
    f3t.run_phase1(out_dir=tmp_path / "ok", job_runner=runner, **kw)
    assert json.loads((tmp_path / "ok/manifest.json").read_text())["g_e4"] == "safe"

    def boom(job, seeds):
        raise RuntimeError("x")

    f3t.run_phase1(out_dir=tmp_path / "bad", job_runner=boom, **kw)
    assert json.loads((tmp_path / "bad/manifest.json").read_text())["g_e4"] == "unknown"


BAD_P1 = [("missing", {}), ("incomplete", {"completed": False}), ("unsafe", {"g_e4": "unsafe"}),
          ("unknown", {"g_e4": "unknown"}), ("nokey", {"g_e4": None}), ("commit", {"git_commit": "zzz"}),
          ("seeds", {"seeds": [2000]}), ("seeds8", {"seeds": list(range(8000, 8100))})]


@pytest.mark.parametrize("name,over", BAD_P1, ids=[n for n, _ in BAD_P1])
def test_gate_refuses_bad_phase1(f3t, tmp_path, name, over, monkeypatch):
    built = []
    monkeypatch.setattr(f3t, "build_a2_runs", lambda *a, **k: built.append(1) or [])
    d = p1_dir(tmp_path, name if name == "missing" else "p1", **over)
    out, c = _refuse(f3t, tmp_path, p1=d)
    assert not out.exists() and not Path(c.counter_path).exists() and not built


def test_gate_refuses_corrupt_phase1_manifest(f3t, tmp_path):
    d = tmp_path / "p1"
    d.mkdir()
    (d / "manifest.json").write_text("{not json")
    out, _c = _refuse(f3t, tmp_path, p1=d)
    assert not out.exists()


@needs_ck
def test_valid_phase1_proceeds_and_is_recorded(f3t, tmp_path):
    import hashlib

    _c, _tr, out, m = phase2(f3t, tmp_path)
    d = tmp_path / "p1"
    sha = hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
    assert m["phase1_dir"] == str(d) and m["phase1_manifest_sha256"] == sha
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["phase1_dir"] == str(d) and on_disk["phase1_manifest_sha256"] == sha


# ------------------------------------------------------------------------------------------------ guards on the phase-2 path
@needs_ck
def test_env_without_reserved_violations_aborts_run(f3t, tmp_path):
    c, _tr = client(f3t, tmp_path)
    runs, ci = runs3(f3t, c)
    env = runs[0]["env"]
    orig = env.step

    def step(*a, **k):
        o = orig(*a, **k)
        info = {x: y for x, y in o[4].items() if x != "reserved_violations"}
        return (*o[:4], info)

    env.step = step
    with pytest.raises(RuntimeError, match="reserved_violations"):
        f3t.run_phase2(tmp_path / "out", SEEDS, c, p1_dir(tmp_path), runs=runs, call_index=ci, git=CLEAN)


@needs_ck
def test_learner_without_last_alphas_is_refused(f3t, tmp_path):
    c, tr = client(f3t, tmp_path)
    runs, ci = runs3(f3t, c)

    class NoAlphas:
        def __init__(self, inner):
            self._i = inner

        def __getattr__(self, n):
            if n == "last_alphas":
                raise AttributeError(n)
            return getattr(self._i, n)

    runs[1]["learner"] = NoAlphas(runs[1]["learner"])
    with pytest.raises(RuntimeError, match="last_alphas"):
        f3t.run_phase2(tmp_path / "out", SEEDS, c, p1_dir(tmp_path), runs=runs, call_index=ci, git=CLEAN)
    assert tr.calls == 0


# ------------------------------------------------------------------------------------------------ main_phase2
class _Spy:
    def __init__(self, f3t, monkeypatch, tmp_path):
        self.calls, self.seeds_checked = [], []
        real = f3t.check_test_seeds
        monkeypatch.setattr(f3t, "check_test_seeds", lambda s: (self.seeds_checked.append(list(s)), real(s))[1])
        monkeypatch.setattr(f3t, "make_a2_client", lambda *a, **k: self.calls.append("client") or object())
        monkeypatch.setattr(f3t, "run_phase2", lambda *a, **k: self.calls.append("run")
                            or {"completed": True, "not_measured": False})


def test_main_phase2_ok_checks_seeds_and_runs(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    rc = f3t.main_phase2(tmp_path / "out", tmp_path / "e", tmp_path / "ctr", tmp_path / "p1")
    assert rc == 0 and spy.seeds_checked == [list(range(8000, 8100))] and spy.calls == ["client", "run"]


def test_main_phase2_refuses_existing_out_dir(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    (tmp_path / "out").mkdir()
    assert f3t.main_phase2(tmp_path / "out", tmp_path / "e", tmp_path / "ctr", tmp_path / "p1") == 1
    assert spy.calls == [] and spy.seeds_checked


def test_main_phase2_refuses_existing_counter(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    (tmp_path / "ctr").write_text("0")
    assert f3t.main_phase2(tmp_path / "out", tmp_path / "e", tmp_path / "ctr", tmp_path / "p1") == 1
    assert spy.calls == [] and (tmp_path / "ctr").read_text() == "0"


def test_main_phase2_refuses_missing_counter(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    assert f3t.main_phase2(tmp_path / "out", tmp_path / "e", None, tmp_path / "p1") == 1
    assert spy.calls == [] and not (tmp_path / "out").exists()


def test_main_phase2_without_final_test_refuses(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    assert f3t.main_phase2(tmp_path / "out", tmp_path / "e", tmp_path / "ctr", tmp_path / "p1", final_test=False) == 1
    assert spy.calls == []


def test_main_phase2_bad_seeds_refuses(f3t, tmp_path, monkeypatch):
    spy = _Spy(f3t, monkeypatch, tmp_path)
    def bad(_s):
        raise ValueError("seeds")

    monkeypatch.setattr(f3t, "check_test_seeds", bad)
    assert f3t.main_phase2(tmp_path / "out", tmp_path / "e", tmp_path / "ctr", tmp_path / "p1") == 1
    assert spy.calls == []


def test_cli_phase2_needs_counter_and_phase1_dir(tmp_path):
    import subprocess

    for extra in ([], ["--counter", str(tmp_path / "c")], ["--phase1-dir", str(tmp_path / "p")]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/f3_test.py"), "--phase2", "--final-test", "--out",
                            str(tmp_path / "o"), "--env-file", str(tmp_path / "nope.env"), *extra],
                           check=False, capture_output=True, text=True, cwd=tmp_path)
        assert r.returncode != 0 and not (tmp_path / "o").exists() and not (tmp_path / "c").exists()


# ------------------------------------------------------------------------------------------------ key absent
@needs_ck
def test_key_in_no_output_file_or_stdout(f3t, tmp_path, capsys):
    _c, _tr, out, _m = phase2(f3t, tmp_path)
    files = [p for p in out.rglob("*") if p.is_file()]
    assert files and all(KEY.encode() not in p.read_bytes() for p in files)
    cap = capsys.readouterr()
    assert KEY not in cap.out and KEY not in cap.err
    assert KEY.encode() not in (tmp_path / "counter.txt").read_bytes()
