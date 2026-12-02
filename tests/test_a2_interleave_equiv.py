"""Spec 19.7c (f) (A-66), equivalence test (1): the interleaved pass equals the runs executed alone.

API under test (module src/uavmec/control/a2_interleave.py, to be written; m4.py stays unchanged):
  run_order(n_runs, n_episodes) -> order of (round k, run) turns; round k starts at run k mod n_runs.
  Turnstile(order)              -> .wait(run, k) blocks until it is run's turn for its episode k (0-based);
                                   .advance() ends the current turn and releases the next one.
  TurnstileEnv(env, turnstile, run)
      delegates everything to env (__getattr__, so .cfg etc. work); reset(seed=...) of the 2nd+ episode first calls
      turnstile.advance() for the previous episode, then turnstile.wait(run, k), k = episode index within the run.
      After the run ends the caller advances once more.
  run_interleaved(runs, seeds) -> list of (rows, slot_records), one per run, in input order.
      `runs`: list of dicts with keys env, learner, trigger, arbiter, fallback (optional W). Each run executes
      m4.run_m4_episodes(TurnstileEnv(...), learner, seeds, trigger, arbiter, fallback) in its own thread, in
      run_order(len(runs), len(seeds)). Any exception in a run aborts all and is re-raised by run_interleaved.
Real GRU checkpoints, real env, deterministic mock client; validation seeds 2000-2002 only. No network, no API key.
"""

import json
import math
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
THR = ROOT / "results/m4_thresholds_2026-12-02_frozen/thresholds.json"
if not (all((ROOT / r / "final.pt").exists() for r in RUNS) and THR.exists()):
    pytest.skip("results/ checkpoints or frozen thresholds absent", allow_module_level=True)

import torch

from uavmec.agents.factory import make_learner
from uavmec.config import load_config
from uavmec.control import m4
from uavmec.control.arbiter import MockLLMClient, RuleArbiter
from uavmec.env.lin_env import LinMECEnv

SEEDS = [2000, 2001, 2002]
RULE_KW = (1.5, 1.0, 0)


def make_env():
    return LinMECEnv(load_config(ROOT / "configs/lin2025_v3_3.yaml"), sic=True, mode="POS")


def make_gru(run, env):
    """As scripts/e2_tune._learner: manifest -> make_learner -> load final.pt."""
    man = json.loads((ROOT / run / "manifest.json").read_text())
    ca = man["cli_args"]
    lrn = make_learner(ca["algo"], env, man["train_config"], ca["mode"] == "FOS", int(ca["seed"]))
    lrn.load_state_dict(torch.load(ROOT / run / "final.pt", weights_only=False)["learner"])
    return lrn


def make_arbiters(mode):
    rule = RuleArbiter(*RULE_KW[:2], RULE_KW[2], class_first=False)
    if mode == "rule":
        return rule, rule
    return m4.M4LLMArbiter(MockLLMClient(0.5, invalid_rate=0.2, seed=3), rule, reference=None), rule


def build_run(i, mode, wrap=None):
    """A fresh run (own env, own learner, own mock client) on checkpoint i."""
    env = make_env()
    arb, fb = make_arbiters(mode)
    if wrap:
        arb = wrap(arb, env)
    return {"env": env, "learner": make_gru(RUNS[i], env),
            "trigger": m4.trigger_from_thresholds(THR, RUNS[i]), "arbiter": arb, "fallback": fb}


def alone(run):
    return m4.run_m4_episodes(run["env"], run["learner"], SEEDS, run["trigger"], run["arbiter"], run["fallback"])


def same(a, b):
    """NaN-safe recursive equality: NaN == NaN, everything else ==."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def run_with_timeout(fn, *args, timeout=120.0):
    """Call fn(*args) in a daemon thread; fail (not hang) if it does not finish within timeout seconds."""
    box = {}

    def target():
        try:
            box["value"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001  (re-raised in the caller)
            box["exc"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        pytest.fail(f"{getattr(fn, '__name__', fn)} did not finish within {timeout} s (hang)")
    if "exc" in box:
        raise box["exc"]
    return box["value"]


def check_equal(modes):
    from uavmec.control.a2_interleave import run_interleaved

    got = run_with_timeout(run_interleaved, [build_run(i, m) for i, m in enumerate(modes)], SEEDS)
    assert len(got) == len(modes)
    for i, m in enumerate(modes):
        rows, slots = alone(build_run(i, m))
        assert len(got[i][0]) == len(SEEDS) and len(got[i][1]) == len(slots) > 0
        assert same(got[i][0], rows), f"run {i} ({m}): per-episode rows differ"
        assert same(got[i][1], slots), f"run {i} ({m}): slot records differ"


def test_interleaved_equals_alone_with_mock_llm_arbiter():
    check_equal(["llm", "llm", "llm"])


def test_interleaved_equals_alone_with_rule_arbiter():
    check_equal(["rule", "rule", "rule"])


def test_exception_in_one_run_aborts_all_and_leaves_no_threads():
    from uavmec.control.a2_interleave import run_interleaved

    class AlwaysFire:
        def components(self, u, v, k, full):
            return {"u": True, "v": False, "k": False}

        def fires(self, u, v, k, full, active):
            return not active

    class Boom:
        """Rule arbiter that raises on the 2nd episode (env.reset has been called twice)."""

        def __init__(self, inner, env):
            self.inner, self.env, self.n_reset = inner, env, 0
            orig = env.reset

            def reset(*a, **kw):
                self.n_reset += 1
                return orig(*a, **kw)

            env.reset = reset

        def decide(self, summary):
            if self.n_reset >= 2:
                raise RuntimeError("boom in episode 2")
            return self.inner.decide(summary)

    before = set(threading.enumerate())
    runs = [build_run(0, "rule"), build_run(1, "rule", wrap=Boom), build_run(2, "rule")]
    runs[1]["trigger"] = AlwaysFire()
    with pytest.raises(RuntimeError, match="boom"):
        run_with_timeout(run_interleaved, runs, SEEDS)
    deadline = time.time() + 10
    while time.time() < deadline and set(threading.enumerate()) - before:
        time.sleep(0.05)
    assert not (set(threading.enumerate()) - before), "run threads are still alive after the exception"


def test_turnstile_env_is_transparent_with_one_run():
    from uavmec.control.a2_interleave import Turnstile, TurnstileEnv, run_order

    direct = alone(build_run(0, "llm"))
    run = build_run(0, "llm")
    ts = Turnstile(run_order(1, len(SEEDS)))
    env = TurnstileEnv(run["env"], ts, 0)
    assert env.cfg is run["env"].cfg
    got = m4.run_m4_episodes(env, run["learner"], SEEDS, run["trigger"], run["arbiter"], run["fallback"])
    ts.advance()  # the caller advances once more after the run
    assert same(got[0], direct[0]) and same(got[1], direct[1])
