"""Oracle trigger (A-90, spec 20.10): diagnostic only, reads the true OOD window label. Written before the code.

Unit tests use synthetic schedules and the test-only seed allowance for 1000-1099; nothing here runs validation seeds
with a learned model.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from uavmec.agents import residual_m2 as r
from uavmec.control import oracle_trigger as ot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG33 = "configs/lin2025_v3_3.yaml"
TTL, N = 5, 10


def simulate(trig, starts, n_slots=N, ttl=TTL):
    """Drive `trig` like run_m4v2_episodes does (rule arbiter, latency 0): returns [(episode, slot)] of every fire."""
    fired, until = [], -1
    t_abs = 0
    for ep in range(len(starts)):
        for t in range(n_slots):
            active = t_abs < until
            if trig.fires(0.0, 0.0, 0, False, active):
                fired.append((ep, t))
                until = t_abs + ttl
            t_abs += 1
    return fired


def sched(starts, base=1000):
    return [(base + i, s) for i, s in enumerate(starts)]


def make(starts, **kw):
    return ot.OracleTrigger(sched(starts), n_slots=N, ttl_slots=TTL, _allow_test_seeds=True, **kw)


@pytest.mark.parametrize("start", [2, 3, 4, 5])
def test_fires_exactly_at_window_start(start):
    assert simulate(make([start]), [start]) == [(0, start)]


def test_mixed_episodes_one_call_each():
    starts = [2, 5, 3, 4, 2]
    trig = make(starts)
    assert simulate(trig, starts) == [(i, s) for i, s in enumerate(starts)]
    assert trig.n_fired == len(starts)
    trig.check_complete()


def test_never_fires_in_nominal():
    trig = make([None, None, None])
    assert simulate(trig, [None] * 3) == []
    assert trig.n_fired == 0
    trig.check_complete()


def test_directive_slots_cover_window_and_end_in_episode():
    for s in (2, 3, 4, 5):
        slots = set(range(s, s + TTL))
        assert set(range(s, s + 3)) <= slots and max(slots) < N
    with pytest.raises(ValueError, match="episode"):
        ot.OracleTrigger(sched([6]), n_slots=N, ttl_slots=TTL, _allow_test_seeds=True)  # 6 + 5 > 10


def test_seed_guard():
    for bad in ([(999, 3)], [(1000, 3)], [(5000, 3)], [(9000, 3)], [(2100, 3)]):
        with pytest.raises(ValueError, match="2000-2099"):
            ot.OracleTrigger(bad, n_slots=N, ttl_slots=TTL)
    ot.OracleTrigger([(2000, 3), (2099, None)], n_slots=N, ttl_slots=TTL)
    # the test allowance admits 1000-1099 only
    with pytest.raises(ValueError, match="1000-1099"):
        ot.OracleTrigger([(5000, 3)], n_slots=N, ttl_slots=TTL, _allow_test_seeds=True)
    with pytest.raises(ValueError):
        ot.OracleTrigger([(2001, 3), (2000, 3)], n_slots=N, ttl_slots=TTL)  # not ascending


def test_not_reachable_from_command_line():
    spec = importlib.util.spec_from_file_location("r1_diag_oracle", ROOT / "scripts" / "r1_diag_oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "_allow_test_seeds" not in Path(mod.__file__).read_text()
    with pytest.raises(ValueError):
        mod.check_seeds([1000, 1001])


def test_directive_in_force_at_window_start_raises():
    trig = make([3])
    for t in range(3):
        assert not trig.fires(0, 0, 0, False, False)
    with pytest.raises(RuntimeError, match="in force"):
        trig.fires(0, 0, 0, False, True)  # slot 3 = window start


def test_desynchronisation_raises():
    # the arbiter did not act after the fire: active is False one slot later
    trig = make([2])
    for _ in range(2):
        trig.fires(0, 0, 0, False, False)
    assert trig.fires(0, 0, 0, False, False)
    with pytest.raises(RuntimeError, match="desynchron"):
        trig.fires(0, 0, 0, False, False)
    # a directive that appears with no fire scheduled
    nom = make([None])
    with pytest.raises(RuntimeError, match="desynchron"):
        nom.fires(0, 0, 0, False, True)


def test_extra_or_missing_calls_raise():
    trig = make([3])
    simulate(trig, [3])
    with pytest.raises(RuntimeError, match="more calls"):
        trig.fires(0, 0, 0, False, False)
    short = make([3, 4])
    simulate(short, [3])
    with pytest.raises(RuntimeError, match="calls"):
        short.check_complete()


def test_schedule_from_separate_env_reset_matches_label():
    import f3_test as f3

    seeds = [1000, 1001, 1002, 1003, 1004]
    sch = ot.build_schedule(lambda: f3.make_env("O2"), seeds, "O2", _allow_test_seeds=True)
    env = f3.make_env("O2")
    assert [s for s, _ in sch] == seeds
    for seed, start in sch:
        _o, info = env.reset(seed=seed)
        assert start == info["ood"]["start"] and info["ood"]["length"] == 3
    nom = ot.build_schedule(lambda: f3.make_env("nominal"), seeds, "nominal", _allow_test_seeds=True)
    assert [s for _, s in nom] == [None] * len(seeds)


class Recorder:
    """Wraps M2Acting: records the observations and states the actor sees and the actions it returns."""

    def __init__(self, env):
        self.inner, self.obs, self.states, self.acts = r.M2Acting(env), [], [], []

    @property
    def directive(self):
        return self.inner.directive

    @directive.setter
    def directive(self, d):
        self.inner.directive = d

    def act(self, obs, state, explore=False):
        self.obs.append(np.asarray(obs).copy())
        self.states.append(repr(state))
        a = self.inner.act(obs, state, explore)
        self.acts.append([(x.target, x.subcarrier, round(x.power_frac, 12), x.bw_frac) for x in a])
        return a


def run_with(trigger, mode, seeds):
    import f3_test as f3

    env = f3.guard_test_env(f3.make_env(mode), mode)
    actor = Recorder(env)
    rule = r.rule_from_config(9)
    rows, recs = r.run_m4v2_episodes(env, actor, seeds, trigger, rule, rule)
    return rows, recs, actor


def test_label_does_not_reach_actor_and_pre_window_actions_equal_m2_m3():
    from uavmec.control import m4

    seeds = [1000, 1001, 1002, 1003]
    sch = ot.build_schedule(lambda: __import__("f3_test").make_env("O1"), seeds, "O1", _allow_test_seeds=True)
    trig = ot.OracleTrigger(sch, n_slots=N, ttl_slots=TTL, _allow_test_seeds=True)
    base = m4.HybridTrigger(1e9, 1e9, 1e9, inert=("u", "v", "k"))  # M2 + M3' arm: cannot fire
    rows, recs, act = run_with(trig, "O1", seeds)
    rows0, _recs0, act0 = run_with(base, "O1", seeds)
    trig.check_complete()
    assert [x["n_triggers"] for x in rows] == [1] * len(seeds) and [x["n_calls"] for x in rows] == [1] * len(seeds)
    assert [x["n_directive_slots"] for x in rows] == [TTL] * len(seeds)
    assert all(x["n_triggers"] == 0 for x in rows0)
    for i, (seed, start) in enumerate(sch):
        for t in range(N):
            j = i * N + t
            if t < start:  # before the window: observation, state and action are those of the arm without a trigger
                assert np.array_equal(act.obs[j], act0.obs[j]) and act.states[j] == act0.states[j]
                assert act.acts[j] == act0.acts[j]
            if t == start:  # the directive acts in the same slot
                assert recs[j]["fired"] and recs[j]["source"] == "rule"
            assert recs[j]["fired"] == (t == start)
    # the directive content is the rule's, independent of the label
    assert {x["gamma_emg"] for x in recs if x["source"] == "rule"} == {2.0}
    # nominal: no fire, ever
    rn, rec_n, _ = run_with(ot.OracleTrigger(
        ot.build_schedule(lambda: __import__("f3_test").make_env("nominal"), seeds, "nominal", _allow_test_seeds=True),
        n_slots=N, ttl_slots=TTL, _allow_test_seeds=True), "nominal", seeds)
    assert all(x["n_triggers"] == 0 for x in rn) and not any(x["fired"] for x in rec_n)


def test_module_imports_nothing_that_could_carry_the_label():
    src = (ROOT / "src/uavmec/control/oracle_trigger.py").read_text()
    imports = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert all("uavmec" not in ln for ln in imports)


def test_manifest_is_labelled_before_the_first_episode(tmp_path):
    spec = importlib.util.spec_from_file_location("r1_diag_oracle", ROOT / "scripts" / "r1_diag_oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out, seen = tmp_path / "o", {}

    def boom(arm, mode, ck, seeds, tf):  # stands for a hard kill at the first episode
        import json

        seen["man"] = json.loads((out / "manifest.json").read_text())
        seen["txt"] = (out / "DIAGNOSTIC.txt").read_text()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        mod.run_oracle(out, [2000], ["O1"], ["S1"], runner=boom, check_inputs=False)
    assert "A-90" in seen["man"]["note"] and "not a method" in seen["man"]["note"]
    assert "oracle" in seen["man"]["trigger"] and "frozen hybrid" not in seen["man"]["trigger"]
    assert "diagnostic, uses the true OOD label (A-90), not a method" in seen["txt"]
