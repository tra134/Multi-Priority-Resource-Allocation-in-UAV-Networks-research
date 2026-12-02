"""scripts/f3_test.py phase 1 of the M4 test runner (spec 19.7c (h), 19.7d (b)-(f), A-70, A-71). Written before the code.
Validation seeds 2000-2001 only (never 8000-8099); no network, no client, no .env, no real git state.

API under test (module scripts/f3_test.py):
  build_run(arm="S5", checkpoint_dir, mode, thresholds_path, rule_conf) -> dict(env, learner, trigger, arbiter, fallback)
      S5 = A2 pipeline with a fault-injected mock: A1's hybrid trigger + m4.M4LLMArbiter(client, rule) where client =
      FaultInjector(MockLLMClient(0.5), timeout_rate=0.25, invalid_rate=0.25, seed=0) (A-70), ONE injector per run
      (two build_run calls -> two injectors, equal results), fallback = the rule. mode must be "nominal" for S5 in the plan.
  guard_learner(learner) -> learner; raises RuntimeError unless the learner has `last_alphas` (hasattr).
  ReservedKeyEnv(env): wrapper (attribute access forwards to env); step(...) raises RuntimeError if the returned info
      lacks "reserved_violations".
  PHASE1_COUNTS = {"A0": 12, "A1": 12, "S5": 3, "DecOppPacedPrio": 4, "DecOppPaced": 4, "PD": 12, "UB-H-prio": 4}
  plan_phase1() -> list of 51 jobs; a job is a tuple/list (arm, mode, checkpoint): mode in CLI keys nominal/O1/O2/O3,
      checkpoint = norm_run path of the 3 checkpoints in the thresholds file for learned arms (A0, A1, S5, PD), "none"
      for DecOppPacedPrio, DecOppPaced, UB-H-prio. S5: nominal only.
  run_phase1(out_dir, seeds, workers=1, jobs=None, git=None, check_seeds=True, thresholds_path=..., frozen_thresholds_sha256=...,
             job_runner=None) -> {"completed": bool, "g_e4": "safe" | "unsafe" | "unknown"}
             (exactly these two keys; "unknown" iff completed is False, never "safe" after a crash).
      jobs: reduced job list (default plan_phase1()); check_seeds=False only for tests (validation seeds);
      git: callable git(args: list[str]) -> str used for ["status", "--porcelain", "--untracked-files=no"],
           ["rev-parse", "HEAD"], ["rev-parse", "f3-frozen^{commit}"] (default: real git);
      job_runner: callable(job, seeds) -> (rows, slot_recs) replacing the real job (test hook); rows are per-episode dicts,
           slot_recs are m4.run_m4_episodes slot records (seed, t, t_abs, u, v, k, full, source, class_first, cause); the
           runner adds arm, mode, checkpoint (and for slots seed stays) to every row and slot record.
      G-E4: from the per-episode rows (columns violations, reserved_violations) of arms A1 and S5 only: "unsafe" if any
           value > 0, else "safe"; NaN in those columns raises; A0, PD, heuristics, UB-H-prio are ignored.
      A job that raises: completed False, g_e4 "unknown", main_phase1 returns nonzero.
      Refuses (PreflightError) a dirty tracked tree, HEAD != f3-frozen, an existing out_dir. Parallel across jobs only.
      Writes out_dir/per_episode.csv, out_dir/slots.csv (A1 and S5 only), out_dir/manifest.json; prints ONLY the result
      JSON (no metric). Does not write a counter file (no A2).
  main_phase1(**same kwargs as run_phase1) -> int: prints the result, returns 0 if completed else 1 (CLI exit code).
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CKS = [f"results/f2_runs_2026-12-02/fast_loop_gru_seed{i}" for i in range(3)]
CK = CKS[0]
THR = ROOT / "results/m4_thresholds_2026-12-02_frozen/thresholds.json"
SEL = ROOT / "results/f3_reselect_2026-12-02"
HAVE = (ROOT / CK / "final.pt").exists() and THR.exists() and (SEL / "rule/selection_rule.json").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="results/ checkpoints or thresholds absent")
COUNTS = {"A0": 12, "A1": 12, "S5": 3, "DecOppPacedPrio": 4, "DecOppPaced": 4, "PD": 12, "UB-H-prio": 4}
LONG = {"nominal", "emergency_surge", "cpu_drop", "load_concentration"}
NEED_COLS = {"arm", "mode", "checkpoint", "seed", "ws", "success_E", "success_I", "success_N", "window_success_E",
             "window_n_E", "violations", "reserved_violations"}
SEEDS = [2000, 2001]
HEAD = "a" * 40


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f3t():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    return _load("f3_test")


@pytest.fixture(scope="module")
def conf():
    return json.loads((SEL / "rule/selection_rule.json").read_text())["choice"]


def fake_git(status="", head=HEAD, tag=HEAD):
    def git(args):
        if args[:2] == ["status", "--porcelain"]:
            return status
        if args == ["rev-parse", "HEAD"]:
            return head + "\n"
        if args[0] == "rev-parse" and "f3-frozen" in args[1]:
            return tag + "\n"
        raise AssertionError(f"unexpected git call {args}")
    return git


def _s5(f3t, conf, ck=CK):
    return f3t.build_run("S5", str(ROOT / ck), "nominal", THR, conf)


def _run_s5(f3t, conf, ck=CK, seeds=(2000, 2001, 2002)):
    from uavmec.control import m4
    r = _s5(f3t, conf, ck)
    rows, slots = m4.run_m4_episodes(r["env"], r["learner"], list(seeds), r["trigger"], arbiter=r["arbiter"],
                                     fallback=r["fallback"])
    return r, rows, slots


def _kw(f3t, tmp_path, jobs, **extra):
    kw = {"out_dir": tmp_path / "phase1", "seeds": SEEDS, "workers": 1, "jobs": jobs, "git": fake_git(),
          "check_seeds": False, "thresholds_path": THR}
    kw.update(extra)
    return kw


SMALL = [("A0", "nominal", CK), ("A1", "O1", CK), ("S5", "nominal", CK), ("DecOppPacedPrio", "O2", "none"),
         ("UB-H-prio", "nominal", "none")]


# ------------------------------------------------------------------------------------------------ plan
def test_plan_has_51_jobs_with_exact_arm_counts(f3t):
    plan = f3t.plan_phase1()
    assert len(plan) == 51 and len({tuple(j) for j in plan}) == 51
    got = {}
    for arm, _m, _c in plan:
        got[arm] = got.get(arm, 0) + 1
    assert got == COUNTS


def test_plan_modes_and_checkpoints(f3t):
    plan = [tuple(j) for j in f3t.plan_phase1()]
    ckpts = {c for a, _m, c in plan if a in ("A0", "A1", "S5", "PD")}
    assert ckpts == set(CKS)
    for arm in ("A0", "A1", "PD"):
        assert {(m, c) for a, m, c in plan if a == arm} == {(m, c) for m in ("nominal", "O1", "O2", "O3") for c in CKS}
    assert {(m, c) for a, m, c in plan if a == "S5"} == {("nominal", c) for c in CKS}
    for arm in ("DecOppPacedPrio", "DecOppPaced", "UB-H-prio"):
        assert {(m, c) for a, m, c in plan if a == arm} == {(m, "none") for m in ("nominal", "O1", "O2", "O3")}
    assert not [j for j in plan if j[0] == "A2"]


# ------------------------------------------------------------------------------------------------ S5
def test_s5_pipeline_objects(f3t, conf):
    from uavmec.control import m4
    from uavmec.control.arbiter import FaultInjector, MockLLMClient
    r = _s5(f3t, conf)
    assert set(r) == {"env", "learner", "trigger", "arbiter", "fallback"}
    assert isinstance(r["arbiter"], m4.M4LLMArbiter) and r["arbiter"].rule is r["fallback"]
    inj = r["arbiter"].client
    assert isinstance(inj, FaultInjector) and isinstance(inj.inner, MockLLMClient)
    assert (inj.timeout_rate, inj.invalid_rate) == (0.25, 0.25)
    assert r["trigger"].inert == m4.trigger_from_thresholds(THR, CK).inert
    # E3 construction (e3_test.py _loop): MockLLMClient(0.5), no extra latency, injector seed 0
    assert inj.inner.latency == 0.5 and inj.inner.invalid_rate == 0.0 and inj.extra == 0.0
    assert inj.rng.bit_generator.state == np.random.default_rng(0).bit_generator.state


def test_s5_fresh_injector_per_run(f3t, conf):
    a, b = _s5(f3t, conf), _s5(f3t, conf)
    assert a["arbiter"].client is not b["arbiter"].client and a["env"] is not b["env"]


def test_s5_run_falls_back_and_never_class_first(f3t, conf):
    _r, rows, slots = _run_s5(f3t, conf)
    assert len(rows) == 3 and sum(r["n_calls"] for r in rows) > 0
    from uavmec.control.arbiter import SOURCES
    assert slots and {s["source"] for s in slots} <= set(SOURCES)
    assert any(s["source"] == "fallback_rule" for s in slots)  # a real member of arbiter.SOURCES
    assert all(s["class_first"] is False for s in slots)
    assert all(r["violations"] == 0 and r["reserved_violations"] == 0 for r in rows)


def test_s5_two_runs_identical(f3t, conf):
    _, r1, s1 = _run_s5(f3t, conf)
    _, r2, s2 = _run_s5(f3t, conf)
    assert len(r1) == 3 and len(s1) > 0
    assert json.dumps(r1, default=str) == json.dumps(r2, default=str)
    assert [(x["source"], x["cause"]) for x in s1] == [(x["source"], x["cause"]) for x in s2]


def test_build_run_still_refuses_unknown_arm(f3t, conf):
    with pytest.raises(ValueError):
        f3t.build_run("A2", str(ROOT / CK), "nominal", THR, conf)  # A2 is phase 2, not built here


# ------------------------------------------------------------------------------------------------ guards
def test_guard_learner(f3t):
    class NoAlpha:
        pass

    class WithAlpha:
        last_alphas = None

    with pytest.raises(RuntimeError):
        f3t.guard_learner(NoAlpha())
    w = WithAlpha()
    assert f3t.guard_learner(w) is w


def test_guard_learner_accepts_real_learner(f3t, conf):
    r = _s5(f3t, conf)
    assert f3t.guard_learner(r["learner"]) is r["learner"]


def test_reserved_key_env_raises_when_key_missing(f3t):
    class E:
        cfg = "cfg"

        def reset(self, **kw):
            return 0, {}

        def step(self, a):
            return 0, 0.0, False, False, {"outcomes": []}

    w = f3t.ReservedKeyEnv(E())
    assert w.cfg == "cfg" and w.reset(seed=1) == (0, {})
    with pytest.raises(RuntimeError):
        w.step(None)


def test_reserved_key_env_passes_when_key_present(f3t):
    class E:
        def step(self, a):
            return 0, 0.0, False, False, {"reserved_violations": 0}

    assert f3t.ReservedKeyEnv(E()).step(None)[4] == {"reserved_violations": 0}


# ------------------------------------------------------------------------------------------------ refusals
def test_refuses_dirty_tracked_tree(f3t, tmp_path):
    with pytest.raises(f3t.PreflightError):
        f3t.run_phase1(**_kw(f3t, tmp_path, SMALL[:1], git=fake_git(status=" M scripts/f3_test.py\n")))
    assert not (tmp_path / "phase1").exists()


def test_refuses_head_not_at_tag(f3t, tmp_path):
    with pytest.raises(f3t.PreflightError):
        f3t.run_phase1(**_kw(f3t, tmp_path, SMALL[:1], git=fake_git(head="b" * 40)))
    assert not (tmp_path / "phase1").exists()


def test_refuses_existing_out_dir(f3t, tmp_path):
    (tmp_path / "phase1").mkdir()
    with pytest.raises(f3t.PreflightError):
        f3t.run_phase1(**_kw(f3t, tmp_path, SMALL[:1]))


def test_refuses_test_seeds_wrong_when_checked(f3t, tmp_path):
    kw = _kw(f3t, tmp_path, SMALL[:1], check_seeds=True)  # seeds 2000-2001 are not 8000-8099
    with pytest.raises((f3t.PreflightError, ValueError)):
        f3t.run_phase1(**kw)


# ------------------------------------------------------------------------------------------------ outputs
@pytest.fixture(scope="module")
def small_run(f3t, tmp_path_factory):
    import contextlib
    import io
    tmp = tmp_path_factory.mktemp("p1")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = f3t.run_phase1(**_kw(f3t, tmp, SMALL, workers=2))
    return tmp / "phase1", res, buf.getvalue()


def test_result_dict_only_two_keys(small_run):
    _d, res, _out = small_run
    assert set(res) == {"completed", "g_e4"} and res["completed"] is True and res["g_e4"] in ("safe", "unsafe")


def test_stdout_has_only_completion_and_flag(small_run):
    _d, res, out = small_run
    lines = [x for x in out.strip().splitlines() if x.strip()]
    assert len(lines) == 1 and json.loads(lines[0]) == res  # nothing else, in particular no metric


def test_per_episode_csv_columns_and_rows(small_run):
    d, _res, _o = small_run
    df = pd.read_csv(d / "per_episode.csv")
    assert NEED_COLS <= set(df.columns)
    assert len(df) == len(SMALL) * len(SEEDS) and sorted(df["seed"].unique()) == SEEDS
    assert set(df["mode"]) <= LONG
    assert set(df["arm"]) == {"A0", "A1", "S5", "DecOppPacedPrio", "UB-H-prio"}
    s5 = df[df["arm"] == "S5"]
    assert set(s5["mode"]) == {"nominal"} and set(s5["checkpoint"]) == {CK}
    for arm in ("A1", "S5"):  # G-E4 inputs must exist and be finite
        sub = df[df["arm"] == arm]
        assert len(sub) == len(SEEDS) and sub[["violations", "reserved_violations"]].notna().all().all()
    assert set(df[df["arm"] == "UB-H-prio"]["checkpoint"]) == {"none"}
    a1 = df[df["arm"] == "A1"]
    assert set(a1["mode"]) == {"emergency_surge"} and (a1["window_n_E"] > 0).all()


def test_slots_csv_has_only_a1_and_s5(small_run):
    from uavmec.control.arbiter import SOURCES
    d, _res, _o = small_run
    sl = pd.read_csv(d / "slots.csv")
    assert {"arm", "mode", "checkpoint", "seed", "t", "t_abs", "source", "class_first", "cause"} <= set(sl.columns)
    assert len(sl) > 0 and set(sl["arm"]) == {"A1", "S5"}
    assert set(sl["seed"]) <= set(SEEDS) and set(sl["source"]) <= set(SOURCES)
    assert set(sl[sl["arm"] == "S5"]["mode"]) == {"nominal"} and set(sl[sl["arm"] == "A1"]["mode"]) == {"emergency_surge"}
    assert set(sl["checkpoint"]) == {CK}
    assert (sl["class_first"].astype(str) == "False").all()


def test_manifest_contents(small_run):
    d, _res, _o = small_run
    m = json.loads((d / "manifest.json").read_text())
    assert m["git_commit"] == HEAD
    assert m["seeds"] == SEEDS
    assert m["llm_client"]["S5"] == "mock"
    for arm in ("A0", "A1", "DecOppPacedPrio", "UB-H-prio"):
        assert m["llm_client"][arm] == "none"
    assert "real" not in m["llm_client"].values() and "A2" not in m["llm_client"]
    for k in ("thresholds_sha256", "checkpoints_sha256", "selections_sha256", "started", "finished", "jobs"):
        assert k in m, k
    assert len(m["jobs"]) == len(SMALL) and [tuple(j) for j in m["jobs"]] == [tuple(j) for j in SMALL]
    assert m["started"] <= m["finished"] and m["workers"] == 2
    assert m["thresholds_sha256"] and len(m["checkpoints_sha256"]) >= 1 and m["selections_sha256"]
    assert not (d / "request_counter.json").exists()


def _runner(**over):
    """Fake job: per-episode rows with the real column names; slots with the real m4 slot-record fields."""
    def runner(job, seeds):
        base = {"ws": 0.5, "success_E": 0.5, "success_I": 0.5, "success_N": 0.5, "window_success_E": float("nan"),
                "window_n_E": 0, "violations": 0, "reserved_violations": 0}
        base.update(over.get(job[0], {}))
        rows = [{"arm": job[0], "mode": "nominal", "checkpoint": job[2], "seed": s, **base} for s in seeds]
        slots = [{"seed": s, "t": 0, "t_abs": 0, "u": 0.0, "v": 0.0, "k": 0, "full": False, "source": "rule",
                  "class_first": False, "cause": None} for s in seeds]
        return rows, slots
    return runner


GE4_JOBS = [("A0", "nominal", CK), ("A1", "O1", CK), ("S5", "nominal", CK), ("UB-H-prio", "nominal", "none")]


@pytest.mark.parametrize("over", [{"S5": {"violations": 1}}, {"A1": {"reserved_violations": 1}},
                                  {"A1": {"violations": 2, "reserved_violations": 2}}])
def test_g_e4_unsafe_from_episode_rows_of_a1_or_s5(f3t, tmp_path, over):
    res = f3t.run_phase1(**_kw(f3t, tmp_path, GE4_JOBS, job_runner=_runner(**over)))
    assert res == {"completed": True, "g_e4": "unsafe"}


def test_g_e4_safe_and_ignores_other_arms(f3t, tmp_path):
    over = {"A0": {"violations": 5, "reserved_violations": 5}, "UB-H-prio": {"violations": 7, "reserved_violations": 7}}
    res = f3t.run_phase1(**_kw(f3t, tmp_path, GE4_JOBS, job_runner=_runner(**over)))
    assert res == {"completed": True, "g_e4": "safe"}


@pytest.mark.parametrize("col", ["violations", "reserved_violations"])
def test_g_e4_nan_in_a1_or_s5_rows_raises(f3t, tmp_path, col):
    with pytest.raises((ValueError, RuntimeError)):
        f3t.run_phase1(**_kw(f3t, tmp_path, GE4_JOBS, job_runner=_runner(S5={col: float("nan")})))


def test_runner_adds_arm_mode_checkpoint_to_slots(f3t, tmp_path):
    def runner(job, seeds):  # slot records exactly as m4.run_m4_episodes returns them (no arm/mode/checkpoint)
        rows, slots = _runner()(job, seeds)
        return [{k: v for k, v in r.items() if k not in ("arm", "mode", "checkpoint")} for r in rows], slots

    d = tmp_path / "phase1"
    f3t.run_phase1(**_kw(f3t, tmp_path, [("A1", "O1", CK), ("S5", "nominal", CK)], job_runner=runner))
    sl = pd.read_csv(d / "slots.csv")
    assert len(sl) == 2 * len(SEEDS) and set(sl["arm"]) == {"A1", "S5"} and set(sl["checkpoint"]) == {CK}
    assert set(sl[sl["arm"] == "A1"]["mode"]) == {"emergency_surge"}
    pe = pd.read_csv(d / "per_episode.csv")
    assert len(pe) == 2 * len(SEEDS) and set(pe["mode"]) == {"emergency_surge", "nominal"}


# ------------------------------------------------------------------------------------------------ failure
def test_job_exception_gives_completed_false_unknown_and_nonzero_exit(f3t, tmp_path, capsys):
    def runner(job, seeds):
        raise RuntimeError("boom")

    res = f3t.run_phase1(**_kw(f3t, tmp_path, [("A0", "nominal", CK)], job_runner=runner))
    assert res == {"completed": False, "g_e4": "unknown"}
    capsys.readouterr()
    rc = f3t.main_phase1(**_kw(f3t, tmp_path / "second", [("A0", "nominal", CK)], job_runner=runner))
    out = capsys.readouterr().out
    assert rc != 0 and "boom" not in out
    assert json.loads(out.strip().splitlines()[-1]) == {"completed": False, "g_e4": "unknown"}


def test_main_phase1_returns_zero_on_success(f3t, tmp_path, capsys):
    rc = f3t.main_phase1(**_kw(f3t, tmp_path, GE4_JOBS, job_runner=_runner()))
    out = [x for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert rc == 0 and len(out) == 1 and json.loads(out[0]) == {"completed": True, "g_e4": "safe"}


# ------------------------------------------------------------------------------------------------ P-061
def test_main_phase1_existing_out_dir_stays_untouched(f3t, tmp_path, capsys):
    out = tmp_path / "phase1"
    out.mkdir()
    rc = f3t.main_phase1(**_kw(f3t, tmp_path, SMALL[:1]))
    cap = capsys.readouterr()
    assert rc == 1
    assert json.loads(cap.out.strip().splitlines()[-1]) == {"completed": False, "g_e4": "unknown"}
    assert list(out.iterdir()) == []  # no errors.txt in a folder this run did not create


def test_main_phase1_exception_before_jobs_prints_unknown(f3t, tmp_path, capsys, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("preflight boom")

    monkeypatch.setattr(f3t, "preflight", boom)
    rc = f3t.main_phase1(**_kw(f3t, tmp_path, SMALL[:1]))
    cap = capsys.readouterr()
    assert rc == 1 and "preflight boom" in cap.err
    assert json.loads(cap.out.strip().splitlines()[-1]) == {"completed": False, "g_e4": "unknown"}
    assert not (tmp_path / "phase1").exists()


@pytest.mark.parametrize("arm", ["A1", "S5"])
def test_default_job_wraps_env_and_guards_learner(f3t, tmp_path, monkeypatch, arm):
    from uavmec.control import m4

    class Env:
        pass

    class Learner:
        last_alphas = None

    class Bare:
        pass

    seen = {}

    def fake_run(env, learner, seeds, trigger, **kw):
        seen.update(env=env, learner=learner)
        return [], []

    monkeypatch.setattr(m4, "run_m4_episodes", fake_run)
    run = {"env": Env(), "learner": Learner(), "trigger": object(), "arbiter": None, "fallback": None}
    monkeypatch.setattr(f3t, "build_run", lambda *a, **k: dict(run))
    f3t._default_job((arm, "nominal", CK), SEEDS)
    assert isinstance(seen["env"], f3t.ReservedKeyEnv) and seen["env"]._env is run["env"]
    run["learner"] = Bare()  # a learner without last_alphas must be refused before the episodes run
    with pytest.raises(RuntimeError):
        f3t._default_job((arm, "nominal", CK), SEEDS)
