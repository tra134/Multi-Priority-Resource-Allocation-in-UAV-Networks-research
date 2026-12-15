"""Supplementary measurements S-R1 to S-R3 (spec 20.9, A-87, A-88). Written before the code."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
HAVE = (ROOT / "results/r1_thresholds_2026-12-14/thresholds.json").is_file() and all(
    (ROOT / f"results/r1_m3_train_2026-12-14/seed{i}/final.pt").is_file() for i in range(3))
needs = pytest.mark.skipif(not HAVE, reason="gitignored results missing")


@pytest.fixture(scope="module")
def s():
    spec = importlib.util.spec_from_file_location("r1_supplement", ROOT / "scripts" / "r1_supplement.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("bad", [[9000], [5000], [1000], [2100], [1999], [], [2001, 2000], [2000, 2000], [2099, 9000]])
def test_only_validation_seeds(s, bad, tmp_path):
    with pytest.raises(ValueError):
        s.check_seeds(bad)
    for f in (s.compare, s.trigger, s.latency):
        with pytest.raises(ValueError):
            f(tmp_path / "o", bad)
    assert not (tmp_path / "o").exists()


def test_never_overwrites(s, tmp_path):
    for f in (s.compare, s.trigger, s.latency):
        with pytest.raises(FileExistsError):
            f(tmp_path, [2000])


# ------------------------------------------------------------------------------------------------ S-R2 metrics
def _slots(fired, start=3, mode="O1", seed=2000, ck="a", active=()):
    n = 10
    return pd.DataFrame({"mode": mode, "checkpoint": ck, "seed": seed, "t": range(n), "fired": [t in fired for t in range(n)],
                         "active": [t in active for t in range(n)], "start": -1 if mode == "nominal" else start,
                         "u": 0.0, "v": 0.0, "k": 0, "full": True, "c_u": False, "c_v": False, "c_k": False})


def test_labels(s):
    d = s.add_labels(_slots([]))
    assert list(d.loc[d["pos"], "t"]) == [3, 4, 5] and list(d.loc[d["pos_delay"], "t"]) == [3, 4, 5, 6]
    n = s.add_labels(_slots([], mode="nominal"))
    assert not n["pos"].any() and not n["pos_delay"].any()


def test_trigger_metrics_hand_example(s):
    # window 3-5. Episode 1: calls at 1 (false) and 4 (true). Episode 2: call at 6 (late), directive active 6-8.
    # Episode 3: call at 2 (false), directive active 2-6, so the window is covered but has no call.
    d = s.add_labels(pd.concat([_slots([1, 4], seed=2000, active=(1, 4, 5)), _slots([6], seed=2001, active=(6, 7, 8)),
                                _slots([2], seed=2002, active=(2, 3, 4, 5, 6))]))
    m = s.trigger_metrics(d)
    assert m["n_calls"] == 4 and m["n_windows"] == 3 and m["n_slots"] == 30
    assert m["call_precision"] == pytest.approx(1 / 4)
    assert m["call_precision_one_slot_delay"] == pytest.approx(2 / 4)
    assert m["window_recall"] == pytest.approx(1 / 3) and m["slot_recall"] == pytest.approx(1 / 9)
    assert m["covered_recall"] == pytest.approx(2 / 3)
    assert m["prevalence"] == pytest.approx(0.3) and m["call_rate"] == pytest.approx(4 / 30)


def test_trigger_metrics_nominal_and_no_calls(s):
    m = s.trigger_metrics(s.add_labels(_slots([1], mode="nominal")))
    assert m["call_precision"] == 0.0 and m["window_recall"] is None and m["slot_recall"] is None
    assert s.trigger_metrics(s.add_labels(_slots([])))["call_precision"] is None


def test_nominal_calls_lower_the_pooled_precision(s):
    d = s.add_labels(pd.concat([_slots([4]), _slots([4], mode="nominal")]))
    m = s.trigger_metrics(d)
    assert m["call_precision"] == pytest.approx(0.5) and m["window_recall"] == 1.0 and m["prevalence"] == pytest.approx(0.15)


def test_auroc(s):
    y = np.array([0, 0, 1, 1], bool)
    assert s.auroc(y, [1, 2, 3, 4]) == 1.0 and s.auroc(y, [4, 3, 2, 1]) == 0.0 and s.auroc(y, [1, 1, 1, 1]) == 0.5
    assert s.auroc(np.zeros(3, bool), [1, 2, 3]) is None


def test_component_metrics(s):
    d = _slots([])
    d["c_u"] = [t in (3, 4, 8) for t in range(10)]
    d["c_k"] = [t == 5 for t in range(10)]
    d["u"] = [1.0 if t in (3, 4, 5) else 0.0 for t in range(10)]
    c = s.component_metrics(s.add_labels(d))
    assert c["u"]["slot_precision"] == pytest.approx(2 / 3) and c["u"]["slot_recall"] == pytest.approx(2 / 3)
    assert c["u"]["auroc"] == 1.0 and c["union"]["slot_precision"] == pytest.approx(3 / 4)
    assert c["union"]["slot_recall"] == 1.0 and c["v"]["slot_precision"] is None


def test_seed_bootstrap_is_clustered_and_deterministic(s):
    d = s.add_labels(pd.concat([_slots([4] if i % 2 else [0], seed=2000 + i, ck=c) for i in range(20) for c in "ab"]))
    a, b = s.bootstrap_seeds(d, n_boot=500), s.bootstrap_seeds(d, n_boot=500)
    assert a == b
    lo, hi = a["call_precision"]
    assert lo < 0.5 < hi and hi - lo > 0.3  # 20 clusters, not 40 independent episodes
    all_same = s.add_labels(pd.concat([_slots([4], seed=2000 + i) for i in range(5)]))
    assert s.bootstrap_seeds(all_same, n_boot=100)["call_precision"] == [1.0, 1.0]


# ------------------------------------------------------------------------------------------------ S-R3 summary
def test_latency_summary(s):
    r = s.latency_summary(np.arange(1, 1001) * 1e6)
    assert r["n"] == 1000 and r["median_ms"] == pytest.approx(500.5) and r["max_ms"] == 1000.0
    assert r["p90_ms"] == pytest.approx(900.1) and r["p99_ms"] == pytest.approx(990.01)


# ------------------------------------------------------------------------------------------------ real artifacts
@needs
def test_compare_small(s, tmp_path):
    s.compare(tmp_path / "o", [2000, 2001], modes=["nominal", "O1"])
    df = pd.read_csv(tmp_path / "o/per_episode.csv")
    assert df.groupby("arm").size().to_dict() == {"DecOppPaced": 4, "M2": 4, "M2+M3'": 12}
    import f3_test as f3

    from uavmec.baselines.policies import DecOpportunisticPaced

    env, pol = f3.make_env("O1"), DecOpportunisticPaced(2.0, 2.0)
    obs, _ = env.reset(seed=2001)
    outs = []
    for _ in range(10):
        obs, _r, _te, _tr, inf = env.step(pol.act(env, obs, np.random.default_rng(0)))
        outs += inf["outcomes"]
    w = np.array([3.0, 2.0, 1.0])[[o.task_class for o in outs]]
    ws = float((w * [o.success for o in outs]).sum() / w.sum())
    got = df[(df["arm"] == "DecOppPaced") & (df["mode"] == "O1") & (df["seed"] == 2001)]["ws"].iloc[0]
    assert got == pytest.approx(ws)
    m = json.loads((tmp_path / "o/manifest.json").read_text())
    assert m["llm_client"] == "none" and "validation" in m["label"] and m["seeds"] == [2000, 2001]


@needs
def test_trigger_small_matches_arm6(s, tmp_path):
    import r1_test as rt

    seeds = list(range(2000, 2006))
    s.trigger(tmp_path / "o", seeds, modes=["O1", "nominal"], n_boot=50)
    d = pd.read_csv(tmp_path / "o/slots.csv")
    assert len(d) == 2 * 3 * 6 * 10
    rows = rt._residual_rows("M2+M3'+M4'-Rule", "O1", seeds, rt.M3_RUNS[0], rt.THRESHOLDS, 9, ROOT)
    g = d[(d["mode"] == "O1") & (d["checkpoint"] == rt.M3_RUNS[0])].groupby("seed")["fired"].sum()
    assert g.tolist() == [r["n_triggers"] for r in rows]
    import f3_test as f3

    env = f3.make_env("O1")
    for x in seeds:
        _o, info = env.reset(seed=x)
        assert set(d[(d["seed"] == x) & (d["mode"] == "O1")]["start"]) == {info["ood"]["start"]}
        assert info["ood"]["length"] == 3
    # a call needs a component condition, and starts an active directive
    assert (d.loc[d["fired"], ["c_u", "c_v", "c_k"]].any(axis=1)).all() and d.loc[d["fired"], "active"].all()
    r = json.loads((tmp_path / "o/report.json").read_text())
    assert set(r["groups"]) == {"O1", "nominal", "OOD", "all"}


@needs
def test_latency_small(s, tmp_path):
    s.latency(tmp_path / "o", [2000, 2001], modes=["nominal"], warmup=1, cpu=None)
    r = json.loads((tmp_path / "o/report.json").read_text())
    f = r["pooled"]
    assert f["act"]["n"] == f["act_plus_u"]["n"] == 3 * 2 * 10 and f["act_plus_u"]["median_ms"] > f["act"]["median_ms"] > 0
    assert {"cpu_model", "governor", "pinned_cpu", "torch_threads", "niceness", "load_average"} <= set(r["cpu"])
    assert r["cpu"]["torch_threads"] == 1 and r["warmup_episodes"] == 1


@needs
def test_timed_actions_equal_the_untimed_policy(s):
    """Timing must not change behaviour: same actions as a plain loop with the same directive."""
    import e2_tune as e2
    import f3_test as f3

    env = f3.make_env("nominal")
    lrn, _ = e2._learner(str(ROOT / s.rt.M3_RUNS[0]), env)
    acts = []
    s.time_episode(env, lrn, 2003, record=acts)
    env2 = f3.make_env("nominal")
    l2, _ = e2._learner(str(ROOT / s.rt.M3_RUNS[0]), env2)
    obs, info = env2.reset(seed=2003)
    l2.directive = s.DIRECTIVE
    env2.set_directive(s.DIRECTIVE)
    for t in range(10):
        a = l2.act(obs, info["state"], explore=False)
        assert a == acts[t]
        obs, _r, _te, _tr, info = env2.step(a)
