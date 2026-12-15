"""Phase 2 of direction (g): X2 on 9000-9099 (spec 20.6 (g), A-86). Written before the code. No GPU, no model, no test
seed is run: mock clients, validation seeds and scratch directories only."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
HAVE = all((ROOT / p).is_file() for p in (
    "results/r1_thresholds_2026-12-14/thresholds.json", "results/r1_select_rule_2026-12-14/selection.json",
    "results/r1_frozen_2026-12-14/frozen.json",
    *(f"results/r1_m3_train_2026-12-14/seed{i}/final.pt" for i in range(3))))
needs = pytest.mark.skipif(not HAVE, reason="gitignored results missing")
TEST = list(range(9000, 9100))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def p2():
    return _load("r1_x2_phase2")


@pytest.fixture(scope="module")
def an():
    return _load("r1_x2_analyse")


def fake_git(head="abc", tag="abc", dirty=""):
    def git(args):
        if args[0] == "status":
            return dirty
        ref = args[1]
        if ref == "HEAD":
            return head + "\n"
        if tag is None:
            raise RuntimeError("no tag")
        return tag + "\n"

    return git


# ------------------------------------------------------------------------------------------------ seed and tag guard
def test_smoke_seeds_only_validation(p2):
    p2.check_seeds([2000, 2001], False, fake_git())
    for bad in ([9000], [5000], [8050], [1000], [2001, 2000], [2000, 2000], []):
        with pytest.raises(ValueError):
            p2.check_seeds(bad, False, fake_git())


def test_final_needs_exact_seeds_tag_and_clean_tree(p2):
    p2.check_seeds(TEST, True, fake_git())
    for seeds in (TEST[:-1], [2000], [*TEST, 9100], list(range(8000, 8100))):
        with pytest.raises(ValueError):
            p2.check_seeds(seeds, True, fake_git())
    for git in (fake_git(tag=None), fake_git(tag="other"), fake_git(dirty=" M x")):
        with pytest.raises(ValueError):
            p2.check_seeds(TEST, True, git)


# ------------------------------------------------------------------------------------------------ frozen record
@needs
def test_record_roundtrip_and_tamper(p2, tmp_path):
    rec_p = tmp_path / "rec.json"
    rec = p2.build_record(rec_p, git=fake_git())
    assert rec["git_commit"] == "abc" and rec["ttl_hint"] == 5 and rec["timeout_slots"] == 2
    assert rec["gguf_sha256"].startswith("626b4a66") and rec["gamma_r_ttl"] == [2.0, 0, 5]
    p2.verify_record(rec_p, git=fake_git())
    with pytest.raises(ValueError):
        p2.verify_record(rec_p, git=fake_git(head="zzz"))
    with pytest.raises(FileExistsError):
        p2.build_record(rec_p, git=fake_git())
    for key, val in (("ttl_hint", 3), ("prompt_probe_sha256", "0"), ("gguf_sha256", "0")):
        bad = tmp_path / f"{key}.json"
        bad.write_text(json.dumps({**rec, key: val}))
        with pytest.raises(ValueError):
            p2.verify_record(bad, git=fake_git())
    bad = tmp_path / "files.json"
    f = dict(rec["files_sha256"])
    f[next(iter(f))] = "0"
    bad.write_text(json.dumps({**rec, "files_sha256": f}))
    with pytest.raises(ValueError):
        p2.verify_record(bad, git=fake_git())


@needs
def test_record_refuses_dirty_tree_and_checkpoints_match_r1_frozen(p2, tmp_path):
    with pytest.raises(ValueError):
        p2.build_record(tmp_path / "r.json", git=fake_git(dirty=" M x"))
    assert not (tmp_path / "r.json").exists()
    rec = p2.build_record(tmp_path / "ok.json", git=fake_git())
    fz = json.loads((ROOT / "results/r1_frozen_2026-12-14/frozen.json").read_text())
    for ck, sha in fz["checkpoints_sha256"].items():
        assert rec["files_sha256"][f"{ck}/final.pt"] == sha


# ------------------------------------------------------------------------------------------------ once-only opening
def test_opening_marker_is_once_only(p2, tmp_path):
    p2.open_once(tmp_path, {"a": 1})
    with pytest.raises(FileExistsError):
        p2.open_once(tmp_path, {"a": 1})


# ------------------------------------------------------------------------------------------------ run
class Mock:
    def __init__(self, latency_s=0.5, error=None, text=None):
        self.latency_s, self.error, self.log, self.prompts = latency_s, error, [], []
        self.text = text or '{"gamma_emg": 1.5, "reserved_subcarriers": [], "ttl_slots": 5, "source": "llm"}'

    def complete(self, prompt):
        self.prompts.append(prompt)
        self.log.append({"inference_latency_ms": self.latency_s * 1e3, "error": self.error, "tokens_in": 1,
                         "tokens_out": 1})
        return ("" if self.error else self.text), self.latency_s


@needs
def test_smoke_run_writes_x2_only_with_ttl_hint_5(p2, tmp_path):
    c = Mock()
    res = p2.run(tmp_path / "o", tmp_path / "drive", list(range(2000, 2010)), client=c, kind="mock", modes=["nominal", "O1"])
    assert res["completed"]
    df = pd.read_csv(tmp_path / "o/per_episode.csv")
    assert set(df["arm"]) == {"X2"} and len(df) == 2 * 3 * 10
    assert set(df["mode"]) == {"nominal", "O1"} and df.groupby(["mode", "checkpoint"]).size().eq(10).all()
    m = json.loads((tmp_path / "o/manifest.json").read_text())
    assert m["completed"] and m["ttl_hint"] == 5 and m["A_ids"] == ["A-86"] and m["llm_client"] == "mock"
    assert m["label"] != "evidence" and m["final_test"] is False and m["seeds"][0] == 2000
    assert c.prompts and all("(suggested 5)" in p for p in c.prompts)
    assert not any(x in p for p in c.prompts for x in ("O1", "ood", "OOD", "scenario"))  # Rule 4: no scenario label
    n = len((tmp_path / "o/calls.jsonl").read_text().splitlines())
    assert n == len(c.prompts) == int(df["n_calls"].sum()) == m["n_calls"]
    assert (tmp_path / "drive/o/per_episode.csv").is_file()
    with pytest.raises(FileExistsError):
        p2.run(tmp_path / "o", tmp_path / "drive", [2000], client=c, kind="mock")


@needs
def test_rows_equal_dev_slice_runner(p2, tmp_path):
    import r1_x2_slice as rs

    seeds = list(range(2000, 2010))
    p2.run(tmp_path / "o", tmp_path / "d", seeds, client=Mock(), kind="mock", modes=["O1"])
    got = pd.read_csv(tmp_path / "o/per_episode.csv")
    ref, _ = rs._x2_rows("O1", seeds, rs.M3_RUNS[0], Mock(), 9, rs.THRESHOLDS, ROOT, None, 5)
    g = got[got["checkpoint"] == rs.M3_RUNS[0]]
    np.testing.assert_array_equal(g["ws"].to_numpy(), [r["ws"] for r in ref])


def test_crash_is_recorded_and_mirrored(p2, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(p2.rs, "_x2_rows", boom)
    monkeypatch.setattr(p2.rs, "_preflight", lambda *a, **k: 9)
    res = p2.run(tmp_path / "o", tmp_path / "d", [2000], client=Mock(), kind="mock", modes=["O1"])
    assert not res["completed"]
    assert "boom" in (tmp_path / "d/o/errors.txt").read_text()
    assert json.loads((tmp_path / "d/o/manifest.json").read_text())["completed"] is False


def test_final_refuses_mock_client(p2, tmp_path):
    with pytest.raises(ValueError):
        p2.run(tmp_path / "o", tmp_path / "d", TEST, client=Mock(), kind="mock", final_test=True, frozen="x",
               git=fake_git())
    assert not (tmp_path / "o").exists() and not (tmp_path / "d").exists()


# ------------------------------------------------------------------------------------------------ P-068 import order
def test_gguf_loader_imports_torch_before_llama_cpp(p2):
    import inspect

    src = inspect.getsource(p2.cx.load_gguf_client)
    assert 0 <= src.find("import torch") < src.find("import llama_cpp")


# ------------------------------------------------------------------------------------------------ analysis (H-R4)
def _frames(delta=0.1, seeds=TEST):
    rows = []
    for arm in ("M2", "M2+M3'", "M2+M3'+M4'-Rule", "X2"):
        for mode in ("nominal", "O1", "O2", "O3"):
            for ck in "abc":
                for s in seeds:
                    v = 0.4 + (delta if arm == "X2" else 0.0)
                    rows.append({"arm": arm, "mode": mode, "checkpoint": ck, "seed": s, "ws": v, "success_E": v,
                                 "window_success_E": v if mode != "nominal" else np.nan,
                                 "window_n_E": 0 if mode == "nominal" else 5, "violations": 0, "cap_violations": 0,
                                 "reserved_violations": 0, "gamma_violations": 0, "n_triggers": 1})
    df = pd.DataFrame(rows)
    return df[df["arm"] == "X2"].copy(), df[df["arm"] != "X2"].copy()


def _calls(ok, late=0, inv=0, err=0):
    return [{"cause": c, "json_valid": c == "ok", "inference_latency_ms": 700.0, "tokens_in": 1, "tokens_out": 1}
            for c, n in (("ok", ok), ("discard_late", late), ("invalid_json", inv), ("error", err)) for _ in range(n)]


def test_analysis_measured_and_signs(an):
    x2, p1 = _frames()
    r = an.analyse(x2, p1, _calls(10))
    assert r["status"] == "measured" and r["infra_fraction"] == 0.0
    d = r["differences"]["X2_minus_rule"]
    assert d["window_success_E_ood"]["mean"] == pytest.approx(0.1)
    assert d["ws_nominal"]["mean"] == pytest.approx(0.1) and d["window_success_E_ood"]["n"] == 300
    assert set(r["differences"]) == {"X2_minus_rule", "X2_minus_M2M3"}
    assert r["descriptive_only"] is True and "passes" not in json.dumps(r)
    assert r["g_e4"]["violations"] == 0


def test_analysis_not_measured_above_half(an):
    x2, p1 = _frames()
    assert an.analyse(x2, p1, _calls(5, 2, 2, 1))["status"] == "measured"  # exactly 0.5
    r = an.analyse(x2, p1, _calls(4, 2, 2, 2))
    assert r["status"] == "not measured" and r["infra_fraction"] == pytest.approx(0.6)
    assert an.analyse(x2, p1, [])["status"] == "not measured"


def test_analysis_refuses_incomplete_seeds(an):
    x2, p1 = _frames()
    with pytest.raises(ValueError):
        an.analyse(x2[x2["seed"] != 9050], p1, _calls(1))
    with pytest.raises(ValueError):
        an.analyse(x2[x2["mode"] != "O3"], p1, _calls(1))
    with pytest.raises(ValueError):
        an.analyse(x2[x2["checkpoint"] != "c"], p1, _calls(1))
