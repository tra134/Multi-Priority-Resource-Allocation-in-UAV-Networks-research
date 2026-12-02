"""scripts/f3_test.py preflight (spec 19.7c (h), (i), A-69). Written before the script.

API under test (pure, touches nothing on disk, no network, no LLM client):
    preflight(out_dir, counter_path, thresholds_path, frozen_thresholds_sha256, seeds, final_test: bool, arms) -> None
    raises f3_test.PreflightError(msg) on any violation.
Arms: A0, A1, A2, S5. Seeds must equal list(range(8000, 8100)). Only seed numbers are used as arguments here."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(8000, 8100))
ALL_ARMS = ["A0", "A1", "A2", "S5"]
CONTENT = b'{"thresholds": "fixture"}'


def _load():
    spec = importlib.util.spec_from_file_location("f3_test", ROOT / "scripts" / "f3_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def f3():
    return _load()


@pytest.fixture
def setup(tmp_path):
    thr = tmp_path / "in" / "thresholds.json"
    thr.parent.mkdir()
    thr.write_bytes(CONTENT)
    return {
        "out_dir": tmp_path / "out_new",
        "counter_path": tmp_path / "counter" / "calls.txt",
        "thresholds_path": thr,
        "frozen_thresholds_sha256": hashlib.sha256(CONTENT).hexdigest(),
        "seeds": list(SEEDS),
        "final_test": True,
        "arms": list(ALL_ARMS),
    }


def _snapshot(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size if p.is_file() else -1) for p in root.rglob("*"))


def test_all_good_passes_and_touches_nothing(f3, setup, tmp_path):
    before = _snapshot(tmp_path)
    assert f3.preflight(**setup) is None
    assert _snapshot(tmp_path) == before
    assert not setup["out_dir"].exists() and not setup["counter_path"].exists()


def test_existing_out_dir_rejected(f3, setup):
    setup["out_dir"].mkdir()
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_existing_nonempty_out_dir_rejected(f3, setup):
    setup["out_dir"].mkdir()
    (setup["out_dir"] / "x.txt").write_text("x")
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_existing_counter_rejected_when_a2(f3, setup):
    setup["counter_path"].parent.mkdir()
    setup["counter_path"].write_text("0")
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_counter_check_skipped_without_a2(f3, setup):
    setup["counter_path"].parent.mkdir()
    setup["counter_path"].write_text("0")
    setup["arms"] = ["A0", "A1", "S5"]
    assert f3.preflight(**setup) is None


def test_thresholds_sha_mismatch_rejected(f3, setup):
    setup["frozen_thresholds_sha256"] = "0" * 64
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_thresholds_content_changed_rejected(f3, setup):
    setup["thresholds_path"].write_bytes(CONTENT + b" ")
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_thresholds_missing_rejected(f3, setup):
    setup["thresholds_path"].unlink()
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


@pytest.mark.parametrize("seeds", [
    SEEDS[:-1],                      # subset (99 seeds)
    SEEDS[:50],                      # subset
    list(reversed(SEEDS)),           # descending
    SEEDS[1:] + SEEDS[:1],           # shuffled (rotated)
    list(range(8001, 8101)),         # one outside (8100)
    list(range(7999, 8099)),         # one outside (7999)
    list(range(1000, 1100)),         # calibration range
    SEEDS + [8100],                  # superset
    SEEDS + [8099],                  # duplicate
    [],
])
def test_bad_seeds_rejected(f3, setup, seeds):
    setup["seeds"] = seeds
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_final_test_flag_required(f3, setup):
    setup["final_test"] = False
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


@pytest.mark.parametrize("arms", [["A0", "A3"], ["a2"], ["A2", "S6"], [""]])
def test_unknown_arm_rejected(f3, setup, arms):
    setup["arms"] = arms
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)


def test_preflight_does_not_construct_llm_client(f3, setup, monkeypatch):
    from uavmec.control import llm_client

    def boom(*a, **k):
        raise AssertionError("LLM client constructed in preflight")

    monkeypatch.setattr(llm_client.OpenAICompatClient, "__init__", boom)
    assert f3.preflight(**setup) is None
    setup["final_test"] = False
    with pytest.raises(f3.PreflightError):
        f3.preflight(**setup)
