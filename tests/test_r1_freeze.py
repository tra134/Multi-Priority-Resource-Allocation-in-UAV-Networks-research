"""scripts/r1_freeze.py: frozen-record builder for spec 20.6 (e). Fake root and fake git only; no tag, no results/."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import r1_freeze as rf
import r1_test as rt

THR_REL = "results/r1_thresholds_2026-12-14/thresholds.json"
SEL_REL = "results/r1_select_rule_2026-12-14/selection.json"


def _w(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


@pytest.fixture
def fake(tmp_path):
    root = tmp_path / "repo"
    for rel in (*rt.FROZEN_FILES, *rf.INFO_FILES, "scripts/r1_test.py"):
        _w(root, rel, f"content of {rel}")
    for run in rt.M3_RUNS:
        _w(root, f"{run}/final.pt", f"ck {run}")
    thr = {"schema": "m4_thresholds_v1", "manifest": {}, "checkpoints": {r: {"tau": 1.5} for r in rt.M3_RUNS} | {"X1": {"tau": 2}}}
    _w(root, THR_REL, json.dumps(thr))
    sel = {"selected_config_index": 9, "selected_gamma_r_ttl": [2.0, 0, 5]}
    _w(root, SEL_REL, json.dumps(sel))
    return root


def git_ok(args):
    return {"status": "", "head": "abc123"}[args]


def git_dirty(args):
    return {"status": " M scripts/r1_test.py\n", "head": "abc123"}[args]


def build(root, out, git=git_ok):
    return rf.build(root, root / THR_REL, root / SEL_REL, out, git=git)


def test_roundtrip_accepted_by_verify_record(fake, tmp_path):
    out = tmp_path / "frozen.json"
    build(fake, out)
    rt.verify_record(out, fake / THR_REL, fake / SEL_REL, fake, fake / "scripts/r1_test.py")


def test_required_and_info_keys(fake, tmp_path):
    out = tmp_path / "frozen.json"
    rec = build(fake, out)
    assert rec == json.loads(out.read_text())
    for k in ("script_sha256", "thresholds_sha256", "selection_sha256", "checkpoints_sha256", "files_sha256"):
        assert k in rec
    assert set(rec["files_sha256"]) == set(rt.FROZEN_FILES)
    assert set(rec["checkpoints_sha256"]) == set(rt.M3_RUNS)
    assert rec["git_commit"] == "abc123"
    assert rec["llm_client"] == "none"
    assert rec["test_seeds"] == [9000, 9099]
    assert rec["selected_config_index"] == 9
    assert rec["selected_gamma_r_ttl"] == [2.0, 0, 5]
    assert rec["thresholds"]["X1"] == {"tau": 2}
    assert rec["assumptions"] == [f"A-{n}" for n in range(72, 83)]
    assert "timestamp" in rec
    for rel in rf.INFO_FILES:
        assert rec["info_files_sha256"][rel] == hashlib.sha256((fake / rel).read_bytes()).hexdigest()


def test_dirty_tree_refused_and_nothing_written(fake, tmp_path):
    out = tmp_path / "frozen.json"
    with pytest.raises(RuntimeError, match="not clean"):
        build(fake, out, git=git_dirty)
    assert not out.exists()


def test_existing_out_refused(fake, tmp_path):
    out = tmp_path / "frozen.json"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        build(fake, out)
    assert out.read_text() == "keep"


def test_missing_checkpoint_refused(fake, tmp_path):
    (fake / rt.M3_RUNS[1] / "final.pt").unlink()
    out = tmp_path / "frozen.json"
    with pytest.raises(FileNotFoundError):
        build(fake, out)
    assert not out.exists()


def test_selfcheck_failure_removes_output(fake, tmp_path, monkeypatch):
    def bad(*a, **k):
        raise ValueError("mismatch")

    monkeypatch.setattr(rt, "verify_record", bad)
    out = tmp_path / "frozen.json"
    with pytest.raises(ValueError, match="mismatch"):
        build(fake, out)
    assert not out.exists()


def test_main_cli_refuses_existing(fake, tmp_path, monkeypatch):
    out = tmp_path / "x.json"
    out.write_text("{}")
    monkeypatch.setattr(rf, "ROOT", fake)
    assert rf.main(["--out", str(out)]) == 2
