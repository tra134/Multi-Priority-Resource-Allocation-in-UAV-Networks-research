"""scripts/c1_rc_failure_split.py (spec 16.7)."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fs = _load("c1_rc_failure_split", "c1_rc_failure_split.py")
c1 = _load("c1_nsweep_t", "c1_nsweep.py")


def test_refusals(tmp_path):
    assert fs.main(["--out", str(tmp_path / "a"), "--seeds-start", "5000", "--n-seeds", "1"]) == 2
    assert fs.main(["--out", str(tmp_path / "b"), "--seeds-start", "1000", "--n-seeds", "1"]) == 2
    assert fs.main(["--out", str(tmp_path), "--n-seeds", "1"]) == 2


def test_tiny_run_matches_c1(tmp_path):
    c1_out = tmp_path / "c1"
    assert c1.main(["--out", str(c1_out), "--regimes", "R-C", "--n-list", "8", "--n-seeds", "2",
                    "--workers", "1"]) == 0
    out = tmp_path / "split"
    assert fs.main(["--out", str(out), "--c1", str(c1_out), "--n-list", "8", "--n-seeds", "2",
                    "--workers", "1"]) == 0
    per = pd.read_csv(out / "per_episode.csv")
    assert len(per) == 2 * len(fs.POLICIES)
    classes = ["skip", "interference", "weak_link", "compute", "local_fail", "energy"]
    assert ((per["n_success"] + per[classes].sum(axis=1)) == 80).all()  # N H = 8 x 10 tasks
    ratio = pd.read_csv(out / "ratio.csv")
    assert list(ratio["N"]) == [8] and ratio["best_centralised"].iloc[0] in fs.CENTRALISED
