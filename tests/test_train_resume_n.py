"""S-G5 (spec 20.12, section 6): an interrupted and resumed training run at N = 16 must give final weights that are
bit-identical to an unbroken run, for both algorithm configs (M3' res_gru, M3'-U res_abl). Tiny settings, throwaway
folders under tmp_path, training seeds only (reset seeds 10000 + episode), no result is looked at."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "scripts" / "train.py")
N = 16
TINY = ["--env-config", f"configs/lin2025_v3_3_n{N}.yaml", "--n-sensors", str(N), "--set", "eval_every=1000",
        "--set", "ckpt_every=2", "--set", "rollout_episodes=1", "--set", "minibatch=20", "--set", "epochs=1"]
CASES = [("res_gru", "configs/train_residual.yaml"), ("res_abl", "configs/train_res_abl_unbounded.yaml")]


def run_train(*args):
    return subprocess.run([sys.executable, TRAIN, *args], check=False, capture_output=True, text=True, cwd=ROOT)


def differences(a, b, path="") -> list:
    """Every place where two nested checkpoint objects are not bit-identical."""
    import numpy as np
    import torch

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        ok = isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype \
            and a.shape == b.shape and torch.equal(a, b)
        return [] if ok else [path]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        ok = isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype \
            and a.shape == b.shape and a.tobytes() == b.tobytes()
        return [] if ok else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k} (key only on one side)" for k in set(a) ^ set(b)]
        for k in set(a) & set(b):
            out += differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path} (length {len(a)} vs {len(b)})"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if (a == b or (a != a and b != b)) else [path]  # noqa: PLR0124


def test_difference_helper_sees_a_single_changed_bit():
    import torch

    t = torch.zeros(3)
    u = t.clone()
    u[1] = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    assert differences({"a": [t]}, {"a": [t.clone()]}) == []
    assert differences({"a": [t]}, {"a": [u]}) == ["/a[0]"]


@pytest.mark.parametrize(("algo", "cfg"), CASES)
def test_resumed_run_at_n16_equals_unbroken_run(algo, cfg, tmp_path):
    import torch

    args = ["--algo", algo, "--train-config", cfg, *TINY]
    a, b = tmp_path / "unbroken", tmp_path / "resumed"
    r = run_train(*args, "--episodes", "4", "--out", str(a))
    assert r.returncode == 0, r.stderr
    r = run_train(*args, "--episodes", "2", "--out", str(b))
    assert r.returncode == 0, r.stderr
    assert not (b / "final.pt").exists() or torch.load(b / "final.pt", weights_only=False)["episode"] == 2
    r = run_train(*args, "--episodes", "4", "--out", str(b), "--resume")
    assert r.returncode == 0, r.stderr
    ca, cb = (torch.load(p / "final.pt", weights_only=False) for p in (a, b))
    assert ca["episode"] == cb["episode"] == 4
    assert len({k.split(".")[0] for k in ca["learner"]["actors"]}) == N  # one actor per sensor, none shared
    r = run_train(*args, "--episodes", "2", "--out", str(tmp_path / "short"))
    assert r.returncode == 0, r.stderr
    short = torch.load(tmp_path / "short" / "final.pt", weights_only=False)
    assert differences(ca["learner"]["actors"], short["learner"]["actors"])  # training changed the weights
    diff = differences(ca, cb)
    assert diff == [], f"resumed run differs from unbroken run at: {diff[:10]}"
    assert (a / "train_log.csv").read_text() == (b / "train_log.csv").read_text()
