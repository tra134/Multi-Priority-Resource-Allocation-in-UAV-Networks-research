"""F2 guard (spec 19.4b (a)): the MLP fast loop stays bit-identical.

Reference arrays were generated from the unchanged HEAD code (commit 56d0eee) by loading the E2 final.pt of
fast_loop_v3_3_seed0 / seed1 through the existing e2_tune._learner path and running greedy act and uncertainty on
validation seeds 2000 and 2050 for all 10 slots. Tolerance 0. results/ is gitignored: the test skips if the
checkpoint folder is absent.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "e2_runs_2026-12-01"
REF = ROOT / "tests" / "data" / "f2_mlp_reference"
SEEDS = (2000, 2050)
NAMES = ("fast_loop_v3_3_seed0", "fast_loop_v3_3_seed1")


def _load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_reference(run_dir) -> dict:
    """Greedy act and uncertainty of a stored fast-loop checkpoint on SEEDS, all slots."""
    e2 = _load_script("e2t_ref", "e2_tune.py")
    env = e2._env()
    lrn, _ = e2._learner(str(run_dir), env)
    u, acts, alphas = [], [], []
    for seed in SEEDS:
        obs, info = env.reset(seed=seed)
        state = info["state"]
        for _t in range(env.cfg.n_slots):
            u.append(lrn.uncertainty(state))
            a = lrn.act(obs, state, explore=False)
            acts.append([[x.target, x.subcarrier, x.power_frac, x.bw_frac] for x in a])
            alphas.append(np.asarray(lrn.last_alphas, float))
            obs, _r, _te, _tr, info = env.step(a)
            state = info["state"]
    n = env.cfg.n_slots
    return {"u": np.asarray(u, np.float64).reshape(len(SEEDS), n),
            "acts": np.asarray(acts, np.float64).reshape(len(SEEDS), n, -1, 4),
            "alphas": np.asarray(alphas, np.float64).reshape(len(SEEDS), n, -1)}


@pytest.mark.parametrize("name", NAMES)
def test_mlp_fast_loop_bit_identical_to_head(name):
    if not (RUNS / name / "final.pt").exists():
        pytest.skip(f"checkpoint folder {RUNS / name} absent (results/ is gitignored); guard runs locally only")
    ref = np.load(REF / f"{name}.npz")
    now = compute_reference(RUNS / name)
    for k in ("u", "acts", "alphas"):
        np.testing.assert_array_equal(now[k], ref[k], err_msg=f"{name}:{k}")
