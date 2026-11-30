"""notebooks/kaggle_c2.ipynb: the 12 compact DRL runs of spec Section 16.5 on Kaggle."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle_c2.ipynb"


def cells():
    nb = json.loads(NB.read_text())
    return ["".join(c["source"]) for c in nb["cells"]], nb


def test_valid_and_kaggle_paths():
    srcs, nb = cells()
    assert nb["nbformat"] == 4
    text = "\n".join(srcs)
    assert "google.colab" not in text and "/content/" not in text
    assert "/kaggle/working/c2" in text


def test_code_ref_contains_c2_code():
    srcs, _ = cells()
    assert any('CODE_REF = "1045bc2"' in s for s in srcs)


def _runs():
    srcs, _ = cells()
    src = next(s for s in srcs if s.lstrip().startswith("RUNS ="))
    return ast.literal_eval(src.split("=", 1)[1].split("\n\n", 1)[0].strip())


def test_exactly_the_twelve_registered_runs():
    runs = _runs()
    want = {(a, r, s) for a in ("maddpg", "mappo") for r in ("v1_2", "v3_2e") for s in (0, 1, 2)}
    assert {(a, r, s) for a, r, s in runs} == want and len(runs) == 12


def test_launcher_uses_registered_settings():
    srcs, _ = cells()
    text = "\n".join(srcs)
    assert '"v1_2": "configs/lin2025_v1_2.yaml"' in text
    assert '"v3_2e": "configs/lin2025_v3_2e_eta005_rho16.yaml"' in text
    for cfg in ("configs/lin2025_v1_2.yaml", "configs/lin2025_v3_2e_eta005_rho16.yaml"):
        assert (ROOT / cfg).exists()
    assert "--mode" in text and '"POS"' in text and "--resume" in text
    assert "--episodes" not in text.split("# --- full runs ---")[1]  # A-23 episode count unchanged
