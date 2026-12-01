"""scripts/make_paper_numbers.py: every number in the paper comes from a stored artifact (CLAUDE.md Rule 4)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mpn", ROOT / "scripts" / "make_paper_numbers.py")
mpn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mpn)


def test_fmt_and_macro_names():
    assert mpn.f3(0.97456) == "0.975"
    assert mpn.f1(5.7125) == "5.7"
    assert mpn.macro("numCtwoMaddpgVtwo", "0.967") == "\\newcommand{\\numCtwoMaddpgVtwo}{0.967}"
    with pytest.raises(ValueError):
        mpn.macro("num2bad", "1")  # LaTeX macro names are letters only


ARTIFACTS = ROOT / "results" / "c2_drl_eval_2026-12-01" / "summary.csv"


@pytest.mark.skipif(not ARTIFACTS.exists(), reason="results/ is local (gitignored)")
def test_generated_numbers_match_artifacts(tmp_path):
    assert mpn.main(["--out", str(tmp_path)]) == 0
    text = (tmp_path / "numbers.tex").read_text()
    s = pd.read_csv(ARTIFACTS)
    m = s[(s.regime == "v3_2e") & (s.policy == "POS_MADDPG_NOMA") & (s.kind == "learned_method")]
    assert f"{{{m.success_mean.iloc[0]:.3f}}}" in text.split("numCtwoMaddpgVthree}")[1].splitlines()[0]
    for t in ("tab_repro.tex", "tab_vthreeone.tex", "tab_robust.tex", "tab_nsweep.tex", "tab_ctwo.tex"):
        assert (tmp_path / t).read_text().count("\\\\") >= 2
    assert (tmp_path / "manifest.json").exists()
