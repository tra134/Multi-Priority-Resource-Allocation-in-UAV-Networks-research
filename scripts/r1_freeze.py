"""Frozen-record builder for direction (g) (spec 20.6 (e), A-72..A-82).

Writes the record that scripts/r1_test.py --final-test requires (keys of r1_test.verify_record, FROZEN_FILES and M3_RUNS
imported from r1_test so the two cannot diverge) plus informational keys: git commit, timestamp, sha256 of the other r1
scripts, run manifests, M3' training manifests and configs/train_residual.yaml, selected configuration, thresholds,
assumptions, test seeds, llm_client "none" (M4'-Rule only, no prompt; X2 is not frozen here).
Refuses if the tracked tree is not clean or --out exists. Self-checks with r1_test.verify_record. It never creates a
git tag, makes no network call, and reads no secrets.

  python scripts/r1_freeze.py --out <new file>.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import r1_test as rt

INFO_FILES = (
    "scripts/r1_analyse.py", "scripts/r1_thresholds.py", "scripts/r1_select_rule.py", "scripts/r1_freeze.py",
    "results/r1_thresholds_2026-12-14/manifest.json", "results/r1_select_rule_2026-12-14/manifest.json",
    *(f"{r}/manifest.json" for r in rt.M3_RUNS), "configs/train_residual.yaml",
)
ASSUMPTIONS = [f"A-{n}" for n in range(72, 83)]
TEST_SEEDS = [9000, 9099]


def _git(args, root=None):
    cmd = {"status": ["status", "--porcelain", "--untracked-files=no"], "head": ["rev-parse", "HEAD"]}[args]
    return subprocess.run(["git", *cmd], cwd=root or ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _need(root, rel) -> Path:
    p = Path(root) / rel
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing")
    return p


def build(root, thresholds, selection, out, git=None) -> dict:
    """Build, write and self-check the record. Returns it. Nothing is left at `out` unless the self-check passes."""
    root, out = Path(root), Path(out)
    git = git or (lambda a: _git(a, root))
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    if git("status"):
        raise RuntimeError("tracked tree is not clean (git status --porcelain --untracked-files=no)")
    script = _need(root, "scripts/r1_test.py")
    thr_p, sel_p = _need(root, thresholds), _need(root, selection)
    sha = rt._sha
    sel = json.loads(sel_p.read_text())
    thr = json.loads(thr_p.read_text())
    rec = {
        "script_sha256": sha(script), "thresholds_sha256": sha(thr_p), "selection_sha256": sha(sel_p),
        "checkpoints_sha256": {r: sha(_need(root, f"{r}/final.pt")) for r in rt.M3_RUNS},
        "files_sha256": {rel: sha(_need(root, rel)) for rel in rt.FROZEN_FILES},
        "info_files_sha256": {rel: sha(_need(root, rel)) for rel in INFO_FILES},
        "git_commit": git("head"), "timestamp": datetime.now(UTC).isoformat(),
        "selected_config_index": sel["selected_config_index"], "selected_gamma_r_ttl": sel["selected_gamma_r_ttl"],
        "thresholds": thr["checkpoints"], "assumptions": ASSUMPTIONS, "test_seeds": TEST_SEEDS, "llm_client": "none",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True))
    try:
        rt.verify_record(out, thr_p, sel_p, root, script)
    except Exception:
        out.unlink()
        raise
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default=str(rt.THRESHOLDS))
    ap.add_argument("--selection", default=str(rt.SELECTION))
    a = ap.parse_args(argv)
    try:
        rec = build(ROOT, a.thresholds, a.selection, a.out)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, TypeError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"wrote {a.out} (commit {rec['git_commit']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
