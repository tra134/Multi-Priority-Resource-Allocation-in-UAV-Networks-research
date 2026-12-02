"""Freeze record for the F3 test run (spec 19.5, 19.7b item 9, 19.7c item 10, A-65, A-68, A-69).

Hashes every listed file, verifies the reviewed constants in EXPECT, checks that the checkpoint
manifests match the weights, that scripts and configs are tracked and unmodified, that the call
counter file does not exist yet, and that nothing refers to the held-out test seeds 8000-8099.
Writes OUT/frozen.json. It never creates a git tag, makes no network call, and reads no secrets.

    python scripts/f3_freeze.py --items items.json --root DIR --out NEW_DIR [--allow-dirty]
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

GROUPS = ("weights", "configs", "thresholds", "selections", "prompts", "scripts")
SEED_DIRS = ("fast_loop_gru_seed0", "fast_loop_gru_seed1", "fast_loop_gru_seed2")
REQUIRED_PROMPTS = (
    "prompt_m4_fixture.txt",
    "prompt_m4_worstcase.txt",
    "prompt_report.json",
    "system_message.txt",
)
REQUIRED_KEYS = ("pacing", "cap", "counter_path", "rule", "llm_model", "cache_dir", "retry_429_s")
KNOWN_KEYS = ("files",) + REQUIRED_KEYS
COMPUTED_KEYS = (
    "sha256",
    "counter_path_absent",
    "git_commit",
    "prompts_rendered",
    "items",
    "items_sha256",
    "timestamp",
    "dirty",
    "dirty_status",
)
TRACKED_GROUPS = ("scripts", "configs")
SEED_RE = re.compile(r"(?<![0-9a-f])80\d\d(?![0-9a-f])")
SEED_RANGE_RE = re.compile(r"(?<![0-9a-f])80\d\d\s*[-\u2013]\s*80\d\d(?![0-9a-f])")
SEL_FILES = {
    "selection_rule.json": ("rule", ("a_I", "a_N", "r")),
    "selection_heuristic.json": ("heuristic", ("m", "k", "s")),
    "selection_pd.json": ("pd", ("eta_E", "lam0")),
}

# Reviewed constant. Read at call time (tests replace it).
EXPECT = {
    "rule": {"a_I": 1.5, "a_N": 1.0, "r": 0, "a_E": 2.5, "ttl": 3},
    "heuristic": {"m": 2, "k": 3, "s": 2},
    "pd": {"eta_E": 0.1, "lam0": 0},
    "thresholds_sha256": "1ad7b4e42408fd2242cf5da637c662fcd37631b84381a1a3e046b45e42032ac6",
    "llm_model": "qwen/qwen3.8-27b",
    "cap": 2500,
    "pacing": {"p_base": 1.0, "p_max": 8.0, "N": 5},
    "cache_dir": None,
    "retry_429_s": [],
}


class FreezeError(Exception):
    pass


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(root: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else root / p


def _seed_ints(obj, under_seed: bool) -> bool:
    """True if an integer 8000-8099 sits under a key whose name contains 'seed'."""
    if isinstance(obj, dict):
        return any(
            _seed_ints(v, under_seed or "seed" in str(k).lower()) for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple)):
        return any(_seed_ints(v, under_seed) for v in obj)
    return (
        under_seed and isinstance(obj, int) and not isinstance(obj, bool) and 8000 <= obj <= 8099
    )


def _seed_ranges(obj) -> str | None:
    """A reason if a string holds a seed range token or a list of >= 2 ints all in 8000-8099."""
    if isinstance(obj, dict):
        for v in obj.values():
            r = _seed_ranges(v)
            if r:
                return r
    elif isinstance(obj, (list, tuple)):
        ints = [v for v in obj if isinstance(v, int) and not isinstance(v, bool)]
        if len(obj) >= 2 and len(ints) == len(obj) and all(8000 <= v <= 8099 for v in ints):
            return "a list of integers all in 8000-8099"
        for v in obj:
            r = _seed_ranges(v)
            if r:
                return r
    elif isinstance(obj, str) and SEED_RANGE_RE.search(obj):
        return f"a seed range token 8000-8099 in the string {obj!r}"
    return None


def _check_seed_guard(items: dict) -> None:
    if _seed_ints(items, False):
        raise FreezeError("a seed in 8000-8099 appears under a seed key in the items")
    why = _seed_ranges(items)
    if why:
        raise FreezeError(f"{why} appears in the items")
    paths = []
    files = items.get("files")
    if isinstance(files, dict):
        for lst in files.values():
            if isinstance(lst, list):
                paths.extend(p for p in lst if isinstance(p, str))
    if isinstance(items.get("counter_path"), str):
        paths.append(items["counter_path"])
    for p in paths:
        if SEED_RE.search(p):
            raise FreezeError(f"a seed token 8000-8099 appears in path {p}")


def _load_json(p: Path, what: str):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise FreezeError(f"cannot read {what}: {e}") from e


def _single(group_paths, basename: str, group: str) -> str:
    found = [p for p in group_paths if Path(p).name == basename]
    if len(found) != 1:
        raise FreezeError(f"group {group} must hold exactly one {basename}, found {len(found)}")
    return found[0]


def _status_paths(status: str) -> list[str]:
    out = []
    for line in status.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ")[-1]
        out.append(path.strip('"'))
    return out


def build_frozen(items, root, *, timestamp=None, git_commit=None, git=None) -> dict:
    root = Path(root)
    if not isinstance(items, dict):
        raise FreezeError("items must be a JSON object")
    files = items.get("files")
    if not isinstance(files, dict):
        raise FreezeError("items['files'] must be an object of groups")
    for k in REQUIRED_KEYS:
        if k not in items:
            raise FreezeError(f"missing required key {k}")
    for k in items:
        if k in COMPUTED_KEYS:
            raise FreezeError(f"key {k} is computed and may not be supplied")
    _check_seed_guard(items)

    # reviewed constants
    for k in ("rule", "llm_model", "cap", "pacing", "cache_dir", "retry_429_s"):
        if items[k] != EXPECT[k] or type(items[k]) is not type(EXPECT[k]):
            raise FreezeError(f"{k} differs from the reviewed value: {items[k]!r}")

    for g in GROUPS:
        lst = files.get(g)
        if not isinstance(lst, list) or not lst:
            raise FreezeError(f"group {g} is missing or empty")
        for p in lst:
            if not isinstance(p, str):
                raise FreezeError(f"non-string path in group {g}")

    # weights layout
    weights = files["weights"]
    if len(weights) != 3 or len(set(weights)) != 3:
        raise FreezeError("weights must be exactly 3 distinct files")
    wdirs = []
    for p in weights:
        pp = Path(p)
        if pp.name != "final.pt":
            raise FreezeError(f"weights file must be named final.pt: {p}")
        wdirs.append(pp.parent.name)
    if sorted(wdirs) != sorted(SEED_DIRS):
        raise FreezeError(f"weights must sit under {SEED_DIRS}, got {wdirs}")

    prompt_names = {Path(p).name for p in files["prompts"]}
    for n in REQUIRED_PROMPTS:
        if n not in prompt_names:
            raise FreezeError(f"prompts group lacks {n}")

    # existence and hashes
    sha: dict[str, dict[str, str]] = {}
    for g in GROUPS:
        sha[g] = {}
        for p in files[g]:
            fp = _resolve(root, p)
            if not fp.is_file():
                raise FreezeError(f"not a file: {p}")
            sha[g][p] = _sha256_file(fp)
    prompts_rendered = {Path(p).name: h for p, h in sha["prompts"].items()}

    # manifests
    thr_rel = _single(files["thresholds"], "thresholds.json", "thresholds")
    if sha["thresholds"][thr_rel] != EXPECT["thresholds_sha256"]:
        raise FreezeError("thresholds.json sha256 differs from the reviewed value")
    thr = _load_json(_resolve(root, thr_rel), "thresholds.json")
    try:
        cks = thr["manifest"]["checkpoints"]
        if not isinstance(cks, dict):
            raise TypeError("checkpoints is not an object")
    except (KeyError, TypeError) as e:
        raise FreezeError(f"thresholds.json lacks manifest.checkpoints: {e}") from e
    for p in weights:
        d = Path(p).parent.name
        keys = [k for k in cks if Path(str(k)).name == d]
        if len(keys) != 1:
            raise FreezeError(f"thresholds manifest must hold exactly one checkpoint {d}")
        entry = cks[keys[0]]
        if not isinstance(entry, dict) or entry.get("final_pt_sha256") != sha["weights"][p]:
            raise FreezeError(f"thresholds manifest final_pt_sha256 does not match {p}")

    sels = files["selections"]
    if sorted(Path(p).name for p in sels) != sorted(SEL_FILES):
        raise FreezeError(f"selections group must be exactly {sorted(SEL_FILES)}")
    for name, (ekey, fields) in SEL_FILES.items():
        rel = _single(sels, name, "selections")
        sel = _load_json(_resolve(root, rel), name)
        choice = sel.get("choice") if isinstance(sel, dict) else None
        if not isinstance(choice, dict):
            raise FreezeError(f"{name} has no choice object")
        for f in fields:
            if f not in choice or choice[f] != EXPECT[ekey][f]:
                raise FreezeError(f"{name} choice {f} differs from the reviewed value")

    # counter path
    cp_raw = items["counter_path"]
    if not isinstance(cp_raw, str) or not cp_raw:
        raise FreezeError("counter_path must be a non-empty string")
    cp = Path(cp_raw)
    if cp.exists() or cp.is_symlink():
        raise FreezeError(f"counter file already exists: {cp_raw}")
    if cp.parent.exists() and not cp.parent.is_dir():
        raise FreezeError(f"counter parent is not a directory: {cp.parent}")

    # git
    dirty_lines: list[str] = []
    if git is not None:
        for g in TRACKED_GROUPS:
            for p in files[g]:
                try:
                    git(["ls-files", "--error-unmatch", str(_resolve(root, p))])
                except Exception as e:
                    raise FreezeError(f"{g} file not tracked by git: {p}") from e
        status = git(["status", "--porcelain", "--untracked-files=no"])
        dirty_lines = [ln for ln in status.splitlines() if ln.strip()]
        changed = _status_paths(status)
        for g in TRACKED_GROUPS:
            for p in files[g]:
                ap = str(_resolve(root, p))
                for sp in changed:
                    if ap == sp or ap.endswith("/" + sp) or p == sp:
                        raise FreezeError(f"{g} file modified relative to git: {p}")
        if git_commit is None:
            git_commit = git(["rev-parse", "HEAD"]).strip()
    if not git_commit:
        raise FreezeError("git commit unknown")

    if timestamp is None:
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    items_copy = copy.deepcopy(items)
    blob = json.dumps(items, sort_keys=True, separators=(",", ":"))
    result = {k: copy.deepcopy(v) for k, v in items.items() if k != "files"}
    result.update(
        {
            "sha256": sha,
            "prompts_rendered": prompts_rendered,
            "items": items_copy,
            "items_sha256": hashlib.sha256(blob.encode()).hexdigest(),
            "counter_path_absent": True,
            "git_commit": git_commit,
            "timestamp": timestamp,
            "dirty": bool(dirty_lines),
        }
    )
    if dirty_lines:
        result["dirty_status"] = dirty_lines
    return result


def _default_git(root: Path):
    def run(args):
        r = subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, check=True
        )
        return r.stdout

    return run


def main(argv=None, git=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    root = Path(args.root)
    if out.exists() or out.is_symlink():
        print(f"refused: out dir exists: {out}", file=sys.stderr)
        return 2
    try:
        items = json.loads(Path(args.items).read_text())
        if git is None:
            git = _default_git(root)
        fr = build_frozen(items, root, git=git)
        if fr["dirty"] and not args.allow_dirty:
            raise FreezeError("working tree has tracked modifications (use --allow-dirty)")
        text = json.dumps(fr, indent=2, sort_keys=True) + "\n"
        out.mkdir(parents=True)
        try:
            (out / "frozen.json").write_text(text)
        except OSError:
            shutil.rmtree(out, ignore_errors=True)
            raise
    except (FreezeError, OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"wrote {out / 'frozen.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
