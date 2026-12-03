"""Colab driver for the M3' training (spec 20.6 (c), O-31): 3 seeds x 50 000 episodes, `--resume`, periodic mirror of the
checkpoint folder to Google Drive.

Training runs in a local folder (fast disk) and a mirror loop copies ckpt.pt, the logs and the history to the Drive
folder every --mirror-every seconds (copy to a temp name, then rename, so Drive never holds a half-written file).
On start, a seed whose local folder is missing is restored from Drive first, so a disconnected runtime continues from
the last mirrored checkpoint. Checkpoints are written by train.py every 500 episodes (configs/train_residual.yaml).
Refuses to run unless the tracked tree is clean and, if given, HEAD equals --expect-commit. Training reset seeds are
10000 + seed * 1000000 + episode; validation seeds 2000+ are the monitor only; no test seed is touched.

Colab cells (after the repository is cloned and `pip install -e .`):
  from google.colab import drive; drive.mount('/content/drive')
  !python scripts/colab_m3_train.py --drive-dir /content/drive/MyDrive/uavmec_r1 --expect-commit <sha>
Run it again after a disconnect: it resumes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIRROR_FILES = ("ckpt.pt", "final.pt", "train_log.csv", "eval_log.csv", "manifest.json", "manifest_history.jsonl")


def train_command(seed: int, out: Path, episodes: int, python: str = sys.executable) -> list[str]:
    """The exact train.py call for one seed (always with --resume)."""
    return [python, "scripts/train.py", "--algo", "res_gru", "--seed", str(seed),
            "--env-config", "configs/lin2025_v3_3.yaml", "--train-config", "configs/train_residual.yaml",
            "--episodes", str(episodes), "--out", str(out), "--resume"]


def mirror(src: Path, dst: Path) -> list[str]:
    """Copy the MIRROR_FILES that are newer or different from src to dst (temp name, then rename)."""
    dst.mkdir(parents=True, exist_ok=True)
    done = []
    for name in MIRROR_FILES:
        f = src / name
        if not f.exists():
            continue
        g = dst / name
        if g.exists() and g.stat().st_size == f.stat().st_size and g.stat().st_mtime >= f.stat().st_mtime:
            continue
        tmp = dst / f".{name}.tmp"
        shutil.copy2(f, tmp)
        os.replace(tmp, g)
        done.append(name)
    return done


def restore(drive: Path, local: Path) -> bool:
    """Restore a seed from Drive if the local folder has no checkpoint. Returns True if something was copied."""
    if (local / "ckpt.pt").exists() or not (drive / "ckpt.pt").exists():
        return False
    mirror(drive, local)
    return True


def git_state() -> tuple[str, bool]:
    def run(*a):
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-dir", required=True)
    ap.add_argument("--local-dir", default="/content/r1_runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=50_000)
    ap.add_argument("--parallel", type=int, default=3, help="number of seeds trained at the same time")
    ap.add_argument("--mirror-every", type=float, default=120.0)
    ap.add_argument("--expect-commit", default=None)
    args = ap.parse_args(argv)
    head, dirty = git_state()
    if dirty or (args.expect_commit and not head.startswith(args.expect_commit)):
        print(f"refuse: HEAD {head[:10]} dirty={dirty} expect={args.expect_commit}", file=sys.stderr)
        return 2
    drive, local = Path(args.drive_dir), Path(args.local_dir)
    local.mkdir(parents=True, exist_ok=True)
    drive.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", UAVMEC_TORCH_THREADS="1")
    pending, running, rc = list(args.seeds), {}, {}
    stop = threading.Event()

    def loop():
        while not stop.wait(args.mirror_every):
            for s in args.seeds:
                if (local / f"seed{s}").exists():
                    mirror(local / f"seed{s}", drive / f"seed{s}")

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    print(f"commit {head} episodes {args.episodes} seeds {args.seeds} parallel {args.parallel}", flush=True)
    while pending or running:
        while pending and len(running) < args.parallel:
            s = pending.pop(0)
            restore(drive / f"seed{s}", local / f"seed{s}")
            log = (local / f"seed{s}.log").open("a")
            running[s] = subprocess.Popen(train_command(s, local / f"seed{s}", args.episodes), cwd=ROOT, env=env,
                                          stdout=log, stderr=subprocess.STDOUT)
            print(f"started seed {s}", flush=True)
        for s, p in list(running.items()):
            if p.poll() is not None:
                rc[s] = p.returncode
                del running[s]
                mirror(local / f"seed{s}", drive / f"seed{s}")
                shutil.copy2(local / f"seed{s}.log", drive / f"seed{s}.log")
                print(f"seed {s} exit {rc[s]}", flush=True)
        time.sleep(5)
    stop.set()
    return 0 if all(v == 0 for v in rc.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
