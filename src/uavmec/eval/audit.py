"""Helpers of the audit tests T-6, T-7, T-9, T-11, T-A1, T-A2, T-A8 (docs/lin2025_spec.md Section 14).

Pure functions plus thin wrappers around `LinMECEnv`. Nothing here trains anything, calls an LLM,
or changes an environment default. The tests only ask consistency questions; they are never used
to choose or tune an assumption (Section 14, "May NOT be used for").
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from uavmec.config import LinConfig, load_config
from uavmec.env.lin_env import LinMECEnv
from uavmec.env.local import local_latency
from uavmec.env.types import SensorAction

ROOT = Path(__file__).resolve().parents[3]
GRID_L = [x / 4 for x in range(-40, 81)]  # -10 .. +20 dB, 0.25 dB steps (T-5 and T-6 grid)
BANDWIDTH_READINGS = {"250": 250.0e6, "62.5": 62.5e6}  # A-3 per carrier / S-3 A3-total split
SHARING_RULES = ("independent", "proportional", "equal", "sequential")
N_BOOT, BOOT_SEED = 10_000, 0
DROP_PP, SIC_PP = 20.0, 15.0  # T-9 signatures (Lin Fig. 5a, Table 2); consistency check only


# ---------------------------------------------------------------- configs and statistics
def make_cfg(
    base: str | Path, n_sensors: int, bandwidth_hz: float | None = None, sharing: str | None = None,
    loss_db: float | None = None,
) -> LinConfig:
    """Config from a YAML with in-memory overrides (bandwidth reading, sharing rule, A-44 loss)."""
    over: dict = {"n_sensors": n_sensors}
    if bandwidth_hz is not None:
        over["bandwidth_hz"] = float(bandwidth_hz)
    if sharing is not None:
        over["bandwidth_sharing"] = sharing
    if loss_db is not None:
        over["extra_link_loss_db"] = float(loss_db)
    return load_config(base, **over)


def mean_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI over episodes (NaNs dropped), fixed RNG."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(v.mean()), float(lo), float(hi)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- oracle (T-7)
def oracle_flags(env: LinMECEnv) -> tuple[np.ndarray, np.ndarray]:
    """Per sensor of the current slot: (local option succeeds, some UAV alone on a carrier succeeds).

    Offload alone: full power p_max, full carrier bandwidth B, no co-channel interference,
    R*_nk = B log2(1 + g_nk p_max / sigma^2); success iff R* >= R_0 and C_n / R* <= D_n.
    The energy condition is ignored (a relaxation), so the union upper-bounds every policy
    (spec Section 14, T-7).
    """
    cfg = env.cfg
    bits = np.asarray(env.task_sizes, dtype=float)
    ddl = np.asarray(env.task_deadlines, dtype=float)
    local_ok = local_latency(bits, cfg.c_cyc, cfg.f_sensor_hz) <= ddl
    snr = np.asarray(env.channel_gain) * cfg.p_max_w / cfg.noise_w  # (N, K)
    rate = cfg.subcarrier_bw_hz * np.log2(1.0 + snr)
    with np.errstate(divide="ignore"):
        lat = bits[:, None] / rate
    off_ok = ((rate >= cfg.rate_req_bps) & (lat <= ddl[:, None])).any(axis=1)
    return local_ok, off_ok


def oracle_episode(env: LinMECEnv, seed: int) -> dict:
    """Oracle counts over one episode (all slots). Actions are irrelevant: tasks do not depend on them."""
    env.reset(seed=seed)
    n_tasks = n_oracle = n_off = 0
    local_action = [SensorAction(0, 0, 0.0, 0.0) for _ in range(env.cfg.n_sensors)]
    while True:
        local_ok, off_ok = oracle_flags(env)
        n_tasks += local_ok.size
        n_oracle += int((local_ok | off_ok).sum())
        n_off += int(off_ok.sum())
        _o, _r, term, trunc, _i = env.step(local_action)
        if term or trunc:
            break
    return {"n_tasks": n_tasks, "n_oracle": n_oracle, "n_offload_only": n_off}


def oracle_rates(cfg: LinConfig, seeds) -> dict:
    """Per-episode oracle success rate: POS oracle (local or offload) and offload-only (FOS oracle)."""
    env = LinMECEnv(cfg, sic=True, mode="POS")
    rows = [oracle_episode(env, s) for s in seeds]
    return {
        "pos": np.array([r["n_oracle"] / r["n_tasks"] for r in rows]),
        "offload_only": np.array([r["n_offload_only"] / r["n_tasks"] for r in rows]),
    }


# ---------------------------------------------------------------- T-6 replay
_T5 = None


def _t5():
    """The T-5 replay constants (Table 3/4 slot); loaded from scripts/run_t5.py, which stays unchanged."""
    global _T5
    if _T5 is None:
        spec = importlib.util.spec_from_file_location("run_t5", ROOT / "scripts" / "run_t5.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _T5 = mod
    return _T5


def _table4_setup(cfg: LinConfig, reading: str, loss_db: float) -> tuple[LinMECEnv, list[SensorAction]]:
    """The Table 4 slot (positions, tasks, gains, actions) loaded into a LinMECEnv, before the step."""
    t5 = _t5()
    if reading not in ("R1", "R2"):
        raise ValueError(reading)
    if cfg.n_sensors != 8:
        raise ValueError("Table 4 has 8 sensors")
    env = LinMECEnv(cfg, sic=True, mode="POS")
    env.reset(seed=0)
    env.sensor_pos = np.array([s[1] for s in t5.SENSORS], dtype=float)
    env.uav_pos = t5.UAV_POS.copy()
    env.task_sizes = np.array([s[2] * 1e6 for s in t5.SENSORS])
    env.task_deadlines = np.array([s[3] for s in t5.SENSORS])
    env.battery = np.full(8, cfg.sensor_battery_j[1])
    d2 = np.sum((env.sensor_pos[:, None, :] - env.uav_pos[None, :, :]) ** 2, axis=-1)
    env.channel_gain = cfg.beta0 * 10.0 ** (-loss_db / 10.0) / (cfg.uav_height_m**2 + d2)  # A-44, as in T-5
    actions = []
    for name, _pos, _c, _d, act, _ok in t5.SENSORS:
        if act is None:
            actions.append(SensorAction(target=0))
            continue
        target = 1 if (reading == "R2" and name in t5.R2_UAV0) else 2
        _, carrier, bw, p = act
        actions.append(SensorAction(target=target, subcarrier=carrier, power_frac=p / 100, bw_frac=bw / 100))
    return env, actions


def table4_replay(cfg: LinConfig, reading: str, loss_db: float) -> list[dict]:
    """One LinMECEnv step on the Table 4 slot under reading R1 or R2, with T-5 gain injection."""
    t5 = _t5()
    env, actions = _table4_setup(cfg, reading, loss_db)
    *_, info = env.step(actions)
    rows = []
    for s, o in zip(t5.SENSORS, info["outcomes"], strict=True):
        rows.append({
            "sensor": s[0], "mode": o.mode, "sim_success": bool(o.success), "paper_success": s[5],
            "match": bool(o.success) == s[5], "fail_reason": o.fail_reason or "",
            "rate_mbps": None if o.rate_bps is None else round(o.rate_bps / 1e6, 2),
            "latency_ms": round(o.latency_s * 1e3, 2) if math.isfinite(o.latency_s) else float("inf"),
        })
    return rows


def t6_scores(cfg: LinConfig, grid=GRID_L) -> pd.DataFrame:
    """Score (matching sensors of 8) under R1 and R2 for every L of the grid."""
    rows = []
    for L in grid:
        sc = {rd: sum(r["match"] for r in table4_replay(cfg, rd, L)) for rd in ("R1", "R2")}
        rows.append({"L_db": L, "score_R1": sc["R1"], "score_R2": sc["R2"]})
    return pd.DataFrame(rows)


def intervals(values, step: float = 0.25) -> list[tuple[float, float, int]]:
    """Contiguous runs (lo, hi, n) of a sorted grid list."""
    vals = sorted(values)
    if not vals:
        return []
    runs, cur = [], [vals[0]]
    for a, b in itertools.pairwise(vals):
        if abs((b - a) - step) < 1e-9:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    return [(r[0], r[-1], len(r)) for r in runs]


def feasible_sets(df: pd.DataFrame) -> dict:
    """F_R1, F_R2 (8/8 under that reading), F = both, and the best summed score reached by any L."""
    r1 = [float(x) for x in df.loc[df["score_R1"] == 8, "L_db"]]
    r2 = [float(x) for x in df.loc[df["score_R2"] == 8, "L_db"]]
    both = sorted(set(r1) & set(r2))
    return {"R1": r1, "R2": r2, "both": both, "best_score": int((df["score_R1"] + df["score_R2"]).max())}


def t6_label(cells: dict) -> str:
    """Report label of Section 14 (T-6): non-discriminating / single cell / empty. Never selects a cell."""
    nonempty = [c for c, v in cells.items() if v["both"]]
    disjoint = [c for c, v in cells.items() if v.get("R1") and v.get("R2") and not v["both"]]
    multi = [c for c in nonempty if len(intervals(cells[c]["both"])) > 1]
    if len(nonempty) >= 2 or multi or disjoint:
        return "non-discriminating: the data do not select a configuration (paper lacks the information)"
    if len(nonempty) == 1:
        return "single cell with non-empty F (weak evidence: 6 offloading sensors of one slot)"
    return "empty: no tested cell is consistent with Table 4 under both readings"


# ---------------------------------------------------------------- T-9
def t9_flags(s_n2, s_n12, s_sic8, s_nosic8) -> dict:
    """Signature flags (pp). SIC entries may be None (oracle has no interference)."""
    drop = 100.0 * (s_n2 - s_n12)
    out = {"drop_pp": drop, "drop_ok": bool(drop >= DROP_PP), "sic_gain_pp": None, "sic_ok": None}
    if s_sic8 is not None and s_nosic8 is not None:
        gain = 100.0 * (s_sic8 - s_nosic8)
        out["sic_gain_pp"], out["sic_ok"] = gain, bool(gain >= SIC_PP)
    return out


def _subset_points(vals: list[float]) -> list[float]:
    runs = intervals(vals)
    lo, hi, _n = max(runs, key=lambda r: (r[2], -r[0]))  # longest run, ties to the lowest L
    run = [v for v in sorted(vals) if lo - 1e-9 <= v <= hi + 1e-9]
    if len(run) <= 3:
        return run
    centre = (lo + hi) / 2.0
    nearest = min(run, key=lambda v: (abs(v - centre), v))  # ties go to the lower L
    return sorted({run[0], nearest, run[-1]})


def t9_select(cells: dict, cost_s: float, n_fixed: int, budget_s: float) -> tuple[list[dict], str]:
    """Configurations of T-9: v1.0, v1.2 and the T-6 feasible points (all, or the registered subset).

    All points if (n_fixed + number of feasible points) * cost_s <= budget_s; otherwise, per cell, the
    lowest, nearest-centre (ties lower) and highest L of the largest contiguous interval. Depends only on
    |F| and the measured cost, never on a result.
    """
    fixed = [{"name": "v1.0", "B": "250", "rule": "independent", "L": 0.0},
             {"name": "v1.2", "B": "250", "rule": "independent", "L": 7.0}]
    pts_all = [(b, r, float(L)) for (b, r), Ls in sorted(cells.items()) for L in sorted(Ls)]
    if (n_fixed + len(pts_all)) * cost_s <= budget_s:
        return fixed + [{"name": f"B{b}_{r}_L{L}", "B": b, "rule": r, "L": L} for b, r, L in pts_all], "all"
    cfgs = list(fixed)
    for (b, r), Ls in sorted(cells.items()):
        if Ls:
            cfgs += [{"name": f"B{b}_{r}_L{L}", "B": b, "rule": r, "L": float(L)} for L in _subset_points(list(Ls))]
    return cfgs, "subset"


# ---------------------------------------------------------------- T-A1 / T-A2
def reward_equivalent(success_rate: float, r_succ: float = 3.0, r_fail: float = -1.0, n_slots: int = 10) -> float:
    """Fig. 4a reward per episode implied by a success rate: n_slots * (r_s SR + r_f (1 - SR))."""
    return n_slots * (r_succ * success_rate + r_fail * (1.0 - success_rate))


def implied_power_o1(energy_mw: float, latency_ms: float) -> float:
    """A-11 (e0 = p T0), all tasks offloaded: energy / latency = latency-weighted mean power (W)."""
    return energy_mw / latency_ms


def implied_power_o2(energy_mw: float, slot_s: float = 1.0) -> float:
    """Rejected O2 (e0 = p x slot): p = e / slot, energy in mJ -> W."""
    return energy_mw / 1000.0 / slot_s


def implied_power_o3(energy_mw: float, mean_deadline_ms: float) -> float:
    """Rejected O3 (e0 = p x D_n): p = e / mean D of successful tasks (mJ / ms = W)."""
    return energy_mw / mean_deadline_ms


def implied_power_pos(energy_mw: float, latency_ms: float, w_local: float) -> float | None:
    """POS: e/l = w * 1 W (local, C-2) + (1 - w) * p_offload; None when it would need p < 0 or w >= 1."""
    if w_local >= 1.0:
        return None
    p = (energy_mw / latency_ms - w_local) / (1.0 - w_local)
    return p if p >= 0.0 else None


def fresh_learner(algo: str, env: LinMECEnv, cfg: LinConfig, fos: bool, seed: int, train_cfg: dict | None = None):
    """A freshly initialised learner (A-23 settings of configs/train_lin2025.yaml unless train_cfg is given). No training."""
    import yaml

    tcfg = {algo: train_cfg} if train_cfg is not None else yaml.safe_load((ROOT / "configs" / "train_lin2025.yaml").read_text())
    if algo == "maddpg":
        from uavmec.agents.maddpg import MADDPG as Learner
    elif algo == "mappo":
        from uavmec.agents.mappo import MAPPO as Learner
    else:
        raise ValueError(algo)
    return Learner(env.n_agents, env.obs_dim, env.state_dim, cfg.n_uavs, cfg.n_subcarriers, tcfg[algo], fos, seed)


# ---------------------------------------------------------------- T-A8
def noisy_actions(actions: list[SensorAction], sigma: float, rng: np.random.Generator) -> list[SensorAction]:
    """Gaussian noise (std sigma) on power_frac and bw_frac, clipped to [0, 1]; discrete parts unchanged.

    Equivalent to noise on the sigmoid outputs before decoding, which clips to [0, 1] as well.
    """
    if sigma == 0.0:
        return list(actions)
    noise = rng.normal(0.0, sigma, (len(actions), 2))
    return [
        replace(a, power_frac=float(np.clip(a.power_frac + e[0], 0.0, 1.0)),
                bw_frac=float(np.clip(a.bw_frac + e[1], 0.0, 1.0)))
        for a, e in zip(actions, noise, strict=True)
    ]


def list_checkpoints(root: str | Path, n_sensors: int = 8) -> tuple[list[dict], list[dict]]:
    """Every `final.pt` under `root` whose manifest has n_sensors; de-duplicated by sha256.

    Returns (unique, duplicates). Entries carry dir, sha256, algo, mode, sic, seed, env_config and the
    env settings stored in the manifest (bandwidth_sharing, extra_link_loss_db).
    """
    seen: dict[str, dict] = {}
    uniq, dups = [], []
    for pt in sorted(Path(root).rglob("final.pt")):
        man_path = pt.parent / "manifest.json"
        if not man_path.exists():
            continue
        man = json.loads(man_path.read_text())
        ca = man.get("cli_args", {})
        if int(ca.get("n_sensors", -1)) != n_sensors:
            continue
        env_cfg = man.get("env_config", {}) or {}
        entry = {
            "dir": str(pt.parent), "sha256": sha256_file(pt), "algo": ca.get("algo"), "mode": ca.get("mode"),
            "sic": bool(ca.get("sic")), "seed": ca.get("seed"), "env_config_arg": ca.get("env_config"),
            "bandwidth_sharing": env_cfg.get("bandwidth_sharing", "independent"),
            "extra_link_loss_db": env_cfg.get("extra_link_loss_db", 0.0),
            "git_commit": man.get("git_commit", "unknown"), "train_config": man.get("train_config", {}),
        }
        if entry["sha256"] in seen:
            dups.append({**entry, "duplicate_of": seen[entry["sha256"]]["dir"]})
        else:
            seen[entry["sha256"]] = entry
            uniq.append(entry)
    return uniq, dups


# ---------------------------------------------------------------- addendum 2026-11-21 (T-9 P-SIC, T-12, T-13)
SIC_PREDICTION_PP = 5.0  # P-SIC: independent rule gives SIC gain <= 5 pp at N = 8 (registered 2026-11-21)


def t9_sic_prediction(sig: pd.DataFrame, threshold_pp: float = SIC_PREDICTION_PP) -> dict:
    """SIC gain at N = 8 by sharing rule and policy, and the P-SIC prediction (oracle rows excluded)."""
    s = sig[(sig["policy"] != "oracle") & sig["sic_gain_pp"].notna()]
    by_rule = {
        rule: {pol: {"min": float(g2["sic_gain_pp"].min()), "max": float(g2["sic_gain_pp"].max()),
                     "mean": float(g2["sic_gain_pp"].mean()), "n_configs": len(g2)}
               for pol, g2 in g.groupby("policy", sort=False)}
        for rule, g in s.groupby("rule", sort=False)
    }
    ind = s[s["rule"] == "independent"]
    bad = ind[ind["sic_gain_pp"] > threshold_pp]
    return {
        "threshold_pp": threshold_pp,
        "prediction_holds": None if ind.empty else bool(bad.empty),
        "violations": [{"config": r.config, "policy": r.policy, "sic_gain_pp": float(r.sic_gain_pp)}
                       for r in bad.itertuples()],
        "by_rule": by_rule,
    }


def table4_cd() -> tuple[np.ndarray, np.ndarray]:
    """Task sizes (bits) and deadlines (s) of the 8 Table 4 tasks (T-5 constants)."""
    sensors = _t5().SENSORS
    return np.array([s[2] * 1e6 for s in sensors]), np.array([s[3] for s in sensors])


def env_cd(cfg: LinConfig, seeds) -> tuple[np.ndarray, np.ndarray]:
    """All task sizes and deadlines the environment draws over the episodes (policy-free stream).

    LocalComputing is used only to advance the slots; the env RNG is not consumed by actions.
    """
    from uavmec.baselines.policies import POLICIES

    env = LinMECEnv(cfg, sic=True, mode="POS")
    pol = POLICIES["LocalComputing"]()
    cs, ds = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            cs.append(env.task_sizes.copy())
            ds.append(env.task_deadlines.copy())
            obs, _r, term, trunc, _info = env.step(pol.act(env, obs, rng))
            if term or trunc:
                break
    return np.concatenate(cs), np.concatenate(ds)


def _rate_desc(rate: np.ndarray, r0_bps: float) -> dict:
    q = {f"p{p}_mbps": float(np.percentile(rate, p) / 1e6) for p in (1, 5, 25, 50, 75, 95, 99)}
    return {"n": int(rate.size), "min_mbps": float(rate.min() / 1e6), "max_mbps": float(rate.max() / 1e6),
            "max_over_min": float(rate.max() / rate.min()), **q,
            "p99_over_p1": float(np.percentile(rate, 99) / np.percentile(rate, 1)),
            "frac_below_r0": float(np.mean(rate < r0_bps)), "frac_above_200mbps": float(np.mean(rate > 200e6))}


def cd_stats(table_rate: np.ndarray, env_rate: np.ndarray, r0_bps: float) -> dict:
    """T-12 descriptive statistics and the two-sample KS test of required rate C/D (bit/s)."""
    from scipy.stats import ks_2samp

    ks = ks_2samp(table_rate, env_rate, alternative="two-sided", method="auto")
    return {"table4": _rate_desc(table_rate, r0_bps), "env": _rate_desc(env_rate, r0_bps),
            "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue), "ks_method": "scipy ks_2samp auto"}


def energy_headroom_episode(env: LinMECEnv, policy, seed: int) -> dict:
    """T-13: max fraction of the initial battery spent (sensors, UAVs) and energy failures in one episode."""
    obs, _ = env.reset(seed=seed)
    b0, u0 = env.battery.copy(), env.uav_battery.copy()
    rng = np.random.default_rng(seed)
    n_tasks = fail_energy = 0
    while True:
        obs, _r, term, trunc, info = env.step(policy.act(env, obs, rng))
        n_tasks += len(info["outcomes"])
        fail_energy += sum(1 for o in info["outcomes"] if o.fail_reason == "energy")
        if term or trunc:
            break
    return {"seed": int(seed), "n_tasks": n_tasks, "fail_energy": fail_energy,
            "max_sensor_frac": float(np.max((b0 - env.battery) / b0)),
            "max_uav_frac": float(np.max((u0 - env.uav_battery) / u0))}


# ---------------------------------------------------------------- T-15 (power control under carrier sharing)
GRID_P = np.round(np.arange(1, 101) / 100.0, 2)  # power-fraction grid of the best response
T15_DIFF, T15_MIN_SHARED = -0.05, 30


def two_user_rate(g_n, g_j, b_n, b_j, noise_w: float, r0: float, sic: bool, n_first_on_tie) -> np.ndarray:
    """Vectorised rate of user n in a 2-user group (Eq. 5-7, A-7), identical to noma_group."""
    g_n, g_j, b_n, b_j = (np.asarray(x, dtype=float) for x in (g_n, g_j, b_n, b_j))
    if not sic:
        return b_n * np.log2(1.0 + g_n / (g_j + noise_w))
    n_first = (g_n > g_j) | ((g_n == g_j) & np.asarray(n_first_on_tie, dtype=bool))
    r_j_first = b_j * np.log2(1.0 + g_j / (g_n + noise_w))  # j decoded first, n interferes
    interf = np.where(n_first, g_j, np.where(r_j_first >= r0, 0.0, g_j))
    return b_n * np.log2(1.0 + g_n / (interf + noise_w))


def _group_rate(rx: np.ndarray, bw: np.ndarray, i: int, noise_w: float, r0: float, sic: bool) -> float:
    from uavmec.env.noma import noma_group

    return float(noma_group(rx, bw, noise_w, r0, sic)[1][i])


def best_response(h: np.ndarray, p: np.ndarray, bw: np.ndarray, i: int, noise_w: float, r0: float, sic: bool,
                  p_max: float, grid=GRID_P) -> tuple[float, float, float]:
    """(BR power fraction, rate at BR, rate at the actual power) of member i of one group; ties to higher p."""
    h, p, bw = (np.asarray(x, dtype=float) for x in (h, p, bw))
    actual = _group_rate(h * p * p_max, bw, i, noise_w, r0, sic)
    best_p, best_r = None, -1.0
    for q in grid[::-1]:  # descending, so ties keep the higher p
        pp = p.copy()
        pp[i] = q
        r = _group_rate(h * pp * p_max, bw, i, noise_w, r0, sic)
        if r > best_r:
            best_p, best_r = float(q), r
    return best_p, best_r, actual


def _allocated_bw(cfg: LinConfig, uav_idx, sub_idx, fracs) -> np.ndarray:
    from uavmec.env.lin_env import proportional_bandwidth

    if cfg.bandwidth_sharing == "proportional":
        return proportional_bandwidth(uav_idx, sub_idx, fracs, cfg.subcarrier_bw_hz)
    if cfg.bandwidth_sharing != "independent":
        raise ValueError("T-15 covers the independent and proportional rules only")
    return np.asarray(fracs, dtype=float) * cfg.subcarrier_bw_hz


def sharing_events(env: LinMECEnv, learner, seeds) -> pd.DataFrame:
    """Part A: one row per offloading sensor-slot of a greedy learner (or any object with act(obs, state, explore)).

    Stop rule: the group rate recomputed from gains, powers and allocated bandwidths must equal the env outcome.
    """
    cfg, rows = env.cfg, []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        state, t = info["state"], 0
        while True:
            acts = learner.act(obs, state, explore=False)
            gain = env.channel_gain.copy()
            obs, _r, term, trunc, info = env.step(acts)
            state, outs = info["state"], info["outcomes"]
            off = [n for n in range(cfg.n_sensors) if acts[n].target > 0]
            if off:
                k = np.array([acts[n].target - 1 for n in off])
                m = np.array([acts[n].subcarrier for n in off])
                p = np.array([acts[n].power_frac for n in off])
                bw = _allocated_bw(cfg, k, m, np.array([acts[n].bw_frac for n in off]))
                h = gain[off, k]
                for kk, mm in {(int(a), int(b)) for a, b in zip(k, m, strict=True)}:
                    idx = np.where((k == kk) & (m == mm))[0]
                    inv = bool(len(idx) > 1 and not np.array_equal(np.argsort(-(h[idx] * p[idx]), kind="stable"),
                                                                   np.argsort(-h[idx], kind="stable")))
                    for pos, i in enumerate(idx):
                        n = off[i]
                        r_env = outs[n].rate_bps
                        r_chk = _group_rate(h[idx] * p[idx] * cfg.p_max_w, bw[idx], pos, cfg.noise_w,
                                            cfg.rate_req_bps, env.sic)
                        if not math.isclose(r_chk, r_env, rel_tol=1e-9, abs_tol=1e-6):
                            raise SystemExit(f"STOP T-15: recomputed rate {r_chk} != env {r_env} (seed {seed}, slot {t})")
                        row = {"seed": int(seed), "slot": t, "sensor": n, "uav": kk, "sub": mm, "group_size": len(idx),
                               "shared": len(idx) > 1, "power": float(p[i]), "rate": r_env, "order_inversion": inv,
                               "br_p": np.nan, "rate_br": np.nan}
                        if len(idx) > 1:
                            row["br_p"], row["rate_br"], _ = best_response(h[idx], p[idx], bw[idx], pos, cfg.noise_w,
                                                                           cfg.rate_req_bps, env.sic, cfg.p_max_w)
                        rows.append(row)
            t += 1
            if term or trunc:
                break
    return pd.DataFrame(rows)


def power_diff_ci(ev: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Mean power (shared) - mean power (alone), pooled; 95% cluster bootstrap over episodes (seeds)."""
    g = ev.groupby(["seed", "shared"])["power"].agg(["sum", "count"]).unstack("shared", fill_value=0)
    s_sum, s_cnt = g[("sum", True)].to_numpy(), g[("count", True)].to_numpy()
    a_sum, a_cnt = g[("sum", False)].to_numpy(), g[("count", False)].to_numpy()

    def stat(ix):
        sc, ac = s_cnt[ix].sum(), a_cnt[ix].sum()
        return np.nan if sc == 0 or ac == 0 else s_sum[ix].sum() / sc - a_sum[ix].sum() / ac

    full = stat(np.arange(len(g)))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, len(g), len(g))) for _ in range(n_boot)])
    boots = boots[~np.isnan(boots)]
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots.size else (np.nan, np.nan))
    return float(full), float(lo), float(hi)


def t15_reading(diff: float, hi: float, n_shared: int) -> str:
    """Reading rule of Part A (registered 2026-11-21)."""
    if n_shared < T15_MIN_SHARED:
        return "too few shared events"
    if diff < T15_DIFF and hi < 0:
        return "stored agents lower power when sharing"
    return "no evidence that stored agents lower power when sharing"


def geometry_best_response(cfg: LinConfig, seeds, bw_frac: float) -> dict:
    """Part B: BR of n against a full-power partner j on the same carrier of n's best UAV, every ordered pair."""
    env = LinMECEnv(cfg, sic=True, mode="POS")
    from uavmec.baselines.policies import POLICIES

    pol = POLICIES["LocalComputing"]()
    gn_all, gj_all, tie_all = [], [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            g = env.channel_gain
            k = np.argmax(g, axis=1)
            for n in range(cfg.n_sensors):
                for j in range(cfg.n_sensors):
                    if j != n:
                        gn_all.append(g[n, k[n]])
                        gj_all.append(g[j, k[n]])
                        tie_all.append(n < j)
            obs, _r, term, trunc, _i = env.step(pol.act(env, obs, rng))
            if term or trunc:
                break
    hn, hj, tie = np.array(gn_all), np.array(gj_all), np.array(tie_all)
    b = bw_frac * cfg.subcarrier_bw_hz
    pm = cfg.p_max_w
    rates = np.stack([two_user_rate(hn * q * pm, hj * pm, b, b, cfg.noise_w, cfg.rate_req_bps, True, tie)
                      for q in GRID_P[::-1]])  # rows: p = 1.00 .. 0.01
    best = np.argmax(rates, axis=0)  # first max = highest p
    br = GRID_P[::-1][best]
    ratio = rates[best, np.arange(rates.shape[1])] / rates[0]
    return {"n_pairs": int(hn.size), "frac_br_below_085": float(np.mean(br < 0.85)), "median_br": float(np.median(br)),
            "median_gain_ratio": float(np.median(ratio)), "mean_gain_ratio": float(np.mean(ratio))}


def table4_best_response(cfg: LinConfig, reading: str, loss_db: float) -> list[dict]:
    """Part C: per offloading Table 4 sensor, actual rate vs its best response with the others fixed."""
    t5 = _t5()
    env, acts = _table4_setup(cfg, reading, loss_db)
    gain = env.channel_gain.copy()
    *_, info = env.step(acts)
    off = [n for n in range(8) if acts[n].target > 0]
    k = np.array([acts[n].target - 1 for n in off])
    m = np.array([acts[n].subcarrier for n in off])
    p = np.array([acts[n].power_frac for n in off])
    bw = _allocated_bw(cfg, k, m, np.array([acts[n].bw_frac for n in off]))
    h = gain[off, k]
    rows = []
    for i, n in enumerate(off):
        idx = np.where((k == k[i]) & (m == m[i]))[0]
        pos = int(np.where(idx == i)[0][0])
        br_p, r_br, r_act = best_response(h[idx], p[idx], bw[idx], pos, cfg.noise_w, cfg.rate_req_bps, True, cfg.p_max_w)
        if not math.isclose(r_act, info["outcomes"][n].rate_bps, rel_tol=1e-9):
            raise SystemExit("STOP T-15: Table 4 recomputed rate differs from the env outcome")
        rows.append({"reading": reading, "L_db": loss_db, "sensor": t5.SENSORS[n][0], "uav": int(k[i]),
                     "carrier": int(m[i]), "group_size": len(idx), "power_table4": float(p[i]),
                     "rate_mbps": r_act / 1e6, "br_p": br_p, "rate_br_mbps": r_br / 1e6, "ratio": r_br / r_act})
    return rows
