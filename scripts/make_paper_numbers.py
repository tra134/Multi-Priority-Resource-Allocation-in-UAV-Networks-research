"""Generate every number, table and figure of the C3 paper from stored artifacts (CLAUDE.md Rule 4).

Reads the frozen results (F-2, F-12, F-15 to F-21; tag c2-frozen) and writes into --out (default paper/generated):
numbers.tex (\\newcommand macros used in the text), tab_*.tex (table bodies), and into paper/figures the N-sweep
figure and a copy of the learning-curve figure; manifest.json lists every source file with its sha256.
Nothing is typed by hand: to change a number, change the artifact (never edit the generated files).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SRC = {
    "f2": R / "eval_test_2026-11-18" / "summary.csv",
    "v12": R / "v1_2_baselines_2026-11-20" / "summary.csv",
    "v31": R / "v3_1_sweep_2026-11-30" / "gate.json",
    "v31sum": R / "v3_1_sweep_2026-11-30" / "summary.csv",
    "explore": R / "v3_2e_explore_eta_2026-11-30" / "summary.csv",
    "robust": R / "v3_2e_robust_2026-11-30" / "summary.csv",
    "nsweep": R / "c1_nsweep_2026-11-30" / "gaps.csv",
    "rcsplit": R / "c1_rc_failures_2026-11-30" / "summary.csv",
    "rcratio": R / "c1_rc_failures_2026-11-30" / "ratio.csv",
    "c2": R / "c2_drl_eval_2026-12-01" / "summary.csv",
    "c2cmp": R / "c2_drl_eval_2026-12-01" / "comparisons.csv",
    "c2fig": R / "c2_drl_eval_2026-12-01" / "learning_curves.png",
}


def f3(x) -> str:
    return f"{float(x):.3f}"


def f1(x) -> str:
    return f"{float(x):.1f}"


def macro(name: str, value: str) -> str:
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"LaTeX macro names must be letters only: {name!r}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def tex(s: str) -> str:
    return s.replace("_", "\\_")


def build(out: Path, figdir: Path) -> list[str]:
    import pandas as pd

    m: list[str] = []
    # --- F-2: reproduction on lin-env-v1.0, N = 8, test seeds ---
    f2 = pd.read_csv(SRC["f2"])
    f2 = f2[f2.n_sensors == 8]
    order = ["POS_MADDPG_NOMA", "FOS_MADDPG_NOMA", "POS_MAPPO_NOMA", "POS_MADDPG_noSIC", "FOS_MADDPG_noSIC",
             "POS_MAPPO_noSIC", "Local_Computing"]
    rows = []
    for meth in order:
        r = f2[f2.method == meth]
        if r.empty:
            continue
        r = r.iloc[0]
        tgt = "--" if pd.isna(r.target_success_rate) else f3(r.target_success_rate)
        rows.append(f"{tex(meth)} & {f3(r.success_rate_mean)} & {tgt} \\\\")
    (out / "tab_repro.tex").write_text("\n".join(rows) + "\n")
    pm = f2[f2.method == "POS_MADDPG_NOMA"].iloc[0]
    m += [macro("numReproPosMaddpg", f3(pm.success_rate_mean)), macro("numLinPosMaddpg", f3(pm.target_success_rate))]
    lc = f2[f2.method == "Local_Computing"].iloc[0]
    m += [macro("numReproLocal", f3(lc.success_rate_mean)), macro("numLinLocal", f3(lc.target_success_rate)),
          macro("numReproLocalLat", f"{lc.mean_latency_ms_mean:.2f}")]
    # --- F-12 / F-15: heuristics on lin-env-v1.2, N = 8 ---
    v12 = pd.read_csv(SRC["v12"])
    v12 = v12[v12.n_sensors == 8].set_index("policy")
    m += [macro("numVtwoNearestSR", f3(v12.loc["NearestUAVFullPower", "success_rate_v1_2_mean"])),
          macro("numVtwoGreedySR", f3(v12.loc["GreedyLocalOrOffload", "success_rate_v1_2_mean"])),
          macro("numVtwoNearestEnergy", f"{v12.loc['NearestUAVFullPower', 'mean_energy_mw_v1_2_mean']:.2f}"),
          macro("numVtwoRandomSR", f3(v12.loc["RandomPolicy", "success_rate_v1_2_mean"]))]
    # --- F-16: env-v3.1 rho sweep ---
    g = json.loads(SRC["v31"].read_text())["levels"]
    v31 = pd.read_csv(SRC["v31sum"])
    rows = []
    for rho, lv in g.items():
        nb = v31[(v31.rho.astype(str) == rho) & (v31.policy == "NearestUAVFullPower")].success_rate.iloc[0]
        rows.append(f"{rho} & {f3(lv['ub0_sr'])} & {f3(lv['best_sr'])} & {f3(nb)} & "
                    f"{lv['gap_pp']:.2f} [{lv['ci_lo']:.2f}, {lv['ci_hi']:.2f}] \\\\")
    (out / "tab_vthreeone.tex").write_text("\n".join(rows) + "\n")
    gaps = [lv["gap_pp"] for lv in g.values()]
    m += [macro("numVthreeoneGapMin", f"{min(gaps):.1f}"), macro("numVthreeoneGapMax", f"{max(gaps):.1f}")]
    # --- F-17: eta exploration (rho 1.6), F-18: robustness ---
    ex = pd.read_csv(SRC["explore"])
    ex = ex[ex.rho.astype(str) == "1.6"]
    gp = []
    for eta, grp in ex.groupby("eta"):
        sr = grp.set_index("policy").success_rate
        best = max(sr[p] for p in ("MyopicGreedy", "BudgetPaced", "InformedEDFGreedy", "GreedyLocalOrOffload"))
        gp.append((float(eta), 100 * (sr["UBH"] - best)))
    m += [macro("numExploreGapEtaFive", f1(dict(gp)[0.05])),
          macro("numExploreGapRestMax", f1(max(v for e, v in gp if e >= 0.1))),
          macro("numExploreGapRestMin", f1(min(v for e, v in gp if e >= 0.1)))]
    rb = pd.read_csv(SRC["robust"])
    rows = []
    for eta, grp in rb.groupby("eta"):
        sr = grp.set_index("policy").success_rate
        heur = sr.drop("UBH")
        best = heur.idxmax()
        rows.append(f"{eta:g} & {f3(sr['UBH'])} & {tex(best)} & {f3(heur.max())} & "
                    f"{f3(sr['BudgetPaced(m=2,k=2)'])} & {f1(100 * (sr['UBH'] - heur.max()))} \\\\")
    (out / "tab_robust.tex").write_text("\n".join(rows) + "\n")
    # --- F-19: N-sweep ---
    ns = pd.read_csv(SRC["nsweep"]).sort_values(["regime", "N"])
    names = {"R-A": "Lin v1.2", "R-B": "CPU (v3.1)", "R-C": "Energy (v3.2e)"}
    rows = [f"{names[r.regime]} & {int(r.N)} & {f3(r.bound_sr)} & {f3(r.best_centralised_sr)} & "
            f"{f3(r.best_decentralised_sr)} & {r.opt_gap_pp:.2f} & {r.info_gap_pp:.2f} & "
            f"{'yes' if r.room_for_learning else 'no'} \\\\" for r in ns.itertuples()]
    (out / "tab_nsweep.tex").write_text("\n".join(rows) + "\n")
    for reg, key in (("R-A", "A"), ("R-B", "B"), ("R-C", "C")):
        sub = ns[ns.regime == reg]
        m += [macro(f"numNsweep{key}OptMin", f1(sub.opt_gap_pp.min())),
              macro(f"numNsweep{key}OptMax", f1(sub.opt_gap_pp.max())),
              macro(f"numNsweep{key}InfoMin", f1(sub.info_gap_pp.min())),
              macro(f"numNsweep{key}InfoMax", f1(sub.info_gap_pp.max()))]
    _nsweep_figure(ns, names, figdir / "nsweep.pdf")
    # --- F-20: R-C failure split ---
    rs = pd.read_csv(SRC["rcsplit"])
    best = rs[rs.policy == "OpportunisticPaced(m=1.5,k=2)"].set_index("N")
    m += [macro("numSplitSkipEight", f1(best.loc[8, "skip"])), macro("numSplitSkipThirtytwo", f1(best.loc[32, "skip"])),
          macro("numSplitInterfMax", f1(best["interference"].max()))]
    # --- F-21: C2 DRL ---
    c2 = pd.read_csv(SRC["c2"])
    cmpd = pd.read_csv(SRC["c2cmp"])
    rows = []
    for reg, label in (("v1_2", "Lin v1.2"), ("v3_2e", "Energy (v3.2e)")):
        s = c2[c2.regime == reg]

        def best_of(kind, s=s):
            k = s[s.kind == kind].sort_values("success_mean").iloc[-1]
            return k.success_mean

        bound = s[s.kind == "bound"].success_mean.iloc[0]
        lm = s[s.kind == "learned_method"].set_index("policy")
        rows.append(f"{label} & {f3(bound)} & {f3(best_of('centralised'))} & {f3(best_of('decentralised'))} & "
                    f"{f3(lm.loc['POS_MADDPG_NOMA', 'success_mean'])} $\\pm$ {f3(lm.loc['POS_MADDPG_NOMA', 'success_std'])} & "
                    f"{f3(lm.loc['POS_MAPPO_NOMA', 'success_mean'])} $\\pm$ {f3(lm.loc['POS_MAPPO_NOMA', 'success_std'])} \\\\")
        tag = "Vtwo" if reg == "v1_2" else "Vthree"
        m += [macro(f"numCtwoMaddpg{tag}", f3(lm.loc["POS_MADDPG_NOMA", "success_mean"])),
              macro(f"numCtwoMappo{tag}", f3(lm.loc["POS_MAPPO_NOMA", "success_mean"])),
              macro(f"numCtwoBound{tag}", f3(bound)),
              macro(f"numCtwoCen{tag}", f3(best_of("centralised"))),
              macro(f"numCtwoDec{tag}", f3(best_of("decentralised")))]
        for meth, mk in (("POS_MADDPG_NOMA", "Maddpg"), ("POS_MAPPO_NOMA", "Mappo")):
            d = cmpd[(cmpd.regime == reg) & (cmpd.method == meth) & (cmpd.comparator_kind == "best_decentralised")]
            m.append(macro(f"numCtwoDiffDec{mk}{tag}", f1(100 * d.diff_mean.iloc[0])))
    (out / "tab_ctwo.tex").write_text("\n".join(rows) + "\n")
    shutil.copyfile(SRC["c2fig"], figdir / "learning_curves.png")
    return m


def _nsweep_figure(ns, names, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for reg, c, mk in (("R-A", "tab:gray", "o"), ("R-B", "tab:blue", "s"), ("R-C", "tab:red", "^")):
        sub = ns[ns.regime == reg]
        axes[0].errorbar(sub.N, sub.opt_gap_pp, yerr=[sub.opt_gap_pp - sub.opt_ci_lo_pp, sub.opt_ci_hi_pp - sub.opt_gap_pp],
                         color=c, marker=mk, ms=4, capsize=2, label=names[reg])
        axes[1].errorbar(sub.N, sub.info_gap_pp, yerr=[sub.info_gap_pp - sub.info_ci_lo_pp, sub.info_ci_hi_pp - sub.info_gap_pp],
                         color=c, marker=mk, ms=4, capsize=2, label=names[reg])
    axes[0].axhline(5.0, color="k", ls=":", lw=1)
    axes[0].set_title("optimisation gap (bound - best centralised)", fontsize=8)
    axes[1].set_title("information gap (centralised - decentralised)", fontsize=8)
    for ax in axes:
        ax.set_xlabel("number of sensors N", fontsize=8)
        ax.set_ylabel("pp", fontsize=8)
        ax.set_xticks([8, 16, 24, 32])
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "paper" / "generated"))
    ap.add_argument("--figdir", default=None, help="default: <out>/../figures, or <out> for a scratch --out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figdir = Path(a.figdir) if a.figdir else (out.parent / "figures" if out.name == "generated" else out)
    figdir.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in SRC.values() if not p.exists()]
    if missing:
        print("missing artifacts:\n" + "\n".join(missing), file=sys.stderr)
        return 2
    macros = build(out, figdir)
    header = "% GENERATED by scripts/make_paper_numbers.py from stored artifacts. Do not edit by hand.\n"
    (out / "numbers.tex").write_text(header + "\n".join(macros) + "\n")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    (out / "manifest.json").write_text(json.dumps({
        "sources": {k: {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                    for k, p in SRC.items()},
        "git_commit": git.stdout.strip(), "timestamp": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    print(f"{len(macros)} macros -> {out / 'numbers.tex'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
