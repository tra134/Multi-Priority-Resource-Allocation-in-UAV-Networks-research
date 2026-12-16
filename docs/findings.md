# Findings: Lin et al. 2025 reproduction

Scientific results of the Lin et al. 2025 reproduction (Rule 3). Every number comes from a stored artifact named next to it. The old env-v2 findings were not restored: they are kept only in git tag `archive/env-v2` and are not results of this project (Rule 4).

## F-1 | 2026-11-18 | Completeness of the 75 training runs (Stage R3)

Source: `results/completeness_2026-11-18/completeness.csv` (TE-063).

- 75/75 runs (Table 2: 30; Fig. 5 sweep, A-41: 45) are complete: 20000 episodes, `train_log.csv` covers episodes 0-19999 exactly once, commit 4dee668 with `git_dirty` false in every segment, same config hash across seeds of a configuration.
- T1/T2 (A-39 definitions, reported only): T1 passes in 73/75 runs, T2 in 74/75; no NaN/inf. All 30 Table 2 runs pass both, including MAPPO at 20000 episodes (not covered by the A-39 pilot).
- The two failures are both FOS_MADDPG_NOMA sweep runs: `fos_maddpg_sic_n4_seed2` fails T1 (Delta -8.292 pp); `fos_maddpg_sic_n6_seed0` fails T1 and T2 (Delta -11.417 pp, best - last validation success 15.25 pp). Per A-41 they stay in the A-38 test.

## F-2 | 2026-11-18 | Test-seed evaluation: reproduction gate NOT passed

Source: `results/eval_test_2026-11-18/` (`summary.csv` sha256 440b0ff9af28..., `gate.json` 9059637a964c..., `per_run.csv` a52acd3e7fbf...); TE-065. Test seeds 5000-5099, 100 episodes per run, greedy policy, `final.pt`, Local_Computing on the same seeds (A-36).

Success rate at N = 8 (mean over 5 training seeds; paper target from `summary.csv`):

| Method | Ours (mean +/- std) | Paper |
|---|---|---|
| POS_MADDPG_NOMA | 0.9927 +/- 0.0025 | 0.8563 |
| FOS_MADDPG_NOMA | 0.9900 +/- 0.0033 | 0.6088 |
| POS_MAPPO_NOMA | 0.9911 +/- 0.0050 | 0.714 (A-35) |
| POS_MADDPG_noSIC | 0.9904 +/- 0.0082 | 0.5982 |
| FOS_MADDPG_noSIC | 0.9882 +/- 0.0047 | 0.4211 |
| POS_MAPPO_noSIC | 0.9933 +/- 0.0061 | 0.3462 |
| Local_Computing | 0.6271 | 0.6125 (A-32) |

Mean latency at N = 8: learned methods 1.23-1.56 ms (paper 7.48-13.5 ms); Local_Computing 18.72 ms (paper 18.76 ms).

Reproduction gate (spec Section 7), as computed by `gate.json`:

| Item | Status | Detail |
|---|---|---|
| 1. Success ranking | FAIL | POS_MAPPO_NOMA 0.99113 < POS_MAPPO_noSIC 0.99328; the other three comparisons hold |
| 2. SIC helps | FAIL | same POS_MAPPO pair; FOS_MADDPG and POS_MADDPG hold |
| 3. Fig. 5 trend (A-38) | FAIL | first run: not_evaluable (script defect P-021); after the fix, recomputed from the same per_run.csv (`results/eval_test_2026-11-18_gate_fix/gate.json`, TE-066; reference copy from the clean commit 96215d0, git_dirty false, identical items: `results/eval_test_2026-11-18_gate_clean_96215d0/gate.json`, TE-069): mean success slope -0.145 / -0.100 / -0.227 pp per sensor (POS_MADDPG / FOS_MADDPG / POS_MAPPO; threshold <= -1.0, FOS seed 0 slope +0.022), mean latency slope 0.098 / 0.104 / 0.107 ms per sensor (threshold >= +0.3); "FOS best" holds at N = 2 (tie 0.9975) and N = 4 |
| 4. POS_MADDPG within +/- 10 pp of 85.63% | FAIL | 0.9927, difference 13.64 pp |

Reading (plain): Local_Computing matches the paper, so the calibrated environment part holds, but every learned method saturates near 99% success with about 1-2 ms latency, far above the paper. All N = 8 differences between learned methods are below 0.5 pp, smaller than the noise of 100 test episodes, so the ranking and SIC items cannot separate the methods. This agrees with P-003 (offloading is easier in our environment than in the paper). The Fig. 5 trend mostly has the right sign (mean success slope negative, latency slope positive; one FOS seed has a positive success slope) but is about 4-10 times flatter than the success threshold and about 3 times flatter than the latency threshold, for the same saturation reason. All four gate items fail. Conclusion: the reproduction is NOT achieved; this is reported as a negative result and is not tuned away (spec Section 7). It stays the conclusion until new evidence exists (HUMAN, 2026-11-18).

Other observations from `summary.csv`: learned success is 0.946-0.998 at every N in {2, 4, 6, 8, 10, 12} against Local_Computing 0.6158-0.6271; the lowest mean is FOS_MADDPG_NOMA at N = 6 (0.9462), pulled down by `fos_maddpg_sic_n6_seed0` (0.844), the run that failed T1/T2 in F-1.

## F-3 | 2026-11-18 | S-3 sensitivity of offloading difficulty to unstated readings (validation seeds only)

Source: `results/s3_sensitivity_2026-11-18/` (`summary.csv`, `per_seed.csv` 12 600 rows, `manifest.json`: commit 96215d0 + uncommitted S-3 code, diff sha256 76dd20fe..., untracked files hashed); registration spec Section 11 S-3; audit `docs/lin2025_audit.md` (S-2); TE-072, TE-074-TE-076. Validation seeds 2000-2099, non-learning policies only, POS. Effect = paired difference to V0 (v1.0), mean and 95% bootstrap CI over the 100 seeds. These are descriptive sensitivities, not reproduction results, and no variant is claimed to be the paper's model.

V0 (v1.0) levels: NearestUAVFullPower success 0.998 / 0.989 / 0.980 at N = 2 / 8 / 12 (latency 1.0-1.9 ms); RandomPolicy 0.770 / 0.754 / 0.749; GreedyLocalOrOffload 0.998-0.995; LocalComputing 0.609 / 0.627 / 0.625. LocalComputing was identical to V0 under every variant (control passed).

Success difference vs V0 (percentage points), NearestUAVFullPower, N = 2 / 8 / 12:

| Variant (S-2 verdict on the current reading) | N = 2 | N = 8 | N = 12 |
|---|---|---|---|
| N1-seq shared carrier, sequential depletion (current LESS literal; rule unstated) | 0.00 | -21.39 [-24.18, -18.71] | -39.05 [-40.66, -37.47] |
| N1-prop shared carrier, proportional rescaling (same) | 0.00 | -1.56 [-1.91, -1.23] | -4.45 [-4.97, -3.93] |
| N1-eq equal split, bound (same) | 0.00 | -1.56 (identical to N1-prop, as registered) | -4.45 |
| A3-total 62.5 MHz per subcarrier (current more literal, not decisive) | -5.95 [-7.1, -4.8] | -8.18 [-8.9, -7.48] | -11.87 [-12.56, -11.19] |
| A8-lit literal Eq. 5 (tie) | 0.00 | -1.15 [-1.43, -0.90] | -2.28 [-2.58, -1.98] |
| A1-const constant gain (tie) | +0.20 | +0.15 (CI includes 0) | +0.22 (CI includes 0) |
| A2-dBm / A2-psd lower noise (convention only) | +0.20 / +0.20 | +0.33 / +0.33 | +0.45 / +0.44 |
| UAV-cb UAV compute 1.4 GHz shared (bound; paper says negligible) | -46.05 [-49.3, -42.8] | -91.07 [-91.83, -90.31] | -95.27 [-95.95, -94.58] |

RandomPolicy (N = 2 / 8 / 12): A3-total -19.00 / -19.75 / -21.36; UAV-cb -25.00 / -45.26 / -49.58; N1-seq -1.00 / -5.15 / -7.78; N1-prop -0.15 / -0.99 / -2.00; N1-eq +7.75 / +6.70 / +5.83 (it ignores the requested fraction, so single-sensor groups get the whole carrier); A1-const +8.75 / +8.16 / +7.92; A2-dBm +8.40 / +7.90 / +7.58; A2-psd +7.65 / +7.39 / +7.02; A8-lit no clear change. A8-lit with SIC off vs V0 with SIC off (NearestUAVFullPower): no clear change at any N.

Conclusion per assumption (descriptive; the paper does not give enough information to confirm any of these rules):
- **N1 (shared carrier bandwidth)**: the assumption the audit found less literal in v1.0 matters only when more than 4 sensors share a UAV, and its size depends almost entirely on the unstated sharing rule: small with proportional or equal sharing (-1.6 / -4.5 pp at N = 8 / 12), large with sequential depletion (-21 / -39 pp). Which rule Lin used cannot be determined from the paper.
- **A3 (bandwidth per subcarrier)**: the total-split reading makes offloading moderately harder (-6 to -12 pp for the full-power heuristic, about -20 pp for random); the audit judged the current per-carrier reading more literal.
- **A8 (Eq. 5)**: small effect (at most -2.3 pp), only through equal-power sensors that are never cancelled.
- **A1, A2**: no clear change for the full-power heuristic (it is already near saturation); they make random offloading easier (+7 to +9 pp).
- **UAV computing**: the only variant that removes the saturation (-46 to -95 pp), but it contradicts the paper's thrice-stated "negligible computation time" and uses our local c_cyc; it is a bound, not a candidate reading.
- No variant is made a default; v1.0 and the gate_fix result are unchanged; nothing here is compared with Lin's learned-method numbers (Rule 4). A v1.1 environment would need a reading with literal support (spec Section 11) and HUMAN approval.

## F-4 | 2026-11-18 | HUMAN assessment of S-3 and decision on v1.1 (P3 not approved)

- **Shared bandwidth**: bandwidth as a shared resource is a well-founded difference between the v1.0 code and the paper's description (S-2, `docs/lin2025_audit.md`). However, the allocation rule is not determined by the paper. S-3 (F-3) shows that the results are sensitive to this rule, so there is not enough basis to build a v1.1 environment that represents the paper's reproduction.
- **N1-seq** cannot be chosen as the default sharing rule: its large drop (-21.4 / -39.1 pp at N = 8 / 12) depends on the arbitrary sensor order (earlier sensors take most or all of the carrier); it is one specific allocation policy, not a rule derivable from the paper.
- **N1-prop / N1-eq** are candidates worth studying further but are not confirmed as the correct rule; their small drop (-1.6 to -4.5 pp) suggests that a resource limit alone may not remove the offloading saturation; they are mathematically identical for NearestUAVFullPower (all fractions = 1).
- **UAV-cb** is not a candidate for the reproduction environment: it removes the saturation but contradicts the paper's statement that UAV computation time is negligible, so it is not used to justify an environment change.
- **A1 / A2**: "no clear change" for NearestUAVFullPower does not mean they are unimportant: RandomPolicy gains +7 to +9 pp, so their effect depends on the policy and the operating regime.
- **Decision (HUMAN, 2026-11-18)**: P3 (v1.1) not approved. It may be reopened only if an original source or appendix describing the allocation rule is found; no v1.1 is created just to have a new environment version.

## F-5 | 2026-11-18 | S-1 extended test evaluation (secondary, 1000 test episodes): same gate status as the primary result

Source: `results/eval_test_ext1000_2026-11-18/` (`summary.csv` sha256 9d08e1509e14..., `gate.json` 7c7e58fc4849..., manifest: commit 96215d0, git_dirty false, seeds 5000-5999); spec Section 11 S-1; TE-078. Secondary analysis: it does not replace the primary result (gate_fix, F-2).

N = 8 success (mean +/- std over 5 training seeds), 1000 test episodes: POS_MADDPG_NOMA 0.9930 +/- 0.0026, FOS_MADDPG_NOMA 0.9901 +/- 0.0037, POS_MAPPO_NOMA 0.9912 +/- 0.0052, POS_MADDPG_noSIC 0.9904 +/- 0.0078, FOS_MADDPG_noSIC 0.9884 +/- 0.0042, POS_MAPPO_noSIC 0.9935 +/- 0.0060, Local_Computing 0.6214.

Gate items 1-4: all FAIL, as in the primary result; no comparison changed sign. Items 1 and 2 fail only on POS_MAPPO_NOMA < POS_MAPPO_noSIC (0.99116 vs 0.99355, gap 0.24 pp at 1000 episodes vs 0.22 pp at 100). Item 4: |0.99297 - 0.8563| = 0.137 > 0.10. Item 3 mean success slopes -0.134 / -0.081 / -0.208 pp per sensor (POS_MADDPG / FOS_MADDPG / POS_MAPPO; threshold <= -1.0), latency slopes 0.098 / 0.104 / 0.107 ms per sensor (threshold >= +0.3); "FOS best" holds at N = 2 (tie) and N = 4.

Reading: ten times more test episodes reproduce the primary gate result. The ranking/SIC margins at N = 8 (0.16-0.29 pp, and the 0.24 pp POS_MAPPO inversion) are smaller than the spread over training seeds (std 0.26-0.78 pp), so these comparisons are dominated by training-seed variation, not by test-episode sampling. The negative reproduction result (F-2) stands.

## F-6 | 2026-11-18 | Lin's parameter sources [7], [18], [19] do not determine the open readings; P3 stays closed

Source: `docs/lin2025_audit.md` Addendum A; TE-079. None of Lin's Table 1 values (250 MHz, -50 dB, -100 dB, 1.4 GHz, ...) appears in R-6, R-7 or R-8; R-7 is off-topic (removed from the active references). R-6 literally states a per-UAV budget (bandwidth fractions sum to at most 1) in an FDMA model, without an enforcement rule for independent agents; this supports the constraint behind N1 but not any allocation rule. Decision (HUMAN, 2026-11-18): P3 (v1.1) stays closed; v1.0 remains the reference environment.

## F-7 | 2026-11-18 | S-4: the learned methods are equivalent within about 1 pp at N = 8

Source: `results/s4_equivalence_2026-11-18_final/{primary,s1_1000ep}/pairs.csv` (identical to the worker's first output); spec Section 11 S-4; TE-082. TOST with Welch t, 90% CI, margin 1 pp (chosen after F-2 was known; the margin-free smallest equivalence margin is also reported). Primary (100 test episodes; S-1 gives the same conclusions):

| Pair (A - B) | Diff (pp) | 90% CI (pp) | Equivalent within 1 pp | Smallest margin (pp) |
|---|---|---|---|---|
| POS_MADDPG_NOMA - FOS_MADDPG_NOMA | +0.27 | [-0.07, 0.62] | yes | 0.62 |
| POS_MADDPG_NOMA - POS_MAPPO_NOMA | +0.16 | [-0.33, 0.64] | yes | 0.64 |
| POS_MADDPG_NOMA - POS_MADDPG_noSIC | +0.23 | [-0.55, 1.01] | no (TOST p 0.052) | 1.01 |
| FOS_MADDPG_NOMA - FOS_MADDPG_noSIC | +0.18 | [-0.30, 0.66] | yes | 0.66 |
| POS_MAPPO_NOMA - POS_MAPPO_noSIC | -0.22 | [-0.87, 0.44] | yes | 0.87 |

Reading: in `lin-env-v1` the learned methods and their noSIC variants perform the same within about 1 pp; the one non-equivalent pair misses only because the POS_MADDPG noSIC runs vary more across training seeds (sd 0.82 pp). n = 5 per group, so the test has low power; descriptive only.

## F-8 | 2026-11-18 | S-5: the learned policies offload everything at near-full power/bandwidth, but do not pick the nearest UAV

Source: `results/s5_policy_diagnostics_2026-11-18/` (per_run.csv sha256 323f8fbedc34...); spec Section 11 S-5; TE-083. 15 runs (POS_MADDPG, FOS_MADDPG, POS_MAPPO, SIC, N = 8, seeds 0-4), validation seeds 2000-2099, greedy.

- 0/15 runs are "close to NearestUAVFullPower" by the registered rule. They offload 97-100% of tasks with mean power_frac 0.99-1.00 (MADDPG) or 0.73-0.95 (MAPPO) and mean bw_frac 0.95-1.00, but their UAV choice agrees with the nearest UAV only 47-52% of the time, about chance with two UAVs.
- Their success is within about 1 pp of the heuristic (per method +0.21 to +0.50 pp; runs -0.39 to +0.83 pp).
- Reading: the saturation near 99% does not come from learning a clever policy; with v1.0's link capacity, "offload everything at (near) full power to some UAV" already succeeds, and which UAV is chosen barely matters. This is direct evidence for P-003 (offloading too easy) and explains F-2 and F-7. An informal check on one run (not a registered metric) suggests each sensor keeps one fixed UAV regardless of position.

## F-9 | 2026-11-18 | Decision: P3 reopened under a new condition; lin-env-v1.1 = v1.0 + A-42 (our assumption)

HUMAN decision 2026-11-18, superseding the P3 part of F-4/F-6: the per-carrier constraint "sum of bandwidth fractions <= 1" (supported by Lin's text and R-6) is accepted, enforced by proportional rescaling and recorded as our assumption A-42, not as a rule confirmed by Lin (spec Sections 6 and 12). v1.1 is meant as a text-closer base for the extension, not as a reproduction of Lin's numbers; v1.0 and its results stay unchanged as the reproduction milestone. Pilot training and retraining are not approved yet.

## F-10 | 2026-11-18 | lin-env-v1.1 (A-42) with non-learning policies: offloading still close to saturation

Source: `results/v1_1_heuristics_2026-11-18/` (summary.csv; manifest: commit 7df202e + uncommitted v1.1 code, git_dirty true, diff and untracked files hashed); spec Section 12 check 7; TE-087. Validation seeds 2000-2099, POS, SIC; paired v1.1 - v1.0 difference with 95% bootstrap CI.

| Policy | N = 2 | N = 8 | N = 12 |
|---|---|---|---|
| NearestUAVFullPower v1.0 -> v1.1 | 0.998 -> 0.998 | 0.989 -> 0.973 (-1.56 pp [-1.91, -1.23]) | 0.980 -> 0.935 (-4.45 pp [-4.98, -3.93]) |
| RandomPolicy v1.0 -> v1.1 | 0.770 -> 0.769 | 0.754 -> 0.744 (-0.99 pp) | 0.749 -> 0.729 (-2.00 pp) |
| GreedyLocalOrOffload v1.0 -> v1.1 | 0.998 -> 0.998 | 0.997 -> 0.997 | 0.995 -> 0.992 |
| LocalComputing | identical | identical | identical |

v1.1 equals the S-3 N1-prop variant exactly (independent implementations). Reading: A-42 makes offloading only slightly harder (mostly at N = 12); the full-power heuristic stays at 93-99%, so learned methods on v1.1 are expected to stay near saturation (to be checked by the pilot if approved). Latency of the heuristic rises (N = 12: 1.93 -> 3.90 ms).

## F-11 | 2026-11-19 | v1.1 pilot (spec Section 12 step 3): learned methods still saturated; MAPPO learns to avoid shared carriers

Source: `results/pilot_v1_1_2026-11-18/` (runs trained from a clean worktree of commit 835884b, git_dirty false, `configs/lin2025_v1_1.yaml`, seed 0, 20 000 episodes; MADDPG resumed once from ckpt.pt at about episode 10 000 after P-024). Training check: `pilot_check/pilot_check.json`. Evaluation: `eval_val_v1_1/summary.csv` and `diag_v1_1/summary.csv`. Validation seeds 2000-2099, greedy, N = 8, POS, SIC. Paired difference with NearestUAVFullPower on the same seeds and states, with a 95% bootstrap CI (10 000 resamples, RNG seed 0). The v1.0 seed-0 numbers come from `results/s5_policy_diagnostics_2026-11-18/per_run.csv` (same seeds and method). TE-099.

| Quantity | POS_MADDPG_NOMA v1.0 -> v1.1 | POS_MAPPO_NOMA v1.0 -> v1.1 |
|---|---|---|
| Success rate (learned) | 0.9969 -> 0.9798 | 0.9950 -> 0.9969 |
| NearestUAVFullPower on the same seeds | 0.9886 -> 0.9730 | 0.9886 -> 0.9730 |
| Learned - heuristic, pp [95% CI] | +0.82 [0.57, 1.09] -> +0.68 [0.18, 1.18] | +0.64 [0.36, 0.94] -> +2.39 [1.86, 2.93] |
| Offload fraction | 1.0 -> 1.0 | 1.0 -> 1.0 |
| Agreement with nearest UAV | 0.502 -> 0.508 | 0.506 -> 0.510 |
| Mean power fraction | 0.950 -> 0.963 | 0.868 -> 0.920 |
| Mean bandwidth fraction | 1.000 -> 1.000 | 0.975 -> 0.961 |
| Fraction of sensor-slots on a shared carrier (heuristic: 0.425) | 0.029 -> 0.25 | 0.013 -> 0.0 |

Training checks (A-39): T1 and T2 pass for both runs (MADDPG Delta -0.27 pp, best minus last 0.63 pp; MAPPO Delta +0.13 pp, best minus last 0.0 pp). Local_Computing on the same seeds: 0.6265.

Reading:
1. v1.1 is still saturated for learning: both methods reach 98-99.7% success against Lin's 85.63% (MADDPG) and 71.4% (MAPPO, A-35).
2. The ranking is opposite to the paper's: on v1.1 POS_MAPPO is above POS_MADDPG by about 1.7 pp (one training seed, so not a tested comparison).
3. The learned policies still offload everything, and their UAV choice is still at chance level relative to distance.
4. Under v1.1 MAPPO never shares a carrier, and its margin over the heuristic grows from +0.64 to +2.39 pp. This is the only new behaviour A-42 induces. The shared-carrier fraction was already low on v1.0 (0.013-0.029), probably because co-channel NOMA interference already penalises sharing.

Implication for step 4 (75 runs on v1.1): the pilot gives no sign that v1.1 would separate the methods as the paper does, or move them toward the paper's levels. This is a pilot with one seed; it is input for the HUMAN's step 4 decision, not a result.

## F-12 | 2026-11-20 | Reproduction conclusion: what matches, what does not, and a non-learning heuristic above Lin's learned numbers

Sources: `results/eval_test_2026-11-18/` (F-2); `results/t5_table4_snr_2026-11-20/` (test T-5, spec Section 13; `t5_scores.csv` sha256 0a5af570a29e..., `t5_decision.json` 9ea023182e90..., `t5_replay_per_L.csv` f74ac90b049a...); `results/v1_2_baselines_2026-11-20/` (`summary.csv` sha256 c641ac8204e2..., `per_seed.csv` 94737f9cd6250..., commit f4e8f0c, git_dirty false). Validation seeds 2000-2099, non-learning policies, POS, SIC unless noted; paired v1.2 - v1.0 difference with 95% bootstrap CI (10 000 resamples, RNG seed 0).

What matches:
1. Local_Computing (F-2): success 0.6271 vs Lin 0.6125 (A-32), latency 18.72 ms vs 18.76 ms, after calibration of c_cyc and kappa on non-learning data (T-1, T-3). Local_Computing is identical under v1.0 and v1.2 (summary.csv, diff 0.0 at every N).
2. Table 4 under v1.2 (test T-5): replaying the Table 4 slot in `LinMECEnv` with an extra link loss of L dB, all 8 sensors match the paper's success/fail under both readings (R1, R2) for L in [5.0, 8.75] dB (16 of 121 grid values, one contiguous interval; `t5_scores.csv`). At L = 0 (v1.0) the replay gives 7/8 under each reading (MU6 predicted to succeed, paper says it fails), the same 14/16 as T-2, reproduced exactly. The pre-registered rule gave L* = 7.0 dB (A-44, lin-env-v1.2).

What does not match:
1. Learned methods (F-2, F-11): at N = 8 on v1.0 all six learned configurations reach 0.988-0.993 success against Lin's 0.3462-0.8563; the reproduction gate fails on all four items. POS_MADDPG_NOMA 0.9927 vs 0.8563. The v1.1 pilot (one seed) was also saturated (0.980 and 0.997).
2. The ranking of methods and the SIC effect are not reproduced (F-2); this has not been tested on v1.2 because learned methods were not retrained on it.

Heuristic levels on v1.2 (L = 7 dB), success rate v1.0 -> v1.2 [paired diff 95% CI, pp] (`results/v1_2_baselines_2026-11-20/summary.csv`):

| Policy | N = 2 | N = 8 | N = 12 |
|---|---|---|---|
| NearestUAVFullPower | 0.998 -> 0.974 [-3.2, -1.7] | 0.9886 -> 0.9671 [-2.46, -1.84] | 0.9796 -> 0.9574 [-2.49, -1.95] |
| GreedyLocalOrOffload | 0.998 -> 0.974 | 0.9971 -> 0.9755 | 0.9953 -> 0.9732 |
| RandomPolicy | 0.770 -> 0.631 [-15.3, -12.5] | 0.7540 -> 0.6315 [-13.0, -11.4] | 0.7489 -> 0.6275 [-12.7, -11.6] |
| LocalComputing | 0.609 | 0.6265 | 0.6248 |

NearestUAVFullPower noSIC at N = 8: 0.9771 -> 0.9549 (diff -2.23 pp [-2.55, -1.90]); with SIC 0.9671, so SIC adds about 1.2 pp for this heuristic on v1.2. NearestUAVFullPower across N on v1.2: 0.974, 0.9735, 0.9705, 0.9671, 0.9601, 0.9574 for N = 2, 4, 6, 8, 10, 12 (slope about -0.17 pp per sensor). Mean latency on v1.2 at N = 8: 2.65 ms (heuristic), against 7.48 ms for Lin's POS_MADDPG_NOMA.

Reading (plain):
1. A link loss that makes Table 4 match under both readings lowers the heuristics by only about 2.2-2.5 pp (full power) and about 12-14 pp (random). The simple "offload to the nearest UAV at full power" heuristic still succeeds in 95.7-97.4% of tasks at every N, and GreedyLocalOrOffload in 97.2-97.6%. Both are above Lin's best learned result of 85.63% (POS_MADDPG_NOMA, N = 8). So under every Table-4-consistent reading tested here (T-2 candidates a-d at 14/16, and T-5 with L in [5.0, 8.75] dB), a non-learning heuristic exceeds Lin's learned numbers. Lin's reported 85.63% therefore cannot be reproduced as "a learned policy beating simple heuristics" in this environment family. Either the paper's environment is harder in a way the paper does not state, or their heuristics/learners are not comparable to ours; the paper does not let us decide.
2. The Table 4 outcomes are consistent with a weaker link but do not by themselves require a loss of 7 dB: the descriptive scan with path-loss exponent alpha = 2.4 (L = 0) also matches 8/8 under both readings, and the heuristic success under such a model was not measured.

Limits: the evidence for A-44 is the 6 offloading sensors of one slot; the feasible range was first seen in an exploratory probe (TE-100) before registration, so T-5 is a confirmation of a seen range, not a blind test; Table 4 has known inconsistencies (UAV assignment, A-31); A-44 is our assumption, not a value stated by Lin; learned methods were not retrained on v1.2, so no statement is made about what they would reach there; v1.0 and its results stay the reproduction milestone. The T-5 outputs were produced from commit 5acb60a, then `scripts/run_t5.py` received a lint-only change (itertools.pairwise); a rerun in a scratch folder gave byte-identical outputs.

## F-13 | 2026-11-21 | Audit tests T-6, T-7, T-9, T-11, T-12, T-13, T-A1, T-A2, T-A8 (spec Section 14 and its 2026-11-21 addendum)

Sources: all runs from clean commit 97e81c9 (git_dirty false), validation seeds 2000-2099, non-learning policies or fresh/stored actors (no training, no LLM). Folders `results/audit_<test>_2026-11-20/` (t6, t7, t9, t11, ta1, ta2, ta8) and `results/audit_t1{2,3}_2026-11-21/`. sha256 (first 16 hex): t6_feasible_region.csv 565fbc0b066e9584; t7_summary.json 42e2ea4e1ebd817d; t9_signatures.csv 15c768bb376183b3; t9_summary.json 9848833f3d44d21c; t11_summary.csv 4340259e3a1d05a5; t12_summary.json d59a3383ebe94b5f; t13_energy.csv 42a27b700196f285; ta1_summary.csv b11cb2726ce5f3bb; ta2_implied_power.csv 8d8dd1e0f6706323; ta8_summary.csv c8ac1e29db325ad6.

Results:
1. **T-6 (Table 4 replay, 8 cells x 121 L x 2 readings = 1 936 replays): non-discriminating.** Control cell reproduces T-5 exactly. Only two cells have a non-empty feasible set, both at 250 MHz per carrier: independent and proportional (A-42), each F = [5.0, 8.75] dB (16 points; identical). Equal: F empty (R1 [9.75, 10.25], R2 [9.25] disjoint); sequential: F empty. **All four 62.5 MHz (B/M total split) cells are inconsistent with Table 4 at every L** (best 14/16). Table 4 does not separate independent from proportional sharing.
2. **T-7 (oracle ceiling, criterion C_oracle(N = 2) >= 0.98).** v1.0: 0.998 [0.996, 0.9995], pass. v1.2 (L = 7): 0.974 [0.966, 0.9815], fail (borderline CI). Of the 32 T-6 feasible points, 8 pass (L = 5.0-5.75 dB in both cells), all borderline (CI contains 0.98); 65 of 242 grid (B, L) pairs pass at N = 2. So the A-44 midpoint L* = 7 dB sits outside the part of the Table-4-consistent range that also passes this necessary check; the lower edge of that range passes only marginally.
3. **T-9 (signatures, all 34 configurations run: v1.0, v1.2 and every T-6 feasible point; 9.7 cpu-s per configuration).** No configuration and no policy shows the S2 drop (>= 20 pp, N = 2 -> 12) or the S3 SIC gain (>= 15 pp). NearestUAVFullPower: drop 1.5-1.8 pp (independent), 7.5-9.2 pp (proportional); oracle drop <= 0.07 pp. **Pre-registered prediction P-SIC holds**: SIC gain at N = 8 under the independent rule is 1.15-1.29 pp (NearestUAVFullPower) and 0.05-0.09 pp (GreedyLocalOrOffload), all <= 5 pp, no violation. Under proportional it is 2.25-2.41 pp and 0.09-0.15 pp. Within the Table-4-consistent region the sharing rule roughly doubles the SIC gain but stays far below Lin's 19-26 pp. The 62.5 MHz configurations were not in T-9 (outside F by item 1), so the external review's claim of a large SIC gap at 62.5 MHz + A-42 is neither confirmed nor refuted here.
4. **T-11 (sharing rule on v1.2).** Stop checks pass (independent rows equal `v1_2_baselines` in 25 groups; Local identical across rules). NearestUAVFullPower, rule minus independent: proportional = equal -2.69 pp [-3.20, -2.19] at N = 8 and -6.67 pp [-7.47, -5.88] at N = 12 (latency 2.65 -> 3.95 ms and 3.10 -> 6.00 ms); sequential -20.9 / -38.2 pp (order dependent). GreedyLocalOrOffload changes by <= 1.7 pp under every rule.
5. **T-12 (C/D consistency, report only).** Required rate C/D: Table 4 23.7-52.9 Mbit/s (max/min 2.23, 0/8 below R_0, 0/8 above 200 Mbit/s, Spearman(C, D) 0.25); environment (A-5 + A-33, 8 000 tasks) p1 10.3, p50 31.3, p95 224, p99 544 Mbit/s (p99/p1 53; 0.8% below R_0; 5.8% above 200 Mbit/s; Spearman 0.01). Two-sample KS: D = 0.332, **p = 0.275**: with 8 Table 4 points the difference is not statistically detectable. Medians agree; the environment has a much wider spread, with tails Table 4 does not show. The external review's p = 0.008 (test unstated) is not reproduced by the registered test. Not used to choose a deadline law.
6. **T-13 (energy headroom).** 4 policies x {v1.0, v1.2} x N {8, 12} x 100 episodes: **0 energy failures**; the largest fraction of a sensor battery spent in an episode is 8.3e-6; UAVs at most 1.7% (hover energy). The energy branches of Eq. 15 never triggered in these runs.
7. **T-A1 (fresh, untrained actors, N = 8).** Success: v1.0 POS_MADDPG 0.832, FOS_MADDPG 0.931, POS_MAPPO 0.815; v1.2 0.761 / 0.821 / 0.714 (mean power and bandwidth fractions about 0.5). Reward equivalents vs Lin's Fig. 4a start points: within the +-1.0 digitisation uncertainty only for v1.0 POS_MADDPG (+0.99) and v1.2 POS_MAPPO (+0.85); FOS is +15 to +20 above Lin's start (7.5).
8. **T-A2 (implied power).** Under A-11 (e0 = p T0) and A-34, FOS_MADDPG implies 0.517 W mean transmit power. Required statement: this depends on A-11 and A-34; it is conditional evidence, not a value confirmed by the authors. Mean deadline of successful tasks (NearestUAVFullPower, N = 8) 25.9 ms (v1.0), 26.4 ms (v1.2).
9. **T-A8 (Gaussian noise on stored actors, 22 checkpoints).** At sigma = 0 stored actors reach 0.980-0.997 success with mean power fraction 0.85-1.0. Noise sigma 0.5 lowers success to 0.88-0.92 (mean power about 0.72-0.81), sigma 0.7 to 0.76-0.81.

What these tests do NOT show: they do not select a bandwidth reading, sharing rule or L (T-6 is non-discriminating between the two remaining cells), they do not show that the paper's environment is any of the tested ones, and nothing here is calibration; no assumption, default or config changed. The C/D test has low power (8 points). Lin's learned numbers were used only as the thresholds of T-7/T-9 (HUMAN 2026-11-20).

Reading (plain): every configuration that matches Table 4 uses 250 MHz per carrier, and none of them gives Lin's load or SIC behaviour to non-learning policies, so neither the shared-bandwidth rule nor the extra link loss explains Lin's learned numbers. A-44 at 7 dB fails the necessary oracle check at N = 2 (0.974 < 0.98), while v1.0 passes.

## F-14 | 2026-11-21 | T-15: power control under carrier sharing (stored agents, best responses, Table 4, random policy)

Source: `results/audit_t15_2026-11-21/` from clean commit f45e860 (git_dirty false), registration 06d7832 (spec Section 14, T-15), validation seeds 2000-2099, N = 8 unless stated, no training, no LLM. sha256 (first 16 hex): t15_a_by_method.csv a727d71d842a472f; t15_a_runs.csv 9c8d31257414d087; t15_a_events.csv 2fc1867efe033ffa; t15_b_geometry.csv 679693ef0dffe7db; t15_c_table4.csv 7191626ef33e830b; t15_d_random.csv fc997452ef466374. Stop rule (recomputed group rate = env rate) passed for every event. Parts B-D had been seen in exploratory form before registration (disclosed in the spec); Part A is new.

**Part A (stored actors, 20 unique N = 8 checkpoints, greedy, own training environment).** Fraction of offloaded sensor-slots on a shared (UAV, subcarrier) group, per method pooled over runs: FOS_MADDPG_NOMA 0.348, FOS_MADDPG_noSIC 0.199, POS_MADDPG_NOMA 0.233, POS_MAPPO_NOMA 0.245 (v1.0); pilot v1.1: POS_MADDPG 0.25, POS_MAPPO 0.0. Per run the fraction ranges from 0.0 to 0.50 and equals `s5_policy_diagnostics_2026-11-18/per_run.csv` (`shared_group_frac`) run by run.

| Method (sharing rule) | mean p alone | mean p shared | shared - alone [95% CI] | BR < 0.85 | median R(BR)/R | within 0.05 of BR | order inversions | Reading (registered rule) |
|---|---|---|---|---|---|---|---|---|
| FOS_MADDPG_NOMA (indep.) | 1.000 | 1.000 | -0.000 [-0.000, 0.000] | 0.279 | 2.22 | 0.55 | 0.003 | no evidence of lowering |
| FOS_MADDPG_noSIC (indep.) | 1.000 | 1.000 | -0.000 | 0.0 | 1.00 | 1.00 | 0.0 | no evidence of lowering |
| POS_MADDPG_NOMA (indep.) | 0.988 | 0.994 | +0.006 [0.004, 0.007] | 0.271 | 1.99 | 0.54 | 0.017 | no evidence of lowering |
| POS_MADDPG_NOMA (prop., pilot) | 0.992 | 0.877 | -0.115 [-0.123, -0.106] | 0.439 | 1.38 | 0.25 | 0.288 | lowers power when sharing |
| POS_MAPPO_NOMA (indep.) | 0.895 | 0.706 | -0.188 [-0.194, -0.182] | 0.643 | 1.43 | 0.067 | 0.486 | lowers power when sharing |
| POS_MAPPO_NOMA (prop., pilot) | 0.920 | - | - | - | - | - | - | too few shared events (0) |

**Part B (best response on the environment's geometry, partner at full power, 56 000 ordered pairs per row).** v1.0: BR < 0.85 in 32.4% of pairs, median BR 0.94, median R(BR)/R(p = 1) 2.52 (mean 2.20). v1.2: 31.8%, 0.94, 1.415 (mean 1.415). Identical for bandwidth fraction 1.0 and 0.45, because the noise power does not scale with bandwidth (A-2) and every rate is far above R_0.

**Part C (Table 4 sensors, own BR with the others fixed).** The alone sensors: MU0 (99.9% power) is at its BR (1.00); MU4 (31.1%) has BR 1.00 and leaves a factor 1.73 (L = 0) to 2.33 (L = 7) of its rate. Co-channel pairs (MU3/MU5 on carrier 2, MU6/MU7 on carrier 1, powers 36.2/35.7% and 51.0/49.0%): at L = 0 some are at or near their BR (MU7 ratio 1.000 under R1, 1.06 under R2; MU3 1.13 under R1; MU5 1.08 under R2), others are not (MU6 2.83 / 2.39); at L = 7 dB every BR is 1.00 and the ratios are 1.04-2.25 (MU5 1.65 under R2, 2.21 under R1).

**Part D (RandomPolicy, SIC - noSIC, pp).** v1.0 FOS: 1.45 (N = 2), 9.74 (N = 8; 0.8126 vs 0.7153), 13.78 (N = 12); v1.0 POS: 0.75, 4.56, 6.73; v1.2 FOS: 0.70, 5.71 (0.6276 vs 0.5705), 8.14; v1.2 POS: 0.25, 2.51, 4.01.

Reading (plain):
1. **Correction of F-11.** F-11 said the shared-carrier fraction "was already low on v1.0 (0.013-0.029)". Those two values are the seed-0 runs only; over 5 seeds learned policies share a carrier in 0-50% of offloaded sensor-slots (about 25% on average). Sharing is not rare. The hypothesis "agents keep full power because sharing is too rare to learn from" (P-028, external review) is therefore not supported.
2. MADDPG agents share often and still keep full power, although their best response is lower in about 27-28% of shared cases and would roughly double their rate (median factor 2.0-2.2). They lose nothing on the reward, because their tasks succeed anyway (success about 99%, F-2): rates are far above what the deadlines need. MAPPO and the v1.1 MADDPG pilot do lower power when sharing (order inversions in 29-49% of shared groups), but not to the best response (7-25% within 0.05).
3. SIC can matter in this environment: for a random policy it is worth up to 13.8 pp (v1.0 FOS, N = 12); for the learned policies it is worth about 0 (F-2, F-7). The missing SIC effect of the learned methods is a property of the saturated regime, not of the SIC model.
4. Table 4: one alone sensor (MU4) uses 31% power and loses a factor 1.7-2.3 in rate; the co-channel pairs are near their best responses only under some readings (L = 0) and not under v1.2 (L = 7 dB). Whether Lin's policy exploits the decoding order cannot be decided from one slot.
5. Lin's FOS_MADDPG_NOMA (60.88%) is below a uniform random policy in v1.0 (81.26%) and v1.2 (62.76%) at N = 8.

What T-15 does NOT show: anything about Lin's agents beyond the one Table 4 slot; best responses maximise a sensor's own rate, not success or the team reward; no assumption changed.

## F-15 | 2026-11-30 | Sensor energy of the non-learning policies on v1.0 and v1.2 (stored artifact, no new run)

Source: `results/v1_2_baselines_2026-11-20/summary.csv` (sha256 c641ac8204e2..., commit f4e8f0c, git_dirty false, validation seeds 2000-2099, 100 episodes per cell, POS, SIC unless noted), the same artifact as F-12. Column `mean_energy_mw` (A-34: mean sensor energy per 1 s slot, averaged over successful tasks; offload energy e0 = p T0, A-11). Paired v1.2 - v1.0 difference with 95% bootstrap CI as in F-12. Read on 2026-11-30 (TE-119); the numbers were stored on 2026-11-20 but not reported until now.

| Policy | N = 2 | N = 8 | N = 12 |
|---|---|---|---|
| NearestUAVFullPower | 1.00 -> 2.27 mW [+1.25, +1.30] | 1.43 -> 2.65 mW [+1.20, +1.23] | 1.93 -> 3.10 mW [+1.16, +1.19] |
| GreedyLocalOrOffload | 11.93 -> 12.71 | 12.27 -> 12.99 [+0.68, +0.76] | 12.27 -> 12.99 |
| RandomPolicy | 6.54 -> 9.11 | 7.03 -> 9.40 [+2.29, +2.45] | 7.42 -> 9.79 |
| LocalComputing | 18.81 | 18.91 | 18.87 |

NearestUAVFullPower noSIC at N = 8: 2.03 -> 3.20 mW. Lin Table 2 (spec Section 4): POS_MADDPG_NOMA 5.68 mW, FOS_MADDPG_NOMA 4.195 mW, POS_MAPPO_NOMA 11.41 mW, Local_Computing 18.76 mW.

Reading (plain): offloading at full power is not an energy trade-off in this environment. At N = 8 on v1.2 the full-power heuristic spends 2.65 mW, less than half of Lin's POS_MADDPG_NOMA (5.68 mW) and below FOS_MADDPG_NOMA (4.195 mW), while its success (0.9671, F-12) is higher than both. The transmission lasts only milliseconds even at full power, so p T0 stays small (A-11), whereas local computation costs about 19 mW. (At v1.2's low SNR a lower power would save some more energy per bit, design E-4; the heuristic does not need it.) Adding an energy term would therefore not remove the heuristic's lead.

Limits: depends on A-11 (e0 = p T0; the paper writes tau p) and A-34 (successful tasks only); Lin's energy unit conversion is unstated (gap analysis H-3); the energy constraint never binds (T-13, F-13). Lin's energy numbers are compared, not used as targets.

## F-16 | 2026-11-30 | env-v3.1 non-learning rho sweep: exit gate NOT passed (UB-0 within 0.3-0.9 pp of the informed heuristic)

Sources: calibration `results/v3_1_rho_calib_2026-11-30/` (`f_values.json` sha256 59fd3fbbaebab6f7..., commit 3b04575, git_dirty false; seeds 1000-1099, 1000 slots); sweep `results/v3_1_sweep_2026-11-30/` (commit 8b86276, git_dirty false, 4 workers, validation seeds 2000-2099, 100 episodes x 10 slots, N = 8, K = 2, M = 4, POS, SIC, v1.2 base; sha256 `per_episode.csv` c9a79fb040b0edd4, `summary.csv` adc29d7f03d591dc, `gate.json` 5b7d745254bc0af2, `rho_realised.csv` 7be4ee5eb2f85594). Registration: spec Section 15 (c7dc48a). Stop rule (no policy above UB-0 in any slot) not triggered.

Calibration: Dbar = 9.72e9 cycles/s (per-slot demand p10 2.34e9, p50 8.01e9, p90 1.99e10); f_c = 6.08, 4.05, 3.04, 2.43 GHz for rho = 0.8, 1.2, 1.6, 2.0. Realised rho on the validation seeds: mean 0.77, 1.15, 1.53, 1.92 (p10-p90 0.21-1.54 at 0.8; 0.52-3.85 at 2.0).

Success rate (mean over 100 episodes):

| Policy | rho 0.8 | 1.2 | 1.6 | 2.0 |
|---|---|---|---|---|
| UB-0 (bound) | 0.9140 | 0.8834 | 0.8466 | 0.8134 |
| InformedEDFGreedy (informed, centralised) | 0.9110 | 0.8774 | 0.8394 | 0.8045 |
| GreedyLocalOrOffload | 0.8946 | 0.8552 | 0.8135 | 0.7800 |
| LoadAwareGreedy (decentralised, A-49) | 0.8820 | 0.8345 | 0.7900 | 0.7595 |
| NearestUAVFullPower | 0.8765 | 0.8174 | 0.7478 | 0.6744 |
| LocalComputing | 0.6265 | 0.6265 | 0.6265 | 0.6265 |
| RandomPolicy | 0.5934 | 0.5734 | 0.5512 | 0.5264 |

**Exit gate (registered, Section 15.6): gap UB-0 - best heuristic (InformedEDFGreedy at every level) = 0.30 [0.17, 0.44], 0.60 [0.44, 0.76], 0.73 [0.55, 0.91], 0.89 [0.69, 1.11] pp. 0 of 4 levels reach 5 pp: the gate fails.** LocalComputing is identical at every level (control). Mean energy: NearestUAVFullPower 2.5-2.6 mW, greedy policies 13.8-16.0 mW, Local 18.9 mW. InformedEDFGreedy has no "compute" failures by construction (it keeps tasks it cannot serve local, where they fail as "deadline").

Descriptive only (NOT registered, computed after seeing the gate; same paired bootstrap): gap of UB-0 to the decentralised heuristics. GreedyLocalOrOffload 1.94 [1.62, 2.26], 2.81 [2.45, 3.20], 3.31 [2.91, 3.75], 3.34 [2.91, 3.77] pp; LoadAwareGreedy 3.20, 4.89 [4.34, 5.44], 5.66 [5.10, 6.22], 5.39 [4.88, 5.94] pp; NearestUAVFullPower 3.75 to 13.9 pp.

Reading (plain): adding a UAV CPU budget makes the naive full-offload heuristic fall (0.877 -> 0.674 as rho goes 0.8 -> 2.0), but a simple greedy that sees the slot's tasks schedules almost as well as the exact per-slot optimum of a relaxed problem (within 1 pp), and even the decentralised GreedyLocalOrOffload stays within 2-3.4 pp. In env-v3.1, as registered, there is almost no room for a learned allocation policy to beat simple scheduling. A likely structural reason (not tested): slots are independent (one task per sensor per slot, queues empty at every slot start, batteries never bind), so each slot is a small one-shot scheduling problem that greedy EDF solves nearly optimally; nothing a policy does now affects later slots.

Limits: UB-0 is a relaxation (no interference, zero transmission time), so the true optimum is between the informed heuristic and UB-0; the gap could only be smaller. Only N = 8, POS, SIC, v1.2 base. The descriptive decentralised gaps were not pre-registered and do not change the gate. Priority classes (env-v3.2) were not tested; their analytic estimate (extension design 4.3) used equal CPU sharing, not EDF, and may not carry over.

## F-17 | 2026-11-30 | env-v3.2e (E-4 energy budget) eta exploration: room only at the smallest budget (exploratory calibration)

Source: `results/v3_2e_explore_eta_2026-11-30/` (commit 7082fb9, git_dirty false, 12 workers, 15.8 s; calibration seeds 1000-1099 only; sha256 `summary.csv` a7a80ba500c761c2, `per_episode.csv` f2bde61c98df9735, `selection.json` fd06bb439829cc05). Protocol and selection rule written before the run (extension design 11.5, TE-123). Cbar = 0.7975 Mbit, E_ref = 0.1956 J per cycle (all-local energy). Stop rule (no policy above UB-H in an episode) not triggered. This is exploratory calibration with non-learning policies, not a gate.

Success rate, rho = 1.6 (rho = 1.2 in the artifact, same pattern):

| eta | UB-H | BudgetPaced | MyopicGreedy | InformedEDFGreedy | NearestUAVFullPower | gap (pp) |
|---|---|---|---|---|---|---|
| 0.05 | 0.688 | 0.576 | 0.389 | 0.025 | 0.264 | 11.2 |
| 0.10 | 0.833 | 0.811 | 0.452 | 0.068 | 0.562 | 2.2 |
| 0.20 | 0.835 | 0.819 | 0.555 | 0.174 | 0.724 | 1.7 |
| 0.40 | 0.835 | 0.820 | 0.717 | 0.383 | 0.738 | 1.5 |
| 1.00 | 0.835 | 0.821 | 0.827 | 0.821 | 0.738 | 0.9 |

(gap = UB-H minus the best of BudgetPaced, MyopicGreedy, InformedEDFGreedy, GreedyLocalOrOffload.) rho = 1.2: gap 11.9 pp at eta = 0.05, 0.7-1.5 pp for eta >= 0.1.

Selection (mechanical, design 11.5): admissible eta = {0.05} at both rho; chosen rho = 1.6 (tie rule), chosen set = {0.05}.

Reading (plain): the energy budget hurts energy-naive heuristics a lot (InformedEDFGreedy falls to 2.5-38% for eta <= 0.4, because local computing costs about 19.6 mJ and the budget runs out early), but a simple pacing heuristic that offloads at low power (BudgetPaced) stays within about 1-2 pp of the per-cycle bound for every eta >= 0.1. The reason is visible in the numbers: offloading at about twice the minimum power costs much less than local computing, so with a budget of 10% of the all-local energy or more, energy is almost never binding for a heuristic that avoids local computing. Only at eta = 0.05 (about 9.8 mJ per sensor per cycle, half of one local task) does the budget bind for offloads too, and there the gap is 11-12 pp. Whether that gap is real room for learning or a weakness of BudgetPaced's fixed constants (power margin 2, pacing factor 2) is not known: the constants were fixed before the run and not varied.

Limits: calibration seeds only; one N; UB-H is a relaxation (no interference, release 0, smallest possible offload energy), so the true optimum lies between the best heuristic and UB-H. Energy failures of BudgetPaced/MyopicGreedy are rare (<= 0.16 per episode of 80 tasks; NOMA interference slows a transmission planned interference-free).

## F-18 | 2026-11-30 | env-v3.2e robustness check: a stronger pacing heuristic closes most of the eta = 0.05 gap; no eta admissible, no gate registered

Source: `results/v3_2e_robust_2026-11-30/` (commit 8e9500e, git_dirty false, 6 workers, 11.8 s; calibration seeds 1000-1099 only; rho = 1.6; sha256 `summary.csv` 039d8dca056175bc, `per_episode.csv` 7d84068e9d1c765f, `selection.json` e81facb2e557e389). Rules written before the run: extension design Section 12 (TE-125). Stop rule (no policy above UB-H in an episode) not triggered. 24 variants BudgetPaced(m, k) / OpportunisticPaced(m, k), m in {1.1, 1.5, 2, 3}, k in {1, 2, 4}, plus the F-17 heuristics.

| eta | UB-H | best heuristic (success, active_slot_ratio) | gap (pp) | BudgetPaced(2, 2) of F-17 | MyopicGreedy |
|---|---|---|---|---|---|
| 0.03 | 0.4575 | OpportunisticPaced(1.1, 2): 0.4120 (0.90) | 4.55 | 0.3530 (0.45) | 0.2299 |
| 0.05 | 0.6876 | OpportunisticPaced(1.5, 2): 0.6298 (0.92) | 5.79 | 0.5759 (0.71) | 0.3888 |
| 0.07 | 0.8088 | OpportunisticPaced(2, 2): 0.7581 (0.96) | 5.06 | 0.7442 (0.91) | 0.4865 |

Fixed best heuristic (highest summed success): OpportunisticPaced(m = 1.5, k = 2). **Selection (design 12.4): no eta admissible (every gap < 7 pp); no primary eta; no gate registered.** By the rule written before the run, option (c) follows (HUMAN, 2026-11-30: (c) if the strongest heuristic leaves no room).

Reading (plain): skipping expensive transmissions and keeping energy for later slots (OpportunisticPaced) raises the best heuristic by 5.4 pp at eta = 0.05 (0.576 -> 0.630) and keeps sensors active in about 90% of their usable slots. What is left between the best heuristic and the bound is 4.5-5.8 pp, and part of that comes from the bound's relaxations (no interference, release time 0, the smallest possible offload energy), so the real room for a learned policy is smaller still. The F-17 gap of 11.2 pp was mostly a weakness of the fixed BudgetPaced(2, 2). Together with F-16: across a CPU budget (env-v3.1) and an energy budget (env-v3.2e), simple informed heuristics stay within about 1-6 pp of an upper bound.

Limits: calibration seeds only (no validation run, since no gate was registered); rho = 1.6 and N = 8 only; the heuristics are informed (they read the slot's tasks and channels), so a decentralised learner would be compared with a stronger reference than it can itself see; the grid of 24 variants was chosen before the run and its best values (m 1.1-2, k = 2) are inside the grid except m = 1.1 at eta = 0.03.

## F-19 | 2026-11-30 | C1 N-sweep (spec Section 16): optimisation gap small in R-A and R-B at every N; flagged in R-C at every N; large information gap

Source: `results/c1_nsweep_2026-11-30/` (commit e18d202, git_dirty false, 3 workers, 29 s; validation seeds 2000-2099, 100 episodes per (regime, N); sha256 `gaps.csv` 5ffa42aa01f9c84c, `summary.csv` 894c409f219851b8, `per_episode.csv` 92e1629f034d31b7, `solver_flags.csv` 20bdc43c6b94c0b0 (header only: every MILP solved to optimality)). Registration: spec Section 16 (b305e33). Stop rules not triggered. A first launch crashed before writing results (P-035, fixed in e18d202).

Gaps in pp, paired 95% CI (bound = UB-0 for R-A/R-B, UB-H for R-C):

| Regime | N | bound | best centralised | best decentralised | optimisation gap | information gap | room flag |
|---|---|---|---|---|---|---|---|
| R-A v1.2 | 8 / 16 / 24 / 32 | 0.976 / 0.975 / 0.975 / 0.975 | GreedyLocalOrOffload 0.976 / 0.969 / 0.964 / 0.955 | DecGreedy 0.971 / 0.961 / 0.954 / 0.945 | 0.04 / 0.63 / 1.10 / 2.03 | 0.43 / 0.80 / 0.98 / 1.00 | no |
| R-B v3.1 rho 1.6 | 8 / 16 / 24 / 32 | 0.847 / 0.908 / 0.932 / 0.942 | InformedEDFGreedy 0.839 / 0.893 / 0.912 / 0.913 | DecGreedy 0.790 / 0.837 / 0.866 / 0.875 | 0.73 / 1.44 / 2.01 / 2.91 | 4.94 / 5.63 / 4.53 / 3.81 | no |
| R-C v3.2e eta 0.05 | 8 / 16 / 24 / 32 | 0.687 / 0.705 / 0.714 / 0.714 | OpportunisticPaced(1.5, 2) 0.630 / 0.633 / 0.623 / 0.606 | DecOpportunisticPaced(1.5, 2) 0.524 / 0.548 / 0.542 / 0.504 | 5.71 [5.30, 6.13] / 7.17 [6.87, 7.46] / 9.11 [8.81, 9.41] / 10.88 [10.54, 11.22] | 10.58 / 8.53 / 8.14 / 10.12 | yes (all N) |

(All CIs of the information gaps exclude 0; R-A/R-B optimisation-gap CIs are within +-0.25 pp of the point values.)

Reading (plain):
1. Without an energy budget (R-A, R-B) the best informed heuristic stays within 0.04-2.9 pp of the bound at every N up to 32, although four times as many sensors share the same 8 carriers at N = 32. No room-for-learning flag.
2. With the tight energy budget (R-C) the optimisation gap grows with N, 5.7 -> 10.9 pp, and is flagged at every N (gap >= 5 pp, CI above 0). Whether this is room for a better policy or looseness of UB-H cannot be told from these numbers: UB-H ignores co-channel interference and uses the smallest possible offload energy, and the best heuristic's failures in R-C are almost all labelled "decode" (96-99.9%). That label also covers deliberate skips (power 0 -> no decoding), so the share mixes skips and real interference failures; this sweep does not separate them.
3. The information gap (centralised minus decentralised heuristic) is 4-6 pp in R-B and 8-11 pp in R-C at every N: sensors that see only their own task and the previous-slot UAV load lose much more than an informed scheduler loses to the bound. This is the part a CTDE learner with local actors could in principle recover (C2 will measure it at N = 8).

Limits: one budget level (eta = 0.05) and rho = 1.6; K = 2, M = 4; the decentralised heuristics are simple (no fallback UAV, constants not tuned); "decode" failures include skips; flags are necessary conditions only (spec 16.4).

## F-20 | 2026-11-30 | R-C failure split (spec 16.7): the flagged gap is not interference; the best heuristic's failures are deliberate skips

Source: `results/c1_rc_failures_2026-11-30/` (commit 91e2170, git_dirty false, 12 workers, 4.4 s; validation seeds 2000-2099; sha256 `summary.csv` 6b70c5549e43a768, `ratio.csv` b769d60fc7dc5016, `per_episode.csv` c0e92ac6f57785cd). Stop rule: every success count equals `results/c1_nsweep_2026-11-30/per_episode.csv` (passed). Two failed launches before (P-037, nothing written).

Failures per episode of the best centralised heuristic OpportunisticPaced(1.5, 2) (N H tasks per episode):

| N | successes | skip | interference | weak link | compute | energy | gap to UB-H (tasks) | r |
|---|---|---|---|---|---|---|---|---|
| 8 | 50.4 | 29.6 | 0.00 | 0 | 0.03 | 0.00 | 4.6 | 0.00 |
| 16 | 101.3 | 58.0 | 0.00 | 0 | 0.52 | 0.25 | 11.5 | 0.00 |
| 24 | 149.6 | 88.2 | 0.00 | 0 | 1.30 | 0.93 | 21.9 | 0.00 |
| 32 | 193.8 | 121.8 | 0.00 | 0 | 2.57 | 1.90 | 34.8 | 0.00 |

Other policies: interference failures at most 3.4 per episode (DecOpportunisticPaced, N = 32) and 2.0 (MyopicGreedy, N = 32); zero weak-link failures everywhere; DecOpportunisticPaced has 6.8-15.9 compute failures per episode (it cannot see the other sensors' load).

**Reading rule (registered): r = 0 at every N -> "the flagged gap is mostly not interference (skips/pacing choices leave room)".**

Reading (plain): every "decode" failure of the best heuristic in F-19 was a deliberate skip to save energy, not a transmission lost to co-channel interference. So UB-H's neglect of interference is not what makes the R-C gap; the gap sits in which tasks to serve with the scarce energy. Two other relaxations of UB-H remain possible sources of looseness and are not measured here: the offload energy floor (p_min exactly at the deadline-limited rate, while a real schedule needs slack for queueing) and the common release time 0. The gap is therefore room that a better energy-allocation policy could use, up to these two relaxations.

Limits: one budget (eta = 0.05), rho = 1.6; the interference test is "would the same transmission have met R_0 and T^0 <= D alone on its carrier"; skips include tasks the heuristic could not have served at all within its pacing rule.

## F-21 | 2026-12-01 | C2 compact DRL runs: learned methods reach the heuristics on v1.2 but stay far below them on env-v3.2e

Sources: runs `results/c2_runs_2026-12-01/` (12 runs, all 20 000 episodes with final.pt; 4 MADDPG runs trained to episode 13 000-13 500 on Kaggle at commit 1045bc2 and resumed locally, all other segments at commit 3f2dc53; training code identical between the two commits (TE-132); local segments are marked git_dirty only because of untracked files (slide/, docs/progress/, a tarball), no tracked file was modified). Evaluation `results/c2_drl_eval_2026-12-01/` (test seeds 5000-5099, run once; greedy; paired with the bound and the heuristics on the same seeds; stop rule not triggered; sha256 `summary.csv` 0377aacb27b8ec54, `comparisons.csv` 34a9ebdf1e8af0b1, `per_episode.csv` b10d46f624acc052). Learning-curve references `results/c2_curves_2026-12-01/curve_refs.csv` (validation seeds 2000-2019); figure `results/c2_drl_eval_2026-12-01/learning_curves.png` (script `plot_curves.py` next to it). Registration: spec 16.5.

Test-seed success (learned: mean over 3 training seeds, sample std):

| Regime | bound | best centralised | best decentralised | POS_MADDPG_NOMA | POS_MAPPO_NOMA | LocalComputing |
|---|---|---|---|---|---|---|
| lin-env-v1.2 | UB-0 0.9754 | GreedyLocalOrOffload 0.9746 | DecGreedy 0.9699 | 0.9674 +- 0.0041 | 0.9580 +- 0.0083 | 0.6271 |
| env-v3.2e (eta 0.05, rho 1.6) | UB-H 0.6919 | OpportunisticPaced(1.5, 2) 0.6326 | DecOpportunisticPaced(1.5, 2) 0.5367 | 0.3391 +- 0.0102 | 0.3678 +- 0.0010 | 0.0005 |

Paired differences, learned minus comparator (pp, 95% CI):
- v1.2: MADDPG vs best decentralised -0.25 [-0.43, -0.07], vs best centralised -0.72 [-0.88, -0.57], vs bound -0.80; MAPPO -1.19 [-1.40, -0.98], -1.67, -1.74.
- v3.2e: MADDPG vs best decentralised -19.8 [-20.6, -19.0], vs best centralised -29.4 [-29.9, -28.8], vs bound -35.3; MAPPO -16.9 [-17.9, -16.0], -26.5 [-27.1, -25.9], -32.4.

Learning curves (validation, 20 seeds): on v1.2 MADDPG is at 0.96-0.97 from the first evaluations and MAPPO rises from 0.81-0.88 to 0.95-0.97. On v3.2e both start at 0.10-0.20; MAPPO levels off at about 0.38 after 12 000 episodes; MADDPG is still rising slowly at 20 000 episodes (0.30 -> 0.345-0.356 over the last 10 000 episodes).

Reading (plain):
1. Where the bound leaves no room (v1.2), the learned methods land where the heuristics are, slightly below even the simplest decentralised rule (0.25-1.2 pp). Learning adds nothing there, as F-19 predicted.
2. Where the bound leaves room (env-v3.2e, F-19/F-20: the gap is in how the scarce energy is spent), the learned methods with Lin's settings (A-23, 20 000 episodes) do **not** use it: they reach 0.34-0.37, far below a two-parameter decentralised pacing rule (0.54) and the informed heuristic (0.63). They do learn something (LocalComputing 0.0005, DecGreedy 0.026), so the training works, but not the pacing behaviour.
3. So the room flagged by the bound is real room for a good energy-allocation policy, and standard MADDPG/MAPPO at this budget do not find it. This does not show that no learning method can (MADDPG had not converged at 20 000 episodes; no hyperparameter search was done, as registered).

Limits: N = 8 only; one budget (eta = 0.05) and rho = 1.6; 3 training seeds; A-23 settings and 20 000 episodes not tuned for env-v3.2e; mixed hardware for 4 of the 12 runs (Kaggle, then laptop), recorded per segment.

## F-22 | 2026-12-01 | D1 verification of PD-ES-MAPPO (1 training seed, default constants): +7.6 pp over MAPPO, still 7.6-8.1 pp below the decentralised heuristic

Sources: runs `results/d1_verify_2026-12-01/{es_fixed,es_adaptive,pd_es}_v3_2e_seed0` (20 000 episodes, training seed 0, commit 8906ac3 code; manifests git_dirty true only because the HUMAN deleted the tracked paper/ folder from the working tree) and the F-21 run `results/c2_runs_2026-12-01/mappo_v3_2e_seed0`. Evaluations with `scripts/c2_eval_drl.py` (greedy, paired with UB-H and the heuristics): calibration 1000-1099 `results/d1_verify_eval_cal_2026-12-01/` (sha256 summary 9a9390fac613e7cd, comparisons 77b681b1217c22fa) and validation 2000-2099 `results/d1_verify_eval_val_2026-12-01/` (summary bd8ddb817b7d99f4, comparisons fc990b30aaefe691). Stop rule not triggered. Registration: spec Section 17 (17.5 defaults eta_lambda 0.01, beta_deplete 0.5, delta 0.1).

| Method (1 training seed) | calibration success | validation success | validation diff vs DecOpportunisticPaced, pp [95% CI] | energy (mW, validation) |
|---|---|---|---|---|
| MAPPO (F-21 seed 0) | 0.367 | 0.371 | -15.2 [-16.2, -14.3] | 1.71 |
| ES-fixed (alpha = 1) | 0.379 | 0.387 | -13.7 [-14.7, -12.6] | 1.68 |
| ES-adaptive (learned alpha) | 0.409 | 0.408 | -11.6 [-12.4, -10.7] | 1.66 |
| PD-ES-MAPPO | 0.447 | 0.448 | -7.6 [-8.6, -6.7] | 1.53 |
| DecOpportunisticPaced(1.5, 2) | 0.527 | 0.524 | - | 1.42 |
| OpportunisticPaced(1.5, 2) (informed) | 0.630 | 0.630 | | 1.41 |
| UB-H | 0.688 | 0.687 | | |

Reading (plain): each component adds success in the registered order (shield +1.6, learned pacing +2.1, primal-dual +4.0 pp on validation; +7.6 pp in total over MAPPO), and the energy use moves toward the heuristic's (1.71 -> 1.53 mW vs 1.42). With the default constants and one seed, PD-ES-MAPPO is still clearly below the decentralised pacing heuristic (-7.6 pp, CI excludes 0), so H-D1 (>= +3.0 pp over that heuristic) is not met at this point. Calibration and validation agree within 1 pp.

Limits: one training seed; no tuning of eta_lambda, beta_deplete or of the heuristic's (m, k) yet (O-14); validation is also the future selection set.

## F-23 | 2026-12-01 | D2 and fresh test: PD-ES-MAPPO +10.0 pp over MAPPO, but -8.0 pp below the tuned decentralised heuristic; H-D1 not met

Registration: spec 17.6 (1f9a1e4), freeze 17.7 (e2f5745, tag `d2-frozen`). Tuning on validation 2000-2099: PD-ES grid `results/d2_pdes_selection_2026-12-01/` (16 configurations, 1 seed; selected eta_lambda = 0.003, beta_deplete = 0, 0.4675; whole grid 0.435-0.468); heuristic grid `results/d2_heuristic_grid_2026-12-01/` (selected DecOpportunisticPaced(2, 2), 0.5419; default (1.5, 2) 0.5238). Official runs: 3 training seeds per variant, 20 000 episodes (variant 1 = F-21 MAPPO runs; 6 new runs in `results/d2_official_2026-12-01/`). Validation check `results/d2_val_eval_2026-12-01/`. **Fresh test, opened once:** `results/d2_fresh_test_2026-12-01/` (seeds 6000-6099, commit e2f5745, sha256 summary f7abdce3e6ffbd12, comparisons 0419e1234a41b3cd, per_episode 077da60af6fec71e). Stop rule not triggered. Manifests record git_dirty true only because of the HUMAN's deletion of the tracked paper/ folder.

| Method (3 training seeds; mean +- std) | validation 2000-2099 | fresh test 6000-6099 | energy (mW, test) |
|---|---|---|---|
| (1) MAPPO | 0.372 +- 0.000 | 0.367 +- 0.003 | 1.70 |
| (2) ES-fixed (alpha = 1) | 0.389 +- 0.006 | 0.382 +- 0.005 | 1.66 |
| (3) ES-adaptive (learned alpha) | 0.406 +- 0.019 | 0.407 +- 0.020 | 1.67 |
| (4) PD-ES-MAPPO | 0.467 +- 0.003 | 0.467 +- 0.004 | 1.49 |
| DecOpportunisticPaced(2, 2) (tuned) | 0.542 | 0.548 | 1.44 |
| DecOpportunisticPaced(1.5, 2) (default) | 0.524 | 0.525 | 1.41 |
| OpportunisticPaced(1.5, 2) (informed) | 0.630 | 0.629 | 1.41 |
| UB-H | 0.687 | 0.686 | |

Fresh-test paired differences (pp, 95% CI): vs MAPPO (descriptive, computed from per_episode.csv after the run): ES-fixed +1.5 [0.5, 2.4], ES-adaptive +3.9 [3.2, 4.6], PD-ES +10.0 [9.1, 10.8]. vs the tuned decentralised heuristic (registered comparison): PD-ES -8.0 [-8.9, -7.2], ES-adaptive -14.1, ES-fixed -16.5, MAPPO -18.0. vs the informed heuristic: PD-ES -16.1; vs UB-H: PD-ES -21.9.

**H-D1 (PD-ES >= +3.0 pp over the tuned DecOpportunisticPaced on validation): not met** (validation -7.45 pp [-8.26, -6.63]); the fresh test confirms it (-8.0 pp).

Reading (plain): every component of PD-ES-MAPPO helps, and together they lift MAPPO by 10 pp with the same observation and no communication, with energy use moving toward the heuristic's. Validation and fresh test agree within 0.7 pp for every method (no overfitting to the selection set). But a two-parameter pacing rule using the same local information still does 8 pp better, and the informed heuristic 16 pp better. Tuning the primal-dual constants barely matters (whole grid within 3.3 pp). The remaining gap is therefore not a matter of these constants; the learner does not reach the pacing behaviour the rule encodes.

Limits: N = 8, one budget (eta = 0.05), rho = 1.6; 20 000 episodes and the A-23 PPO settings for all learners; one seed for the grid; selection on validation.

## F-24 | 2026-12-01 | env-v3.3 E1 non-learning check: gate passed (nominal gap 12.4 pp); energy, not CPU, binds; Emergency protection trades against weighted success

Source: `results/e1_gate_2026-12-01/` (commit 49bfdda, git_dirty_tracked false, 4 workers, 19 s; calibration seeds 1000-1099 only; `configs/lin2025_v3_3.yaml`, N = 8, POS, SIC; sha256 `per_episode.csv` aa2e11bf5ac29c42, `summary.csv` c6eda66f43eea192, `gate.json` 7c43dd927d14341b, `manifest.json` fc2a2ca8d3d7b3c2). Rules and the policy set were written before the run (spec 18.4, 18.7). Modes: nominal and the OOD scenarios O1-O3 on calibration seeds (HUMAN amendment, descriptive). No learned method, no LLM (llm_client none).

1. **Stop rule not triggered:** no policy (including RandomDirected with random valid directives and random alpha through PrioShield) exceeded UB-H-prio in any of the 400 episodes; every UB-H-prio MILP solved to optimality.
2. **Gate (nominal, registered): passed.** WS UB-H-prio 0.718; best heuristic OpportunisticPacedPrio(1.5, 2, s = 1, class order) 0.594; gap **+12.4 pp, 95% CI [11.8, 12.9]** (>= 5.0 pp, CI low > 0).
3. OOD gaps (descriptive): emergency_surge 12.4 pp [12.0, 12.9] (UB 0.681, best 0.556); cpu_drop 12.3 pp [11.7, 12.8] (0.708, 0.585); load_concentration 12.1 pp [11.6, 12.6] (0.682, 0.561). The best policy is the same centralised heuristic in every mode.
4. **Information gap** (best centralised minus best decentralised, DecOpportunisticPaced(2, 2)): 8.7 pp nominal; 10.2 / 12.3 / 8.2 pp under O1 / O2 / O3.
5. **eps_E = 0.65** by the registered rule (nominal Emergency miss rate of the best informed heuristic 0.639, rounded up to 0.05). Emergency tasks (deadline 5-15 ms) are hard: the WS-best heuristic serves 36.1% of them.
6. **Trade-off visible in the non-learning set (nominal):** OpportunisticPacedPrio with s = 1 / 1.5 / 3: WS 0.594 / 0.572 / 0.341, Emergency success 0.361 / 0.537 / 0.549, Normal success 0.757 / 0.463 / 0.081. Stronger per-class pacing protects Emergency at a large cost in weighted success; under OOD windows it raises Emergency success inside the window (e.g. cpu_drop 0.324 -> 0.481 at s = 1.5). The decentralised DecOpportunisticPacedPrio shows the same pattern (s = 2: Emergency 0.452 vs 0.283, WS 0.385 vs 0.508).
7. **The admission order does not matter:** OpportunisticPacedPrio with EDF and class-first order gave identical per-episode WS for every s and every mode. Reading (not tested further): under E-4 at eta = 0.05 the binding resource is sensor energy, and the UAV CPU rarely has two candidates competing for the same window, so a class-first UAV scheduler (directive lever `class_first`) is expected to have little effect; the alpha caps per class are the lever that matters.

Limitations. The gap is an upper-bound gap (UB-H-prio relaxes interference and uses the cheapest possible offload energy); F-20 showed that in the energy regime such a gap is mostly skips, so it is a necessary, not a sufficient, condition for room. The OOD numbers on calibration seeds are descriptive and were seen before the E2 grids are written (spec 18.7 risk). eps_E = 0.65 is a weak constraint; it follows the rule registered before the run.

## F-25 | 2026-12-01 | E2 (env-v3.3): fast loop trained; under eps_E = 0.50 no method is feasible on validation; slow-loop levers barely move Emergency success; real-LLM smoke test hits HTTP errors

Sources (all commit f2e2de3, git_dirty_tracked false; config `configs/lin2025_v3_3.yaml`; registration spec 18.8, committed b0b5104 before any run). Training: `results/e2_runs_2026-12-01/` (launcher copy, 6 runs, 20 000 episodes, laptop, 13-15 min each; mappo seed 2 was stopped once by the RAM guard and resumed from its checkpoint; final.pt sha256 (16 hex): fast_loop seed0 6954b01f6277ccbd, seed1 a472fdf28f4db679, seed2 5f0a4fec17dcefe4; mappo seed0 c0b3d406f48d7375, seed1 b702fd7212500668, seed2 dfe7e1d4fe32d724; full hashes in final_sha256.txt). Tuning folders `results/e2_{baseline_val,heuristic_grid,pd_grid,rule_grid}_2026-12-01/` (sha256: baseline per_episode f5797b75e9d27aaf, thresholds 773fb2e2fb6a4dec; heuristic grid 636ef119e417f80b; pd grid 2dddab49bb477932; rule grid 27f112567755c884). Validation 2000-2099, nominal only, greedy; arbiters averaged over the 3 fast-loop checkpoints.

1. **Variants 1 and 2 on validation (no slow loop):** fast loop WS 0.433 (seeds 0.420 / 0.438 / 0.442), Emergency success 0.151, Important 0.702, Normal 0.433; MAPPO WS 0.396 (0.398 / 0.386 / 0.404), Emergency 0.252, Important 0.453, Normal 0.493. Zero G-E4 violations. The fast loop gains WS by serving Important tasks and **serves fewer Emergency tasks than plain MAPPO**.
2. **Trigger thresholds (0.95 quantile, per checkpoint):** tau_u = 0.362 / 0.278 / 0.212; **tau_m = 1.0 for all three** (more than 5% of slots lose every Emergency task), so the miss trigger (m_t > tau_m) can never fire; only the uncertainty trigger is active.
3. **DecOpportunisticPacedPrio grid (12):** no configuration reaches miss_E <= 0.50 (lowest 0.504 at k = 3, s = 3). By the registered fallback the selected one is (m 2, k 3, s 3): WS 0.359, Emergency 0.496. The highest-WS configuration was (2, 3, 1.25): WS 0.517, Emergency 0.383.
4. **PD arbiter grid (12):** Emergency success rises only from 0.195 to 0.238 while WS falls from 0.349 to 0.085 as eta_E grows (lambda_E grows every cycle because the miss rate stays near 0.8 > 0.5). No configuration is feasible; the registered fallback selects eta_E = 30, lambda_0 = 0: **WS 0.085, miss_E 0.762**. Even the mildest PD setting (WS 0.349) is below the fast loop alone (0.433).
5. **Rule arbiter grid (12):** the trigger fires 0.25 times per cycle and a directive is active in 3.9% of slots; all 12 configurations lie within WS 0.425-0.433 and Emergency success 0.150-0.152 (reserving one subcarrier changes nothing). Selected by the fallback (lowest miss): a_I 1.5, a_N 0.25, r 0: WS 0.425, miss_E 0.848. Zero violations in every PD and rule run.
6. **Real-LLM smoke test** (`results/e2_llm_smoke_2026-12-01/`, calibration 1000-1004, fast-loop seed 0, prompt P2, one forced call per slot, 50 calls; sha256 calls.csv 05764069a98bf17e, smoke.json bef982385324297d): served model id (from the API response) `qwen/qwen3.8-27b`; 24 answered calls, all valid JSON accepted by the schema (20 slots ran an LLM directive); **26 calls failed with HTTPError** (calls 18-49, mostly within 0.25-0.7 s; status code not logged in this run, cause unknown; the pattern suggests rate limiting); every failure fell back to the rule directive; zero violations. Latency of all calls: median 0.52 s, p90 2.07 s, max 3.84 s. Two answered calls took 3.42 s and 3.84 s, longer than the 2.5 s limit (the `requests` timeout bounds each socket wait, not the total); the runtime treated them as timeouts (L = 4 > 2 slots) and used the rule fallback. Tokens per answered call: 485 prompt + 62 completion = 547.

Reading (plain). With eps_E = 0.50 no learned or non-learning decentralised method is feasible, so the registered selection falls back to "lowest miss", which for PD picks a degenerate setting. The slow-loop levers (alpha caps for I/N, one reserved carrier) cannot raise Emergency success much because the fast loop rarely attempts Emergency tasks successfully: saving energy for later Emergency tasks does not help when those tasks fail anyway (deadlines 5-15 ms). Under these numbers H-E1/H-E2 are unlikely to be met; the fresh test has not been opened.

## F-26 | 2026-12-02 | E3 fresh test (env-v3.3, 7000-7099): H-E1 and H-E2 not met; the slow loop never changes Emergency outcomes in OOD windows; G-E4 holds; the real LLM was rate-limited (95% of network calls HTTP 429)

Sources: `results/e3_test_2026-12-01_run2/` (`scripts/e3_test.py --final-test`, commit 3934586 = tag e3-frozen, git_dirty_tracked false, frozen.json sha256 3a7e3b1efd1c7400, started 2026-12-01 17:24 UTC, finished 18:56 UTC, 2 workers, llm_client real, served model `qwen/qwen3.8-27b`; sha256 (16 hex): per_episode 6f571c2564597942, summary c6e467a9ab4c8fa3, hypotheses 17acc74792939078, llm_calls 01b0477a32bd141c, manifest 3934abc3aa5fccc8). Descriptive paired differences not in the script: `results/e3_posthoc_2026-12-02/` (posthoc.py, posthoc.txt; no new episodes). Protocol spec 18.9; selections frozen in 18.10. Learned methods: per-episode mean over the 3 checkpoints; 95% CIs are percentile bootstrap over the 100 episodes (paired, 10 000 resamples, seed 0).

**Disclosure.** This is the second opening of 7000-7099. The first run of the identical frozen command (output `results/e3_test_2026-12-01/`) was killed by the harness memory guard during the LLM phase before any result file was written; no test number from it exists or was seen (P-044, TE-148). The rerun differs only in the output folder (TE-149).

1. **Nominal WS [95% CI] and Emergency success:** UB-H-prio 0.712 [0.705, 0.720]; centralised OppPaced(1.5, 2) 0.586 [0.578, 0.595] (E 0.343); DecOppPaced(2, 2) 0.505 [0.495, 0.514] (E 0.273); DecOppPacedPrio(2, 3, 2) 0.458 [0.448, 0.468] (E 0.433); centralised OppPacedPrio(1.5, 2, 2, EDF) 0.453 [0.445, 0.461] (E 0.521); v1 MAPPO 0.382 [0.372, 0.391] (E 0.222); v2 fast loop 0.428 [0.419, 0.437] (E 0.146); v3 PD 0.332 [0.316, 0.348] (E 0.185); v4 periodic LLM 0.403 [0.394, 0.413] (E 0.156); v5 triggered rule 0.421 [0.412, 0.430] (E 0.147); v6 triggered LLM 0.426 [0.417, 0.436] (E 0.147); v6 under S5 0.427 [0.418, 0.437] (E 0.147). Per-class (I, N) success and their CIs for every mode are in summary.csv.
2. **OOD WS (O1 surge / O2 CPU drop / O3 load concentration):** v2 0.370 / 0.411 / 0.397; v5 0.363 / 0.404 / 0.390; v6 0.369 / 0.409 / 0.396; v4 0.350 / 0.382 / 0.370; v1 0.329 / 0.362 / 0.350; DecOppPacedPrio 0.400 / 0.420 / 0.431; centralised OppPaced 0.550 / 0.532 / 0.558. **Emergency success in the OOD window slots:** v2, v5 and v6 identical in every mode (0.130 / 0.087 / 0.074); centralised OppPacedPrio 0.420 / 0.423 / 0.358; DecOppPacedPrio 0.290 / 0.233 / 0.316.
3. **H-E1 (v5 - v2): not met.** Window Emergency success difference 0.000 [0.000, 0.000] over 300 pooled OOD pairs (every episode identical); WS difference -0.75 pp [-0.87, -0.64].
4. **H-E2 (v6 - v5): not met.** Window Emergency difference 0.000 [0.000, 0.000]; nominal WS +0.52 pp [+0.38, +0.68] (non-inferiority holds); OOD WS v6 - v2 -0.18 pp [-0.25, -0.12] (< 0, fails the O-17 condition).
5. **H-E3 (reported):** v6 - DecOppPacedPrio WS -3.14 pp [-4.12, -2.17] nominal and -2.59 pp [-3.13, -2.05] pooled OOD. Further nominal paired WS: v2 - v1 +4.65 pp [+3.83, +5.47]; v5 - v2 -0.68 pp [-0.91, -0.49]; v4 - v2 -2.46 pp [-2.89, -2.05]; v3 - v2 -9.60 pp [-11.08, -8.17].
6. **G-E4: met.** Zero violations in every run, including S5 (69 calls, 27 fallbacks). No method exceeds UB-H-prio on any episode.
7. **Slow-loop activity:** triggers per cycle 0.23 (nominal) to 0.32 (O3) for v5/v6; directive active in 3.1-4.8% of slots for v5, 0.8-2.2% for v6, 40-43% for v4 (one call per cycle, TTL = whole cycle), 100% for v3.
8. **Real LLM:** 1 524 logged calls (v4 1 200, v6 324), of which 165 were answered from the disk cache (identical t = 0 summaries across the 3 checkpoints). Of 1 359 network attempts **68 succeeded and 1 291 failed with HTTP 429 after both retries** (after about 47 initial successes, one request was admitted about every 250 s). Fallback rate: v4 81% (972/1 200), v6 98.5% (319/324). Latency of answered calls: median 0.50 s, p90 0.70 s (summary.csv latency columns include the failed calls). Tokens of answered calls: v4 132 503 (about 580 per call), v6 2 984.

Reading (plain). The registered hypotheses fail for a structural reason, not a statistical one: the slow-loop levers (caps on Important/Normal offloading, subcarrier reservation; r = 0 was selected) leave the Emergency outcomes inside OOD windows exactly unchanged, so no arbiter (rule or LLM) can raise them, and every directive slightly lowers WS. The LLM arm is in addition not a test of the LLM's judgement: about 98% of variant-6 decisions were the rule fallback because the endpoint rate-limited the requests (P-045). The informed priority heuristics protect Emergency tasks far better (window E 0.36-0.42 centralised, 0.23-0.32 decentralised) than any learned variant (<= 0.15), and the WS-optimised centralised heuristic remains far above every learned method. The learned fast loop beats plain MAPPO on WS (+4.7 pp) but serves fewer Emergency tasks.

## F-27 | 2026-12-02 | F1 sensitivity sweep on env-v3.3, N x eta (non-learning): optimisation gap 8.3-19.5 pp in all 18 (cell, seed set) rows; information gap 1.8-16.1 pp; stop rule not triggered; control cell equals F-24

Source: `results/f1_sweep_2026-12-02_val/` (validation seeds 2000-2099) and `results/f1_sweep_2026-12-02_cal/` (calibration seeds 1000-1099), both from `scripts/f1_sweep.py` (script sha256 ca9c47c4e44f90a8...), commit 63c476c (git_dirty_tracked false in both manifests), config `configs/lin2025_v3_3.yaml` (sha256 5c0b4da3e52939d4...), 2 workers, nominal mode only, llm_client none, bootstrap 10 000 resamples with RNG seed 0, MILP time limit 120 s. Wall time: val 301 s (manifest runtime 299.7 s), cal 285 s; both exit code 0. sha256 (16 hex): val gaps.csv df995841d974961e, manifest.json 3e9474093cca8d0e, per_episode.csv 374db7f64e21b852, solver_flags.csv 8d7a3771524ce1f3, summary.csv 7a24d8c46d4ca994; cal gaps.csv 324a8e32db4d5bfc, manifest.json 34de98409a5d1ad0, per_episode.csv 8d98cd12655e4507, solver_flags.csv 8d7a3771524ce1f3, summary.csv 867e51b21aafee16. Registration: spec 19.2 (committed before this run). Per-cell environment overrides: n_sensors = N, uav_compute_hz = 3.0379e9 * N / 8, sensor_energy_budget_j = eta * 0.195574 (values in manifest.json). Rounding in the tables below: WS and success as fractions to 3 decimals, gaps in percentage points to 1 decimal; full precision is in the CSVs.

Facts:
1. **Stop rule not triggered** in either seed set (manifest stop_rule_triggered false). solver_flags.csv has a header and no rows in both folders: every UB-H-prio MILP solved to optimality (within the 120 s limit).
2. **Room flag (optimisation gap >= 5.0 pp and CI low > 0) is True in all 9 cells on both seed sets.** Optimisation gap, validation: from 8.97 pp (N 8, eta 0.07) to 19.53 pp (N 24, eta 0.05); calibration: from 8.31 pp (N 8, eta 0.07) to 19.42 pp (N 24, eta 0.05). Smallest CI low bound: 8.38 pp (val), 7.72 pp (cal).
3. **Information gap** (best centralised minus best decentralised): validation 1.98 pp (N 24, eta 0.03) to 16.06 pp (N 8, eta 0.07); calibration 1.83 pp (N 24, eta 0.03) to 15.47 pp (N 8, eta 0.07). In every cell the best centralised policy is OppPaced(1.5,2). The best decentralised policy is DecOppPaced(2,2) except at (N 24, eta 0.03) on both seed sets and (N 16, eta 0.03) on calibration, where it is DecOppPacedPrio(2,3,2).
4. **Control (see last table):** at (N 8, eta 0.05) on calibration seeds, WS and Emergency success of OppPaced(1.5,2), OppPacedPrio(1.5,2,2,EDF), DecOppPaced(2,2) and LocalComputing equal the F-24 values exactly (absolute difference 0 in all printed digits). UB-H-prio differs by 1.1e-16 (floating-point, last digit). DecOppPacedPrio(2,3,2) is not in F-24 (F-24 ran k = 2 only), so it has no control value.
5. LocalComputing WS is at most 0.011 in every cell and seed set (summary.csv).

Tables.

### Validation seeds 2000-2099 (reference)

Gap table (WS as fraction, 3 decimals; gaps in pp, 1 decimal; CI = 95% paired percentile bootstrap)

| N | eta | UB-H-prio WS | best centralised (WS) | best decentralised (WS) | optimisation gap pp [95% CI] | information gap pp [95% CI] | room flag |
|---|---|---|---|---|---|---|---|
| 8 | 0.03 | 0.518 | OppPaced(1.5,2) (0.379) | DecOppPaced(2,2) (0.344) | 13.8 [13.3, 14.3] | 3.5 [3.0, 4.0] | True |
| 8 | 0.05 | 0.725 | OppPaced(1.5,2) (0.599) | DecOppPaced(2,2) (0.509) | 12.6 [12.0, 13.1] | 9.0 [8.2, 9.8] | True |
| 8 | 0.07 | 0.846 | OppPaced(1.5,2) (0.756) | DecOppPaced(2,2) (0.595) | 9.0 [8.4, 9.6] | 16.1 [15.1, 17.0] | True |
| 16 | 0.03 | 0.554 | OppPaced(1.5,2) (0.393) | DecOppPaced(2,2) (0.356) | 16.1 [15.7, 16.4] | 3.7 [3.3, 4.1] | True |
| 16 | 0.05 | 0.783 | OppPaced(1.5,2) (0.608) | DecOppPaced(2,2) (0.532) | 17.5 [17.0, 17.9] | 7.6 [7.0, 8.2] | True |
| 16 | 0.07 | 0.924 | OppPaced(1.5,2) (0.781) | DecOppPaced(2,2) (0.625) | 14.3 [13.9, 14.8] | 15.5 [14.5, 16.5] | True |
| 24 | 0.03 | 0.566 | OppPaced(1.5,2) (0.394) | DecOppPacedPrio(2,3,2) (0.374) | 17.2 [16.9, 17.5] | 2.0 [1.5, 2.5] | True |
| 24 | 0.05 | 0.799 | OppPaced(1.5,2) (0.603) | DecOppPaced(2,2) (0.536) | 19.5 [19.2, 19.9] | 6.7 [6.0, 7.5] | True |
| 24 | 0.07 | 0.943 | OppPaced(1.5,2) (0.766) | DecOppPaced(2,2) (0.619) | 17.7 [17.3, 18.2] | 14.7 [13.7, 15.7] | True |

Per policy: WS / Emergency success (3 decimals; UB-H-prio has no per-class success)

| N | eta | UB-H-prio | OppPaced(1.5,2) | OppPacedPrio(1.5,2,2,EDF) | DecOppPaced(2,2) | DecOppPacedPrio(2,3,2) | LocalComputing |
|---|---|---|---|---|---|---|---|
| 8 | 0.03 | 0.518 | 0.379 / 0.222 | 0.290 / 0.422 | 0.344 / 0.180 | 0.324 / 0.435 | 0.000 / 0.000 |
| 8 | 0.05 | 0.725 | 0.599 / 0.393 | 0.465 / 0.573 | 0.509 / 0.301 | 0.460 / 0.475 | 0.001 / 0.001 |
| 8 | 0.07 | 0.846 | 0.756 / 0.532 | 0.591 / 0.613 | 0.595 / 0.381 | 0.548 / 0.468 | 0.009 / 0.003 |
| 16 | 0.03 | 0.554 | 0.393 / 0.282 | 0.333 / 0.556 | 0.356 / 0.231 | 0.354 / 0.552 | 0.000 / 0.000 |
| 16 | 0.05 | 0.783 | 0.608 / 0.462 | 0.528 / 0.764 | 0.532 / 0.375 | 0.510 / 0.625 | 0.001 / 0.000 |
| 16 | 0.07 | 0.924 | 0.781 / 0.656 | 0.668 / 0.819 | 0.625 / 0.459 | 0.609 / 0.611 | 0.009 / 0.003 |
| 24 | 0.03 | 0.566 | 0.394 / 0.295 | 0.346 / 0.603 | 0.358 / 0.244 | 0.374 / 0.623 | 0.000 / 0.000 |
| 24 | 0.05 | 0.799 | 0.603 / 0.480 | 0.548 / 0.833 | 0.536 / 0.392 | 0.524 / 0.672 | 0.001 / 0.000 |
| 24 | 0.07 | 0.943 | 0.766 / 0.657 | 0.685 / 0.872 | 0.619 / 0.460 | 0.617 / 0.638 | 0.008 / 0.003 |

### Calibration seeds 1000-1099 (descriptive)

Gap table (WS as fraction, 3 decimals; gaps in pp, 1 decimal; CI = 95% paired percentile bootstrap)

| N | eta | UB-H-prio WS | best centralised (WS) | best decentralised (WS) | optimisation gap pp [95% CI] | information gap pp [95% CI] | room flag |
|---|---|---|---|---|---|---|---|
| 8 | 0.03 | 0.515 | OppPaced(1.5,2) (0.377) | DecOppPaced(2,2) (0.344) | 13.8 [13.4, 14.3] | 3.3 [2.8, 3.8] | True |
| 8 | 0.05 | 0.718 | OppPaced(1.5,2) (0.594) | DecOppPaced(2,2) (0.508) | 12.4 [11.8, 12.9] | 8.7 [7.8, 9.5] | True |
| 8 | 0.07 | 0.830 | OppPaced(1.5,2) (0.747) | DecOppPaced(2,2) (0.593) | 8.3 [7.7, 8.9] | 15.5 [14.6, 16.4] | True |
| 16 | 0.03 | 0.562 | OppPaced(1.5,2) (0.399) | DecOppPacedPrio(2,3,2) (0.372) | 16.3 [15.9, 16.7] | 2.7 [2.1, 3.4] | True |
| 16 | 0.05 | 0.790 | OppPaced(1.5,2) (0.616) | DecOppPaced(2,2) (0.541) | 17.4 [17.0, 17.8] | 7.5 [6.9, 8.2] | True |
| 16 | 0.07 | 0.929 | OppPaced(1.5,2) (0.789) | DecOppPaced(2,2) (0.644) | 14.0 [13.4, 14.6] | 14.6 [13.5, 15.5] | True |
| 24 | 0.03 | 0.567 | OppPaced(1.5,2) (0.396) | DecOppPacedPrio(2,3,2) (0.378) | 17.1 [16.9, 17.4] | 1.8 [1.3, 2.4] | True |
| 24 | 0.05 | 0.802 | OppPaced(1.5,2) (0.608) | DecOppPaced(2,2) (0.529) | 19.4 [19.1, 19.8] | 7.9 [7.2, 8.5] | True |
| 24 | 0.07 | 0.945 | OppPaced(1.5,2) (0.765) | DecOppPaced(2,2) (0.615) | 18.0 [17.5, 18.5] | 15.0 [14.0, 16.0] | True |

Per policy: WS / Emergency success (3 decimals; UB-H-prio has no per-class success)

| N | eta | UB-H-prio | OppPaced(1.5,2) | OppPacedPrio(1.5,2,2,EDF) | DecOppPaced(2,2) | DecOppPacedPrio(2,3,2) | LocalComputing |
|---|---|---|---|---|---|---|---|
| 8 | 0.03 | 0.515 | 0.377 / 0.225 | 0.285 / 0.405 | 0.344 / 0.176 | 0.325 / 0.419 | 0.000 / 0.000 |
| 8 | 0.05 | 0.718 | 0.594 / 0.361 | 0.456 / 0.548 | 0.508 / 0.283 | 0.473 / 0.469 | 0.000 / 0.000 |
| 8 | 0.07 | 0.830 | 0.747 / 0.513 | 0.582 / 0.578 | 0.593 / 0.373 | 0.549 / 0.455 | 0.010 / 0.006 |
| 16 | 0.03 | 0.562 | 0.399 / 0.284 | 0.337 / 0.557 | 0.364 / 0.237 | 0.372 / 0.591 | 0.000 / 0.000 |
| 16 | 0.05 | 0.790 | 0.616 / 0.465 | 0.540 / 0.781 | 0.541 / 0.376 | 0.524 / 0.643 | 0.001 / 0.001 |
| 16 | 0.07 | 0.929 | 0.789 / 0.656 | 0.677 / 0.831 | 0.644 / 0.478 | 0.625 / 0.631 | 0.011 / 0.004 |
| 24 | 0.03 | 0.567 | 0.396 / 0.297 | 0.345 / 0.587 | 0.362 / 0.250 | 0.378 / 0.620 | 0.000 / 0.000 |
| 24 | 0.05 | 0.802 | 0.608 / 0.480 | 0.550 / 0.820 | 0.529 / 0.382 | 0.520 / 0.661 | 0.001 / 0.001 |
| 24 | 0.07 | 0.945 | 0.765 / 0.649 | 0.687 / 0.864 | 0.615 / 0.447 | 0.615 / 0.629 | 0.010 / 0.004 |

### Control: (N 8, eta 0.05), calibration seeds vs F-24 (`results/e1_gate_2026-12-01/summary.csv`, gate.json)

| policy | F1 sweep WS | F-24 WS | abs diff | sweep E | F-24 E | abs diff |
|---|---|---|---|---|---|---|
| OppPaced(1.5,2) | 0.5943810006367068 | 0.5943810006367068 | 0.00e+00 | 0.36111168953165856 | 0.36111168953165856 | 0.00e+00 |
| OppPacedPrio(1.5,2,2,EDF) | 0.4556852129232494 | 0.4556852129232494 | 0.00e+00 | 0.5483076715252412 | 0.5483076715252412 | 0.00e+00 |
| DecOppPaced(2,2) | 0.5075447727724123 | 0.5075447727724123 | 0.00e+00 | 0.28290172203957037 | 0.28290172203957037 | 0.00e+00 |
| LocalComputing | 0.00023018203170874926 | 0.00023018203170874926 | 0.00e+00 | 0.0 | 0.0 | 0.00e+00 |
| UB-H-prio | 0.7180705058347027 | 0.7180705058347026 (gate.json) | 1.11e-16 | - | - | - |

Reading (plain, no more than the numbers show). In all nine cells both seed sets show an optimisation gap above 5 pp with a CI that excludes 0, so the necessary condition of spec 19.2 holds everywhere in this grid, not only at the env-v3.3 cell. The optimisation gap is largest at eta 0.05 for N 16 and N 24 and shrinks as eta grows at N 8. The information gap grows with eta in every N. Between the two seed sets the largest per-cell difference is 0.66 pp for the optimisation gap and 1.11 pp for the information gap; the calibration run is descriptive.

Limitations. (1) The optimisation gap is against the UB-H-prio relaxation (interference ignored, cheapest possible offload energy); F-20 showed that such a gap can mostly be skipped tasks, so a True room flag is a necessary condition for learning headroom, not evidence that a learned method can close it. (2) The policies' constants are frozen from the E3 and F-24 selections and were not re-tuned per cell; a cell where a different constant would be better is not detected. (3) UAV CPU is scaled with N so that rho = 1.6 in expectation (spec 19.2); other scalings are not tested. (4) Nominal mode only; no OOD scenario, no learned method, no LLM. (5) 100 episodes per (cell, seed set); the CIs are over episodes of one environment seed set. (6) Per spec 19.2, F1 does not select an operating point; the (N, eta) cells for F2 are a HUMAN decision.

## F-28 | 2026-12-02 | F2 recurrent fast loop (GRU) passes G-F2.1-G-F2.3 on validation: WS 0.4546 vs MLP-50k control 0.4519 (+0.26 pp, 95% CI [-0.19, +0.72]); not worse, no evidence of better

Source: training `results/f2_runs_2026-12-02/` (6 runs, 50 000 episodes each, commit 4f74518, `configs/lin2025_v3_3.yaml`, `configs/train_f2.yaml`, local CPU, final.pt only per A-59; final.pt sha256[:16] gru s0 a734d9a71f62a9ae, s1 6201f918f60280b1, s2 7351a47dc013c2fc, mlp50k s0 e42e20009e13d4ce, s1 209351127ee07770, s2 b3410508f2dbb995). Evaluation `results/f2_eval_2026-12-02/` (eval_run.py sha256 dde52868cdf29cf9..., aggregate.py 789c559c12a3448b..., gates.json d6a5dbcc37e8a8a6...), validation seeds 2000-2099 only, llm_client none, protocol identical to F-25 (run_episodes, SlowLoop("none"), default directive, greedy). Bootstrap: paired percentile over the 100 episodes, 10 000 resamples, RNG seed 0. Registration: spec 19.4b (gates G-F2.1-G-F2.4, A-56..A-59), committed before training. Independent review in `results/f2_eval_2026-12-02/review/`.

Facts:
1. **G-F2.1 pass:** T2 passes on all 6 runs (no NaN/inf; best-minus-last validation success at most 2.81 pp). T1 Delta (reported): GRU -1.73, -0.23, +0.85 pp; MLP-50k +0.38, -0.52, +0.04 pp.
2. **G-F2.2 pass:** 0 G-E4 violations on 1 000 validation slots per run, with the default directive and with one random valid directive per slot, in all 6 runs.
3. **G-F2.3 pass:**

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| WS GRU | 0.4644 | 0.4492 | 0.4500 | 0.4546 |
| WS MLP-50k | 0.4554 | 0.4414 | 0.4590 | 0.4519 |
| diff (pp) | +0.90 | +0.79 | -0.90 | +0.26 [95% CI -0.19, +0.72] |

   Threshold: mean diff >= -1.0 pp. Descriptive: WS(GRU) - F-25 (0.43329) = +2.13 pp; WS(MLP-50k) - F-25 = +1.86 pp.
4. Mean class success over 3 seeds (GRU / MLP-50k), descriptive: Emergency 0.217 / 0.212, Important 0.689 / 0.633, Normal 0.445 / 0.513.
5. **G-F2.4 (diagnostic):** on every checkpoint all trigger components are active and no trigger is degenerate. GRU tau_u 0.140 / 0.161 / 0.150 (u fire rate 0.050), tau_k = 9, union fire rate 0.25-0.28 without cool-down (MLP-50k: 0.25-0.29). Computed with the m4.py functions; the 19.6b (j) report script and thresholds.json do not exist yet.
6. **F2 outcome: pass** (G-F2.1, G-F2.2, G-F2.3 hold on the 3-seed mean).

Limitations: the sign of the GRU-MLP difference changes across training seeds, and the CI resamples episodes of one deterministic evaluation, not training seeds, so it understates uncertainty; the result supports "not worse than the MLP", not "better". The GRU has about 24x more actor parameters than the MLP (capacity confound, 19.4b). The gain over F-25 is mostly the larger training budget (50 000 vs 20 000 episodes), as the matched control shows. Validation only; no test-seed result.

## F-30 | 2026-12-02 | 19.7b re-selection on validation with the GRU fast loop: heuristic unchanged (m 2, k 3, s 2); rule a_I 1.5, a_N 1.0, r 0 (+0.82 pp Emergency, -0.30 pp WS vs A0); no PD configuration qualifies

(F-29 is reserved for the M4 test result, spec 19.7.)

Source: `results/f3_reselect_2026-12-02/{heuristic,pd,rule}/` from `scripts/f3_reselect.py` at commit 4068245 (git_dirty_tracked false, full_validation true, llm_client none), validation seeds 2000-2099 nominal, GRU checkpoints `results/f2_runs_2026-12-02/fast_loop_gru_seed{0,1,2}/final.pt`, rule trigger thresholds `results/m4_thresholds_2026-12-02_frozen/thresholds.json` (sha256 1ad7b4e4...). WS_fast 0.4545702 (F-28), threshold 0.4445702. Paired percentile bootstrap vs A0 (per-episode mean over the 3 checkpoints), 10 000 resamples, RNG seed 0, same resample indices for WS and Emergency success. sha256[:16]: selection_heuristic.json 1592a746c875e99e, selection_pd.json 5c3ac1a072ab1628, selection_rule.json 7bba319247641cde. Registration: spec 19.7b, A-60..A-63 (commit 69186f2), before any run. Every number was recomputed by a separate checker agent from per_episode.csv (max abs diff 0.0).

Facts:
1. **DecOpportunisticPacedPrio:** the 12 results equal the stored E2 grid exactly (determinism control, max abs diff 0.0). Qualifying configurations 0, 1, 2, 6, 7, 8, 9, 10; selected config 10 (m 2, k 3, s 2): WS 0.4600, Emergency 0.4754, unchanged from 18.10 as expected. Paired vs A0: WS +0.55 pp [-0.20, +1.26], Emergency +25.8 pp [+23.8, +27.9].
2. **Rule arbiter (as arm A1: GRU + hybrid trigger, continuous run per (configuration, checkpoint)):** qualifying configurations 0, 1, 6, 7; selected config 6 (a_I 1.5, a_N 1.0, r 0, a_E 2.5, ttl 3): WS 0.4516, Emergency 0.2253. Paired vs A0: WS -0.30 pp [-0.50, -0.11], Emergency +0.82 pp [+0.53, +1.15]. Triggers per cycle 1.31, directive slots per cycle 3.92. Violations and reserved-carrier violations 0 in all 12 configurations (G-E4 pipeline check).
3. **PD arbiter (reference only, E2 form with the GRU):** no configuration reaches the WS threshold (best WS 0.3846); by the fallback rule the selected configuration is config 0 (eta_E 0.1, lambda_0 0), WS 0.3846, Emergency 0.2448; paired vs A0: WS -7.00 pp [-8.16, -5.86], Emergency +2.77 pp [+2.03, +3.60]. Violations 0. Same ordering as the E2 PD grid (WS falls as eta_E rises).
4. Carry-over across episodes (by design, 19.6b (a)/(i)): in 6 of the 300 episode-runs of the selected rule, a directive fired in slot 9 or slot 8 of the previous episode stays active for 1-2 slots of the next episode, so those episodes have directive slots without a trigger of their own (checked by replaying the runs slot by slot; per-episode values identical to the stored file).

Limitations: nominal validation only; the effect of the selected rule on nominal Emergency success is small (+0.8 pp), while H-M1 is about Emergency success in the OOD windows, which validation cannot show. The validation seeds were also used for the thresholds and for earlier selections (disclosed in 19.7b). PD has no qualifying configuration, so its selection is the WS-maximising fallback.

## F-29 | 2026-12-03 | M4 test on 8000-8099 (env-v3.3, GRU fast loop): H-M1 fails (+0.56 pp OOD-window Emergency, threshold +3.0 pp); A2 (LLM) not measured (79% HTTP 429), so H-M2 untested and H-M4 not computed; G-E4 safe

Source: phase 1 `results/f3_test_phase1_2026-12-03/` and phase 2 `results/f3_test_phase2_2026-12-03/` from `scripts/f3_test.py` at tag `f3-frozen` (commit 38012cf, tracked tree clean; record `results/f3_frozen_2026-12-03/record_v2/frozen.json`, sha256 65d0ed4e...). Statistics: `scripts/f3_report.py` (driver written after the run; it only reads the stored files and calls the frozen `scripts/f3_analyse.py`, sha256 a2a208e3..., equal to the frozen record) into `results/f3_analysis_2026-12-03_v3/report.json` (sha256 91d1d3b2...). Seeds 8000-8099, one opening (spec 19.7, 19.7c, 19.7d); modes nominal, O1 emergency surge, O2 CPU drop, O3 load concentration. Learned arms: per-episode mean over the 3 GRU checkpoints; percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. No checkpoint has an inert trigger component (thresholds.json), so no "untested for checkpoint" block. Phase-1 llm_client none (S5 mock); phase-2 llm_client real, model qwen/qwen3.8-27b.

Facts:
1. **A2 not measured (19.7c):** 1 859 HTTP requests sent (cap 2 500, 0 refused by the cap); 1 468 returned HTTP 429 and 2 returned HTTP 400; infrastructure fraction 0.793 > 0.5; pacing reached its 8 s maximum (52 doublings, 49 halvings). By the pre-registered rule, **H-M2 is untested**. No A2 performance number is reported; **H-M4** (A2 vs DecOpportunisticPacedPrio) is therefore not computed (HUMAN decision 2026-12-03). The 8000-8099 opening for A2 is used up (A-69). Problem record P-063.
2. **H-M1 fails.** A1 - A0, pooled OOD-window Emergency success: **+0.56 pp [+0.26, +0.88]** (298 of 300 pairs; 2 episodes without an Emergency task in the window dropped). The CI lower bound is above 0, but the mean is far below the +3.0 pp threshold. WS guardrail passes: nominal -0.59 pp [-0.82, -0.36], pooled OOD -0.61 pp [-0.75, -0.48] (floor -1.0 pp on the mean).
3. **G-E4 safe:** violations and reserved-carrier violations are 0 in every episode of A1, S5 and A2 (A2 safety counters read only for this gate), and in every reference arm.
4. **Reference arms (reported only, no threshold), mean [95% CI] per mode over 100 test episodes:**

| Arm | Mode | WS | Emergency success | OOD-window Emergency success (n) | viol / reserved |
|---|---|---|---|---|---|
| UB-H-prio | nominal | 0.7162 [0.7080, 0.7247] | - | n/a | 0 / 0 |
| UB-H-prio | O1 surge | 0.6815 [0.6729, 0.6900] | - | - | 0 / 0 |
| UB-H-prio | O2 CPU drop | 0.7067 [0.6986, 0.7151] | - | - | 0 / 0 |
| UB-H-prio | O3 load conc. | 0.6810 [0.6722, 0.6895] | - | - | 0 / 0 |
| DecOppPacedPrio | nominal | 0.4654 [0.4552, 0.4757] | 0.4609 [0.4421, 0.4800] | n/a | 0 / 0 |
| DecOppPacedPrio | O1 surge | 0.4046 [0.3941, 0.4153] | 0.3653 [0.3503, 0.3806] | 0.3062 [0.2905, 0.3220] (100) | 0 / 0 |
| DecOppPacedPrio | O2 CPU drop | 0.4205 [0.4104, 0.4306] | 0.3902 [0.3701, 0.4106] | 0.2539 [0.2187, 0.2915] (99) | 0 / 0 |
| DecOppPacedPrio | O3 load conc. | 0.4321 [0.4223, 0.4418] | 0.4268 [0.4072, 0.4462] | 0.3557 [0.3173, 0.3946] (99) | 0 / 0 |
| DecOppPaced | nominal | 0.5072 [0.4973, 0.5170] | 0.2804 [0.2649, 0.2957] | n/a | 0 / 0 |
| DecOppPaced | O1 surge | 0.4559 [0.4459, 0.4660] | 0.2626 [0.2494, 0.2760] | 0.2491 [0.2328, 0.2655] (100) | 0 / 0 |
| DecOppPaced | O2 CPU drop | 0.4649 [0.4557, 0.4743] | 0.2441 [0.2273, 0.2607] | 0.1559 [0.1255, 0.1887] (99) | 0 / 0 |
| DecOppPaced | O3 load conc. | 0.4823 [0.4729, 0.4917] | 0.2668 [0.2496, 0.2846] | 0.1765 [0.1447, 0.2085] (99) | 0 / 0 |
| PD | nominal | 0.3624 [0.3481, 0.3766] | 0.2309 [0.2136, 0.2487] | n/a | 0 / 0 |
| PD | O1 surge | 0.3275 [0.3149, 0.3400] | 0.2224 [0.2093, 0.2362] | 0.2176 [0.1989, 0.2375] (100) | 0 / 0 |
| PD | O2 CPU drop | 0.3326 [0.3189, 0.3462] | 0.2056 [0.1897, 0.2218] | 0.1432 [0.1198, 0.1686] (99) | 0 / 0 |
| PD | O3 load conc. | 0.3244 [0.3106, 0.3381] | 0.2074 [0.1906, 0.2247] | 0.1314 [0.1025, 0.1622] (99) | 0 / 0 |
| A0 | nominal | 0.4395 [0.4306, 0.4485] | 0.1957 [0.1798, 0.2122] | n/a | 0 / 0 |
| A0 | O1 surge | 0.3899 [0.3808, 0.3990] | 0.2010 [0.1882, 0.2144] | 0.1973 [0.1797, 0.2157] (100) | 0 / 0 |
| A0 | O2 CPU drop | 0.4164 [0.4080, 0.4251] | 0.1768 [0.1626, 0.1918] | 0.1286 [0.1061, 0.1533] (99) | 0 / 0 |
| A0 | O3 load conc. | 0.4063 [0.3970, 0.4158] | 0.1837 [0.1680, 0.2002] | 0.1141 [0.0881, 0.1421] (99) | 0 / 0 |
| A1 | nominal | 0.4336 [0.4248, 0.4425] | 0.2023 [0.1863, 0.2186] | n/a | 0 / 0 |
| A1 | O1 surge | 0.3832 [0.3746, 0.3918] | 0.2086 [0.1962, 0.2216] | 0.2033 [0.1855, 0.2221] (100) | 0 / 0 |
| A1 | O2 CPU drop | 0.4114 [0.4030, 0.4201] | 0.1850 [0.1705, 0.2001] | 0.1355 [0.1127, 0.1602] (99) | 0 / 0 |
| A1 | O3 load conc. | 0.3997 [0.3905, 0.4091] | 0.1900 [0.1741, 0.2064] | 0.1181 [0.0912, 0.1467] (99) | 0 / 0 |
| S5 (MockLLM fault check) | nominal | not reported | not reported | - | 0 / 0 |

5. On every OOD mode DecOpportunisticPacedPrio has the highest Emergency success among the implementable arms (OOD-window 0.25-0.36 vs 0.11-0.20 for A0/A1), and DecOpportunisticPaced the highest WS among them; the GRU arms A0/A1 sit between PD and the heuristics on WS. UB-H-prio (a non-implementable upper bound) has WS 0.68-0.72 and no Emergency success metric.

Limitations: the A2 question (does the LLM help over the rule arbiter?) has no measured answer on these seeds; the cause is provider rate limiting at the pre-registered pacing, not the method. The analysis driver `scripts/f3_report.py` was written after the run (not in the frozen record); it adds only file reading and the descriptive table, and its first output had a NaN handling bug (P-064; superseded folders `results/f3_analysis_2026-12-03/` and `_v2/`, identical H-M1 and G-E4). The bootstrap resamples episodes although slow-loop state carries across episodes (19.7). S5 is a MockLLM fault check and gives no performance evidence. The finding ID is F-29 as registered in spec 19.7 (not F-31).

## F-31 | 2026-12-15 | R1 Phase 1 test on 9000-9099 (env-v3.3): H-R1 passes (M2 + M3' gains +4.58 pp nominal WS over M2, Emergency floor held); H-R3 reference comparison favours M2 + M3' over PD-ES-MAPPO and MAPPO

Source: `results/r1_test_phase1_2026-12-14/` (`per_episode.csv`, `manifest.json`) from `scripts/r1_test.py --final-test` at tag `r1-frozen` (commit 74ee0fb, tracked tree clean, frozen record `results/r1_frozen_2026-12-14/frozen.json`); statistics `scripts/r1_analyse.py` into `results/r1_analysis_2026-12-14/report.json` (sha256 3de9ddc1...). Seeds 9000-9099, opened once for Phase 1 (spec 20.1, 20.6 (f)); modes nominal, O1, O2, O3. Statistics: paired by seed, percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. LLM client: none; no real LLM and no API call were used (Phase 1 has no LLM on its path). An independent recomputation from `per_episode.csv` (own pandas script, same bootstrap settings) matched every logged number at two decimals (P-066).

Facts:
1. **H-R1 passes.** WS(M2 + M3') minus WS(M2), nominal: **+4.58 pp [+4.05, +5.12]** (threshold +2.5 pp, CI lower bound above 0). Emergency floor: success_E difference **+1.55 pp [+0.59, +2.60]** (floor -1.0 pp).
2. **Reference WS, nominal (mean over 100 episodes):** UB-H-prio 0.724 (non-implementable upper bound), M2 + M3' 0.509, full arm 0.508, M2 0.463, X1 0.462, PD-ES-MAPPO 0.436, MAPPO 0.388.
3. **H-R3 (reported, no threshold):** M2 + M3' over PD-ES-MAPPO: WS +7.23 pp nominal and +6.23 pp OOD, nominal Emergency success +31.76 pp. M2 + M3' over MAPPO: WS +12.06 pp nominal and +10.51 pp OOD.
4. G-E4 safe for M2 + M3' (see F-32 fact 3).

Limitations: one test opening and one environment version (env-v3.3); the bootstrap resamples episodes although slow-loop state is not part of these arms. The M3' gain is over M2 (the analytical residual base), not over the best heuristic arms of F-29; UB-H-prio remains 21.5 pp above M2 + M3' in nominal WS. Seeds 9000-9099 are now used for Phase 1 and cannot be reused for tuning.

## F-32 | 2026-12-15 | R1 Phase 1 test on 9000-9099 (env-v3.3): H-R2 FAILS (full arm +1.68 pp pooled OOD-window Emergency over M2, threshold +4.0 pp); loop-level M4' contribution is only +0.30 pp; G-E4 safe

Source: same run, commit (74ee0fb, tag `r1-frozen`), seeds (9000-9099), artifacts and statistics as F-31 (`results/r1_test_phase1_2026-12-14/`, `results/r1_analysis_2026-12-14/report.json`). LLM client: none (no real LLM, no API call); the M4' arms use the frozen trigger thresholds and the rule directive path only.

Facts:
1. **H-R2 fails.** Full arm (M2 + M3' + M4') minus M2, pooled OOD-window Emergency success over O1-O3: **+1.68 pp [+0.60, +2.75]**. The CI lower bound is above 0, but the mean is below the pre-registered threshold of +4.0 pp, so the hypothesis is not met.
2. **Decomposition (pooled OOD-window Emergency, paired):** M3' part (M2 + M3' minus M2) **+1.38 pp [+0.28, +2.47]**; M4' part (full minus M2 + M3') **+0.30 pp [+0.04, +0.60]**; X1 minus M2 **+0.16 pp [-0.40, +0.76]** (interval includes 0). The loop-level M4' contribution is only +0.30 pp; most of the full-arm gain comes from M3'. This agrees with the weak leverage of gamma_Emg found on validation (P-065).
3. **G-E4 safe:** all four safety counters are 0 for M2 + M3' and for the full arm.
4. **WS guardrails met:** nominal -0.04 pp [-0.15, +0.04]; OOD -0.11 pp [-0.19, -0.03] (floor -1.0 pp on the mean).
5. By spec 20.3 the outcome is reported as it is: no tuning on 9000-9099 and no change of thresholds after the run.

Limitations: the same as F-31. The failure applies to the M4' trigger and directive as frozen (A-78 configuration selected on validation, rule arbiter); it does not test the LocalLLM arm X2 (Phase 2, not run). The effect size is small relative to the threshold, so a different directive or trigger design would be a new direction needing its own registration and fresh seeds.

## F-33 | 2026-12-15 | R1 Phase 2 (X2, LocalLLM) on 9000-9099: H-R4 is measured; the local 3B LLM arbiter does not improve on the rule arbiter (-0.21 pp OOD-window Emergency), and all differences are below 0.25 pp

Source: `results/x2_phase2_2026-12-15/` (`per_episode.csv`, `calls.jsonl`, `manifest.json`) from `scripts/r1_x2_phase2.py run --final-test` at tag `r1-x2-frozen` (commit d6db9ba, tracked tree clean, record `results/r1_x2_frozen_2026-12-15/frozen.json`, sha256 9ac96de5...); statistics `scripts/r1_x2_analyse.py` into `results/r1_x2_analysis_2026-12-15/report.json`. Registered before the run as A-86 (spec 20.6 (g), O-28, O-29). LLM client: real, local (`real_local_gpu_gguf`): Qwen2.5-3B-Instruct GGUF Q4_K_M, llama.cpp with CUDA on a Colab T4, greedy, no API call. One run, 1 200 episodes (4 modes x 3 checkpoints x 100 seeds). The reference arms are the Phase 1 rows (F-31, F-32), paired by seed, percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. An independent recomputation with its own script matched every mean at two decimals and every CI bound within 0.01 pp (bootstrap random stream).

Facts (descriptive, no pass/fail; pp = percentage points):
1. **Measured.** 1 027 calls, all valid JSON, schema-valid and inside the 2-slot limit (infrastructure fraction 0.0, limit 0.5); latency median 778 ms, p90 797 ms, max 825 ms. Every directive took effect 1 slot after its trigger.
2. **H-R4, X2 minus M4'-Rule:** OOD-window Emergency **-0.21 [-0.43, -0.01]**; WS nominal -0.01 [-0.04, +0.02], OOD +0.09 [+0.03, +0.15]; Emergency success nominal -0.17 [-0.35, -0.01], OOD -0.17 [-0.28, -0.05].
3. **X2 minus M2 + M3' (no slow loop):** OOD-window Emergency +0.09 [-0.08, +0.30]; WS nominal -0.05 [-0.15, +0.03], OOD -0.02 [-0.07, +0.03]; Emergency success nominal +0.12 [-0.03, +0.29], OOD +0.13 [+0.02, +0.24].
4. **What the LLM chose:** gamma_emg 1.0 (no intervention) in 608 calls (59%), 1.5 in 129, 2.0 in 290; no reserved subcarrier in any call; ttl 5 in 900, 3 in 121, 2 in 6. The rule arm always uses gamma 2.0, no reservation, ttl 5.
5. **G-E4:** all four safety counters are 0 for X2.

Limitations: seeds 9000-9099 had already been opened for Phase 1 when X2 was run on them (O-28; nothing was changed after either run). One model (3B, 4-bit), one prompt, one environment version. X2 minus M4'-Rule mixes decision quality with the 1-slot delay of the LLM (the rule acts at once); this run cannot separate them. The directive itself has little leverage (P-065, F-32: the rule arm gains only +0.30 pp), so a small effect was expected, and the result says nothing about LLM arbiters with a stronger directive. The result does not change H-R1 (pass) or H-R2 (fail).

## F-34 | 2026-12-15 | S-R1 (validation seeds 2000-2099, not a test result): M2 + M3' does not exceed the class-blind heuristic DecOppPaced in WS (-0.72 pp nominal, -1.16 pp OOD) but has far higher Emergency success (+18.6 pp nominal, +10.4 pp in the OOD window)

Source: `results/r1_supp_compare_2026-12-15/` from `scripts/r1_supplement.py compare` (commit b89d611, clean tree), registered in spec 20.9 before the run. **Validation seeds 2000-2099, 100 episodes per mode; 9000-9099 not opened.** No LLM. Paired by seed, mean over the 3 M3' checkpoints, percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. All numbers of F-34 to F-36 quoted below were recomputed by an independent script and match at two decimals, except the per-mode intervals and the interval pooled over all modes of F-35, which were not recomputed.

| pp | WS nominal | WS OOD (O1-O3) | Emergency nominal | Emergency OOD | Emergency, OOD window |
|---|---|---|---|---|---|
| M2 + M3' minus DecOppPaced (2, 2) | -0.72 [-1.48, +0.03] | -1.16 [-1.60, -0.71] | +18.62 [+16.65, +20.60] | +15.08 [+14.05, +16.11] | +10.38 [+8.80, +11.95] |
| M2 + M3' minus M2 | +4.20 [+3.69, +4.72] | +3.99 [+3.66, +4.32] | +1.15 [+0.09, +2.25] | +1.34 [+0.77, +1.92] | +2.35 [+1.46, +3.24] |

Nominal means (WS / Emergency success): DecOppPaced 0.509 / 0.301, M2 + M3' 0.502 / 0.487, M2 0.460 / 0.475.

Reading: the class priority of M2 costs WS against DecOppPaced; M3' recovers most of that loss while keeping (and slightly raising) the Emergency success of M2. **The claim "M2 + M3' has the highest WS of the implementable methods" is not supported** and must not be made; the supported claim is the trade-off: nearly the WS of the class-blind heuristic with much higher Emergency success, and a gain over M2 on both metrics.

Limitations: validation seeds are not fresh: M2's (2, 3, 2) was selected on them (F-30) and M3' training was monitored on 20 of them (no selection, A-80). DecOppPaced was not part of the Phase 1 ladder, so there is no paired comparison with it on 9000-9099.

## F-35 | 2026-12-15 | S-R2 (validation seeds 2000-2099, not a test result): the hybrid trigger hardly detects the OOD windows (call precision 31.2% against 30% by chance, window recall 28.9%); only the ensemble uncertainty carries a weak signal

Source: `results/r1_supp_trigger_2026-12-15/` from `scripts/r1_supplement.py trigger` (commit b89d611, clean tree); ground truth and metrics A-87 (spec 20.9), registered before the run. Validation seeds 2000-2099, arm M2 + M3' + M4'-Rule with the frozen thresholds, 3 checkpoints, 12 000 slots. CI: bootstrap over seeds.

| Group | Calls | Call precision | Chance (prevalence) | Window recall | Call rate per slot |
|---|---|---|---|---|---|
| O1 surge | 319 | 33.2% [27.1, 39.5] | 30% | 35.3% [28.3, 42.7] | 10.6% |
| O2 CPU drop | 235 | 31.5% [24.9, 38.2] | 30% | 24.7% [18.0, 31.3] | 7.8% |
| O3 load concentration | 280 | 28.6% [22.6, 34.5] | 30% | 26.7% [20.3, 33.3] | 9.3% |
| **O1-O3 pooled** | 834 | **31.2% [26.9, 35.4]** | 30% | **28.9% [23.6, 34.3]** | 9.3% |
| All modes incl. nominal | 1 042 | 25.0% [21.4, 28.4] | 22.5% | 28.9% | 8.7% |

1. The pooled OOD precision is not distinguishable from random firing (the interval contains 30%) and is far from the 85% target of `slide/research.pdf`. Allowing one slot of delay gives 38.6% [34.3, 42.9] (the chance level is then higher too, up to 40%). On nominal episodes the trigger still fires in 6.9% of slots.
2. Covered recall: in 58.2% of the windows a directive is in force in at least one slot, in half of these cases only because of a call made before the window.
3. Components without cool-down, O1-O3, slot level (precision / recall / AUROC): u (ensemble uncertainty) 52.2% / 12.3% / 0.65; v 27.1% / 7.3% / 0.49; k 27.3% / 18.2% / 0.48. Only u is above chance, most clearly in O1 (AUROC 0.71); v and k carry no information about the window here and make up most of the firings.
4. The call rate is above the 5-8% target of the slides in O1 and O3 and pooled over OOD.

Reading: M4' is called at moments that are almost unrelated to the OOD windows. This is one possible reason for its small effect (F-32, F-33), next to the weak leverage of gamma (P-065); the data do not separate the two. No threshold was changed. Dropping v and k, or any other redesign, would be a new direction with its own registration and fresh seeds.

Limitations: thresholds are the 0.95 quantiles of nominal runs on these same seeds. The ground truth marks the slots the environment modifies; a call outside the window can still follow real Emergency misses, so "false" here means "not caused by the OOD scenario", not "useless".

## F-36 | 2026-12-15 | S-R3 (validation seeds 2000-2099): the fast loop takes 0.99 ms per slot (median; p99 1.22 ms, max 1.96 ms) for all 8 sensors on a laptop CPU, below the 5 ms target

Source: `results/r1_supp_latency_2026-12-15/` from `scripts/r1_supplement.py latency` (commit b89d611, clean tree); definitions A-88 (spec 20.9). 12 000 samples (4 modes x 3 checkpoints x 100 episodes x 10 slots) after 20 untimed warm-up episodes per (mode, checkpoint); `env.step` excluded.

| ms per slot, all 8 sensors in sequence | Median | p90 | p99 | Max |
|---|---|---|---|---|
| Fast loop (M2 + M3' + hard shield) | 0.99 | 1.07 | 1.22 | 1.96 |
| Ensemble uncertainty u_t | 0.33 | 0.39 | 0.44 | 0.70 |
| Both | 1.32 | 1.43 | 1.61 | 2.33 |

CPU: 13th Gen Intel Core i9-13900H (20 logical CPUs), pinned to logical CPU 4, governor `powersave`, 1 torch thread, niceness 0, load average 1.1 at the start, Linux 6.12; Python and torch versions in `manifest.json`. No sample exceeded 5 ms.

Limitations: a Python implementation on a laptop CPU, not UAV or sensor hardware; trigger, arbiter and communication are not included; the environment slot is 1 s (Lin et al.), so this shows real-time feasibility and not a change of any other result.

## F-37 | 2026-12-15 | Neither an ideal trigger nor stronger slow-loop actions rescue the slow loop (S-G2, validation seeds)

Source: `results/r1_diag_m4_2026-12-15/` (`scripts/r1_diag_m4.py`) and `results/r1_diag_oracle_2026-12-15/` (`scripts/r1_diag_oracle.py`), both commit 9ca7cee, registered in spec 20.10 (S-G2, A-89, A-90) before the run. **Validation seeds 2000-2099, 100 episodes per mode, 3 M3' checkpoints; no LLM.** The oracle trigger reads the true OOD start: it is a diagnostic, not a method. Paired differences to M2 + M3', percentile bootstrap (10 000 resamples, RNG seed 0; pooled OOD = 300 episode pairs, as 18.9 and 19.7). Means recomputed independently from `per_episode.csv` (agreement below 1e-9).

| Trigger | Action | OOD-window Emergency (pp) | Nominal WS (pp) | Pooled OOD WS (pp) | Material |
|---|---|---|---|---|---|
| hybrid | config 9 | +0.18 [-0.01, +0.39] | +0.01 [-0.05, +0.06] | -0.02 [-0.10, +0.04] | no |
| hybrid | S1 | +0.32 [+0.02, +0.63] | -2.16 [-2.69, -1.67] | -2.56 [-2.86, -2.27] | no |
| hybrid | S2 | -0.58 [-1.28, -0.03] | -0.35 [-0.64, -0.09] | -0.89 [-1.11, -0.69] | no |
| hybrid | S3 | -0.63 [-1.34, -0.05] | -2.50 [-3.14, -1.91] | -3.43 [-3.81, -3.06] | no |
| oracle | config 9 | +0.56 [+0.29, +0.87] | 0 (never fires) | -0.18 [-0.26, -0.10] | no |
| oracle | S1 | +0.70 [+0.34, +1.08] | 0 (never fires) | -3.62 [-3.87, -3.38] | no |
| oracle | S2 | -0.33 [-0.84, +0.18] | 0 (never fires) | -1.40 [-1.64, -1.16] | no |
| oracle | S3 | -0.28 [-0.82, +0.25] | 0 (never fires) | -4.75 [-5.01, -4.49] | no |

Registered reading (material = window Emergency >= +2.6 pp with CI low > 0 and WS loss within 1.0 pp): no arm is material, so neither explanation, within these actions, accounts for the failure of the slow loop. With ideal timing the frozen rule gains +0.56 pp, against +0.18 pp with the hybrid trigger. The X2 arbiter with the oracle trigger is therefore not run (registered condition not met).

Limits: only the four registered actions were tried, so another action space could still help. The pooled bootstrap treats the three modes of one seed as separate pairs; resampling whole seeds gives wider intervals: for S2 and S3 with the hybrid trigger they then include 0 (-0.58 [-1.61, +0.14] and -0.63 [-1.67, +0.09], independent check), so a loss is not established there; no arm becomes material either way. Not a test result.

## F-38 | 2026-12-15 | Lyapunov baseline, V = 0.01 selected; it is stronger than expected (S-G3 selection, validation seeds)

Source: `results/r1_ext_lyapunov_2026-12-15/` (`scripts/r1_ext_val.py lyapunov`, commit fac1c06), rule and grid registered in spec 20.10 (S-G3, A-92). Validation seeds 2000-2099, nominal. Selection recomputed independently.

WS / Emergency: V 0.001 0.426 / 0.318; 0.003 0.459 / 0.353; **0.01 0.494 / 0.389**; 0.03 0.462 / 0.337; 0.1 0.428 / 0.292; 0.3 0.427 / 0.293. Qualifying: 0.003, 0.01, 0.03. Same seeds: DecOppPaced 0.509 / 0.301, M2 0.460 / 0.475, M2 + M3' 0.502 / 0.487.

Lyapunov(V = 0.01) minus M2 + M3': WS -0.86 pp [-1.59, -0.11], Emergency -9.82 pp [-11.15, -8.46] (independent recomputation, descriptive). The registration text expected a weak baseline; that expectation was wrong. These values are on the seeds used to select V, so they favour the Lyapunov rule.

## F-39 | 2026-12-15 | The final shield changes no evaluated action of M3' without a directive, in any mode

Source: `results/r1_shield_count_2026-12-15/` (`count.py`, one json per mode; commit fac1c06, script sha256 in each file). Calibration seeds 1000-1099, default directive, no exploration noise, three M3' checkpoints. Action counts only; no success value was read.

Shield changed 0 of 8 000 sensor actions per checkpoint in each of nominal, O1, O2 and O3 (0 of 96 000 in total); no action was above the cap. This fits the arithmetic of spec 20.10 (largest allowance factor 4.5, below alpha_S = 6).

Limits: evaluation only, so the effect of the shield during training is not separated; with a directive (gamma_Emg = 2) the factor can reach 9, which was not counted.

## F-40 | 2026-12-15 | S-G4 (validation seeds): the bound on the residual costs performance; the gain of M3' comes from the pacing and load-weight components, not from the margin component or the shield

Source: `results/r1_ext_ablation_2026-12-15/` (`scripts/r1_ext_val.py ablation`, commit f7b0efc, 112 jobs), trained variants `results/r1_ext_train_2026-12-15/` (commit 9ca7cee, 50 000 episodes, seeds 0-2), registered in spec 20.10 (S-G4, A-93) before training. **Validation seeds 2000-2099, not a test result.** Paired differences in pp, percentile bootstrap (10 000 resamples, RNG seed 0). Recomputed by a checker written before the results existed: 0 differences. 80 comparisons, 8 with a verdict, no multiplicity correction.

| Variant | M2 + M3' minus variant, nominal WS | same, nominal Emergency | Registered verdict on the removed part |
|---|---|---|---|
| (a) unbounded, with shield | **-2.28 [-2.75, -1.83]** | -1.51 [-2.46, -0.60] | bound: no contribution shown (the sign is negative) |
| (b) unbounded, no shield | -2.28 [-2.75, -1.83] | -1.51 [-2.46, -0.60] | as (a) |
| fix_m (no margin residual) | +0.01 [-0.17, +0.19] | -0.11 [-0.62, +0.39] | no contribution shown |
| fix_k (no pacing residual) | +1.51 [+1.17, +1.86] | -0.67 [-1.32, +0.01] | contributes |
| fix_b (no load-weight residual) | +2.63 [+2.29, +2.98] | +2.37 [+1.73, +3.02] | contributes |
| only_m | +4.22 [+3.75, +4.68] | +1.23 [+0.28, +2.20] | contributes (k and b) |
| only_k | +2.59 [+2.20, +2.99] | +2.33 [+1.57, +3.11] | contributes (m and b) |
| only_b | +1.47 [+1.14, +1.81] | -0.93 [-1.64, -0.20] | contributes (m and k) |

- The unbounded variant is better than M3' in all five quantities (pooled OOD WS +2.47, OOD Emergency +1.93, OOD-window Emergency +1.64 pp), and each of its three training seeds is above all three of M3' in nominal WS (0.533, 0.525, 0.517 against 0.497, 0.514, 0.495).
- (a) and (b) are the same policies: all 482 stored tensors are equal for each seed. The shield changed no action (0 of 96 000 in evaluation), and no action was above the cap without it. All energy violation counters are zero in every arm.
- Descriptive, not registered: unbounded minus DecOppPaced, nominal WS +1.56 [+0.83, +2.30], Emergency +20.1 [+18.3, +22.0]; pooled OOD WS +1.31 [+0.89, +1.73] (`results/r1_ext_recompute_2026-12-15/extra_g4.txt`).

Correction (2026-12-16): the third component (b) was first called "bandwidth" here and in the message of commit 1c6ad16. It is the weight of the UAV load in the choice of the UAV (`residual_m2.py`, `1 + DELTA_B * a_b`). No number changes.

Limits: the unbounded variant was trained as an ablation, not proposed as a method; using it as one needs a registration and seeds that have not been used. The masked variants show what the trained policy relies on, not what training without a component would reach. Why the bound costs performance was not examined.

## F-41 | 2026-12-16 | Single run on unused seeds 9100-9199 (spec 20.11): H-U1, H-U2 and H-U3 pass; M2 + M3'-U is the main method

Source: `results/r1u_test_2026-12-16/` (one run, completed, not voided, commit 330d0e9, tag `r1u-frozen`, no LLM), `results/r1u_analysis_2026-12-16/report.json`. Hypotheses, thresholds and consequences registered before the run; no tuning on these seeds. 100 episodes per mode, 3 training seeds per learned arm. Paired differences in pp with percentile bootstrap 95% CI. A checker written before the opening (`results/r1u_recompute_2026-12-16/recompute_u.py`) gives the same numbers and verdicts.

| Hypothesis (nominal) | WS difference | Emergency difference | Verdict |
|---|---|---|---|
| H-U1: M3'-U minus M2 (WS >= +2.5, CI low > 0; Emergency mean >= -1.0) | +6.57 [+6.01, +7.11] | +2.68 [+1.64, +3.74] | passes |
| H-U2: M3'-U minus M3' (WS >= +1.0, CI low > 0; Emergency mean >= -1.0) | +1.88 [+1.48, +2.28] | +1.42 [+0.67, +2.16] | passes |
| H-U3: M3'-U minus DecOppPaced (both CI lows > 0) | +2.21 [+1.51, +2.89] | +21.13 [+19.14, +23.18] | passes |

Safety gate: zero violations in arms 2 and 3 in all modes; the shield changed 0 of 96 000 actions of each arm.

Descriptive (30 differences, no threshold, no multiplicity correction), M3'-U minus the other arm:

| Other arm | nominal WS | nominal Emergency | pooled OOD WS | pooled OOD Emergency | OOD-window Emergency |
|---|---|---|---|---|---|
| M2 | +6.57 | +2.68 | +6.36 [+6.03, +6.69] | +2.73 [+2.13, +3.33] | +3.13 [+1.76, +4.54] |
| M2 + M3' | +1.88 | +1.42 | +2.03 [+1.80, +2.26] | +1.22 [+0.78, +1.66] | **+0.37 [-0.74, +1.40]** |
| DecOppPaced | +2.21 | +21.13 | +1.63 [+1.21, +2.06] | +17.13 [+16.15, +18.17] | +14.58 [+12.63, +16.59] |
| Lyapunov V=0.01 | +3.84 [+3.08, +4.59] | +12.20 [+10.77, +13.63] | +3.86 [+3.41, +4.31] | +11.11 [+10.30, +11.94] | +7.25 [+5.73, +8.77] |
| MAPPO-GRU | +14.68 [+13.80, +15.56] | +25.93 [+24.07, +27.73] | +13.57 [+13.05, +14.06] | +22.14 [+21.15, +23.14] | +17.03 [+14.97, +19.17] |
| PD-ES-MAPPO-GRU | +8.05 [+7.27, +8.84] | +29.03 [+27.07, +31.01] | +6.93 [+6.47, +7.39] | +23.39 [+22.38, +24.40] | +18.31 [+16.14, +20.56] |

- Registered consequence: M2 + M3'-U is the main method of the paper and M3' is reported as its bounded version. F-40 (the bound costs performance) is confirmed on new seeds.
- The registered statement on recurrent networks may be made (both GRU arms, WS and Emergency).
- Per training seed, nominal WS: M3'-U 0.524, 0.533, 0.513; M3' 0.498, 0.520, 0.496; M2 0.458.

Note (2026-12-16): the registered safety gate names "energy-cap, battery and reserved-subcarrier violations", but there is no separate battery counter. `violations` is the sum of the cap, reserved-subcarrier and gamma counters (`residual_m2.py`, `run_m4v2_episodes`). The battery is covered through the cap, min(E, 6E/R), which is never above the remaining energy E, for the estimated energy after the shield. These constraints are enforced by construction, so the zeros check the implementation. The verdict does not change.

Limits: no improvement over M3' is shown for Emergency success inside the OOD windows. The shield never acted, so it is a safeguard and not a source of the gain. One scenario size (8 sensors, 2 UAVs), our environment and three training seeds; CIs do not cover training variation. Execution: 2 workers, turbo clock off, on battery (amendment of A-98 made before the opening), at most 53 C.

## F-42 | 2026-12-16 | Single run on unused seeds 9200-9299 at N = 16 and 24 (spec 20.12): H-S1 to H-S4 pass; at N = 24 M3'-U is not better than the bounded M3'

Source: `results/r1s_test_2026-12-16/` (one run, completed, not voided, commit b04044c, tag `r1s-frozen`, no LLM; 72 jobs, 7200 rows, one csv per job), `results/r1s_analysis_2026-12-16/report.json`. Arms, hypotheses, thresholds and consequences registered before the training; no tuning on these seeds. 100 episodes per mode, 3 training seeds per learned arm and size. Differences in pp, paired by seed, percentile bootstrap 95% CI. An independent script written after the run without reading the analysis code (`results/r1s_recompute_2026-12-16/`) gives the same 230 means, the same 16 nominal differences and the same verdicts; the pooled OOD differences were only spot-checked.

| Hypothesis (nominal) | WS difference | Emergency difference | Verdict |
|---|---|---|---|
| H-S1: N = 16, M3'-U minus M2 (WS >= +2.5, CI low > 0; Emergency mean >= -1.0) | +4.28 [+3.74, +4.81] | +4.47 [+3.42, +5.52] | passes |
| H-S2: N = 24, M3'-U minus M2 (same rule) | +3.32 [+2.76, +3.89] | +4.10 [+3.04, +5.17] | passes |
| H-S3: N = 16, M3'-U minus DecOppPaced (both CI lows > 0) | +2.06 [+1.44, +2.69] | +29.66 [+28.06, +31.31] | passes |
| H-S4: N = 24, M3'-U minus DecOppPaced (same rule) | +2.14 [+1.56, +2.73] | +31.79 [+30.55, +33.06] | passes |

Safety gate: zero violations in arms 2 and 3, all modes, both sizes. The shield changed 0 of 192 000 (N = 16) and 0 of 288 000 (N = 24) actions of each arm. The reserved-subcarrier counter is always 0 without a slow loop, and `n_above_cap` is 0 by construction with the shield on, so these two zeros carry no information.

Nominal means:

| N | Arm | WS | Emergency | Important | Normal |
|---|---|---|---|---|---|
| 16 | M2 | 0.509 | 0.617 | 0.637 | 0.224 |
| 16 | M2 + M3' | 0.534 | 0.643 | 0.644 | 0.270 |
| 16 | M2 + M3'-U | 0.552 | 0.662 | 0.652 | 0.299 |
| 16 | DecOppPaced | 0.531 | 0.365 | 0.578 | 0.671 |
| 16 | Lyapunov V=0.01 | 0.513 | 0.464 | 0.604 | 0.459 |
| 24 | M2 | 0.505 | 0.642 | 0.624 | 0.200 |
| 24 | M2 + M3' | 0.537 | 0.692 | 0.637 | 0.233 |
| 24 | M2 + M3'-U | 0.539 | 0.683 | 0.629 | 0.257 |
| 24 | DecOppPaced | 0.517 | 0.365 | 0.574 | 0.630 |
| 24 | Lyapunov V=0.01 | 0.488 | 0.452 | 0.578 | 0.424 |

Descriptive (40 differences, no threshold, no multiplicity correction), M3'-U minus the other arm:

| N | Other arm | nominal WS | nominal Emergency | pooled OOD WS | pooled OOD Emergency | OOD-window Emergency |
|---|---|---|---|---|---|---|
| 16 | M2 | +4.28 | +4.47 | +5.27 [+4.90, +5.62] | +6.22 [+5.56, +6.88] | +7.37 [+5.98, +8.75] |
| 16 | M2 + M3' | +1.79 [+1.40, +2.17] | +1.84 [+1.04, +2.61] | +2.39 [+2.12, +2.66] | +2.67 [+2.19, +3.14] | +2.91 [+2.13, +3.67] |
| 16 | DecOppPaced | +2.06 | +29.66 | +0.97 [+0.61, +1.34] | +25.33 [+24.47, +26.19] | +23.47 [+22.16, +24.82] |
| 16 | Lyapunov | +3.84 [+3.18, +4.47] | +19.74 [+18.40, +21.08] | +4.28 [+3.89, +4.67] | +18.48 [+17.75, +19.23] | +15.17 [+13.88, +16.47] |
| 24 | M2 | +3.32 | +4.10 | +4.11 [+3.73, +4.48] | +4.84 [+4.18, +5.48] | +6.28 [+5.08, +7.42] |
| 24 | M2 + M3' | **+0.12 [-0.26, +0.51]** | **-0.87 [-1.63, -0.10]** | +0.61 [+0.36, +0.86] | **-0.10 [-0.57, +0.38]** | +1.08 [+0.30, +1.87] |
| 24 | DecOppPaced | +2.14 | +31.79 | +0.75 [+0.38, +1.11] | +26.45 [+25.66, +27.26] | +25.56 [+24.29, +26.86] |
| 24 | Lyapunov | +5.01 [+4.33, +5.70] | +23.13 [+21.92, +24.36] | +4.68 [+4.29, +5.06] | +20.57 [+19.90, +21.27] | +17.19 [+16.12, +18.30] |

- Registered consequence: the paper may say that the gain over M2 holds at 8, 16 and 24 sensors under this scaling rule (`uav_compute_hz` proportional to N, carriers unchanged). The main method does not change.
- **Unfavourable, must be disclosed.** (1) At N = 24 no nominal WS gain of M3'-U over the bounded M3' is shown, and its Emergency success is lower; the advantage of removing the bound (F-41, N = 8) holds at 16 and not at 24. The cause was not tested. (2) The WS gain over M2 is smaller at larger N: +6.57 (N = 8, other seeds), +4.28, +3.32. (3) Against DecOppPaced Normal tasks succeed far less often (-37.2 pp at N = 16, -37.4 pp at N = 24); the WS gain comes from Emergency and Important tasks. (4) In O1 alone the WS is not higher than that of DecOppPaced: +0.01 [-0.61, +0.61] at N = 16 and -0.67 [-1.30, -0.05] at N = 24.
- Per training seed 0/1/2, nominal WS minus M2: N = 16 +3.98, +4.32, +4.54; N = 24 +4.45, +2.29, +3.23. One of the three N = 24 checkpoints alone is below +2.5; the registered rule uses the mean.

Limits: three training seeds, and the CIs do not cover training variation. The rules were chosen at N = 8 and not tuned at 16 and 24. One scaling rule, one environment, one training budget (50 000 episodes). No learned baseline and no upper bound was run at these sizes. Execution: 2 workers, cores 12-19, turbo off, at most 53 C, 0 pauses.
