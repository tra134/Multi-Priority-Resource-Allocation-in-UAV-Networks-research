# Lin et al. 2025: reproduction specification (contract for all workers)

**Source:** Y. Lin, Z. Xu, J. Li, J. Wang, C. Li, "Deep Reinforcement Learning-Based Intelligent Resource Management in Multi-UAVs-Assisted MEC Emergency Communication System", *IET Communications* 19:e70063, 2025. DOI 10.1049/cmu2.70063. PDF: `slide/Dai_driver/IET Communications - 2025 - Lin - ....pdf`.

**Code availability:** none. The paper says "Data available on request from the authors"; a web search on 2026-11-13 found no public code. This is therefore a **re-implementation from the paper text**. Exact numbers are not expected; trends and rankings are the gate (Section 7).

**Status:** v0.1, 2026-11-13 (v0 corrected after the W3 audit: A-12 reference, A-15 -> A-32, Fig. 5 has no energy panel). Every value is tagged with its source:
- `P:` stated in the paper (with location)
- `A-n:` assumption, listed in Section 6 with the reason
- `C-n:` value calibrated on a non-learning baseline against a pre-registered target (Section 5)

---

## 1. Scenario (P: Section 3, Table 1)

| Item | Value | Source |
|---|---|---|
| UAVs K | 2 | P: Table 1 |
| Sensors N | 8 (sweep 2, 4, 6, 8, 10, 12 for Fig. 5) | P: Table 1, Section 6.4 |
| Subcarriers per UAV M | 4 | P: Table 1 |
| Bandwidth per subcarrier B_m | 250 MHz | P: Table 1 ("Carrier bandwidth 250 MHz"); see A-3 |
| Area L x W | 100 m x 100 m | P: Table 1 ("L, W, H 100 m") |
| UAV altitude H | 100 m, fixed | P: Table 1, Section 3.3 |
| UAV max speed v_max | 50 m/s | P: Table 1 |
| Slot length xi | 1 s | P: Table 1 |
| Slots per cycle (episode) T | 10 | P: Table 1 ("time slots included in a cycle 10 s"); A-9 |
| Sensor max transmit power p_max | 1 W | P: Table 1 |
| Sensor CPU F_n | 1 GHz | P: Table 1 |
| UAV CPU | 1.4 GHz (unused: UAV compute time is negligible) | P: Table 1, Section 3.1 |
| Sensor battery E^U_max | U(100, 400) kJ | P: Table 1; A-10 |
| UAV battery E^V_max | U(100, 500) kJ | P: Table 1; A-10 |
| Task size C_n | 0.1-1.5 Mbit | P: Table 1; generation A-5 |
| Task latency requirement D_n | 1-50 ms (the text also says "proportional to C_n") | P: Table 1, Section 3.1; A-33 |
| Rate requirement R_0 | 10 Mbps | P: Table 1 |
| Noise power sigma^2 | -100 dB = 1e-10 W | P: Table 1; A-2 |
| Channel gain | -50 dB | P: Table 1; A-1 |

## 2. System model equations (P: Section 3)

Notation: sensor n, UAV k, subcarrier m, slot t.

**Task (Eq. context of Section 3.1).** Each sensor generates one task per slot: S_n(t) = (C_n(t), D_n(t)). C_n = C * d_n with d_n ~ Poisson(lambda) (A-5); D_n ~ U(1, 50) ms (A-33).

**Local computing (Eq. 1, 2).**
- T^l_n = C_n * c_cyc / F_n (A-4: the paper writes D_n/F_n; D_n is the latency requirement, so the CPU-cycle count C_n * c_cyc is used).
- z_n = kappa * F_n^2 (energy per CPU cycle).
- e^l_n = (1 - U_n) * min{ z_n * C_n * c_cyc , E_n(t) }.

**Access (Eq. 3, 4).** U_n in {0, 1, ..., K} (0 = local). Each offloading sensor uses exactly one subcarrier of one UAV: V_nkm in {0,1}, sum_{k,m} V_nkm = 1 if U_n > 0.

**Channel (A-1).** |h_nk|^2 = beta_0 / (H^2 + ||q_k - w_n||^2), beta_0 = -50 dB (1e-5) at 1 m, w_n = sensor ground position.

**NOMA with SIC (Eq. 5, 6).** On each (k, m), the received strengths g_n = |h_nk|^2 p_n are sorted in descending order and decoded strongest first. Sensor n's interference:
I_n = sum_{j != n on same (k,m)} [1 - iota_jn * d_j] * |h_jk|^2 * p_j
where iota_jn = 1 if g_j > g_n (j is decoded before n), and d_j = 1 if j was decoded successfully (A-7). SINR gamma_n = g_n / (I_n + sigma^2) (Eq. 6).
- The paper writes |h_nk|^2 inside the sum of Eq. 5; this is read as a typo for |h_jk|^2 (A-8).
- **noSIC variant:** no cancellation, I_n = sum_{j != n on same (k,m)} |h_jk|^2 p_j.

**Rate (Eq. 7).** R_n = B_n * log2(1 + gamma_n), with B_n = bw_frac_n * B_m (A-3). Rate requirement R_n >= R_0.

**Offloading time and energy (Eq. 8).** T^0_n = C_n / R_n (UAV compute time negligible, P: Section 3.1). e^0_n = p_n * T^0_n * U_n (A-11: the paper writes tau * p_n).

**Battery (Eq. 9, 10).** E_n(t+1) = E_n(t) - e^0_n - e^l_n. Recharged to E_max every cycle T.

**UAV movement and energy (Eq. 11, 12).** ||q_i - q_j|| >= d_s, ||q_k(t+1) - q_k(t)|| <= v_max * xi. UAV energy E^V_k = hover energy (A-37). UAV trajectory policy: A-13.

**Task success (Eq. 13, 14d, 15).** A task succeeds if, for its mode:
- local: T^l_n <= D_n and e^l_n <= E_n(t)
- offload: T^0_n <= D_n and e^0_n <= E_n(t) and R_n >= R_0 and the signal was decoded (d_n = 1 under SIC)

**Reward (Eq. 15), per sensor agent:** -1 if any failure condition holds, +3 otherwise.

## 3. Agents and actions (P: Sections 4, 5)

- Each sensor is an agent (CTDE: centralized critic, local actor).
- Sensor observation S_n = {x_n, y_n, E_n, C_n, D_n}; UAV state S_k = {x_k, y_k, H, B_k (available bandwidth per carrier), E_k}. The actor input is S_n plus all S_k (P: Section 5.2).
- Action A_n = {U_n, V_n, p_n, B_nm}: offload target (K+1 options, one-hot via Gumbel-Softmax), subcarrier (argmax of an M-vector), power fraction in [0,1], bandwidth fraction in [0,1] (P: Section 4.2, 5.3; actor heads of sizes (K+1, M, 2)).
- POS vs FOS (A-14): POS may choose local (U_n = 0); FOS must offload (U_n in 1..K).
- Hyperparameters (P: Table 1, Section 5.3): batch 320, actor lr 3e-4, critic lr 5e-5, buffer 2^17, gamma 0.9, hidden layer 128, ReLU6.

## 4. Baselines and published results (reproduction targets)

| Method | Success rate | Avg latency of successful tasks | Avg energy | Source |
|---|---|---|---|---|
| POS_MADDPG_NOMA | 85.63% | 7.48 ms | 5.68 mW | Table 2, Section 6.2 |
| FOS_MADDPG_NOMA | 60.88% | 8.11 ms | 4.195 mW | Table 2, Section 6.2 |
| POS_MAPPO_NOMA | 61.25% in Table 2, but ~71% in Fig. 4b / Fig. 5a and 85.63/1.20 = 71.4% in the text (paper conflict, see `docs/lin2025_targets.md`) | 12.50 ms | 11.41 mW | Table 2, Section 6.2 |
| Local_Computing | 61.25% (A-32) | 18.76 ms | 18.76 mW | Section 6.2 text ratio 85.63/1.398; Fig. 4b ~61% |
| POS_MADDPG_noSIC | 59.82% | 13.08 ms | - | Table 2 |
| FOS_MADDPG_noSIC | 42.11% | 13.50 ms | - | Table 2 |
| POS_MAPPO_noSIC | 34.62% | 11.38 ms | - | Table 2 |

Other targets: Fig. 4 (training curves, K=2, N=8; Fig. 4a reward is a per-episode sum over 10 slots: 10 x 2.43 = 24 at 85.63% success), Fig. 5 (success and latency only, no energy panel, vs N = 2..12; FOS best at N = 2, 4; POS_MADDPG best for N > 4; POS_MADDPG > 78% at N = 10), Tables 3-4 (example allocation). Figure values are digitized (visual reads with uncertainty) in `docs/data/lin2025_digitized.csv`; the full audit of this spec against the paper is `docs/lin2025_targets.md` (worker W3, 2026-11-13).

## 5. Calibration of unstated values (pre-registered 2026-11-13, before any run)

Only Local_Computing (no learning) is used. Seeds: validation range only.

| ID | Unstated value | Target | Rule |
|---|---|---|---|
| C-1 | c_cyc (CPU cycles per bit) | Local_Computing avg latency of successful tasks = 18.76 ms | grid search, closest value. **Result (T-1): 24.5** (18.74 ms) |
| C-2 | kappa (energy coefficient) | Local_Computing avg energy = 18.76 mW (energy per 1 s slot) | **Result (T-3): 1.0009e-27** with energy averaged over successful tasks (A-34). Closed form after C-1. Check: Fig. 4c and 4d show identical Local curves (ms = mJ), i.e. kappa * F^3 = 1 W, so kappa = 1e-27 is expected |

**Test T-1 (pre-registered 2026-11-13, before the run; approved by the HUMAN): deadline model A-6 vs alternative A-33.**
- A-6 (current): D_n = r * C_n, r ~ U(0.019, 0.042) s/Mbit (Section 3.1 "proportional to C_n" + Table 4).
- A-33 (candidate): D_n ~ U(1, 50) ms, independent of C_n (Table 1 "Maximum task latency requirement 1-50 ms" read literally). Conflicts with the text "proportional to C_n", so neither reading is more literal on its own; the numbers decide.
- Procedure, for each model: LocalComputing, N = 8, seeds 1000-1099; grid c_cyc from 10 to 40 cycles/bit in steps of 0.5; pick the c_cyc whose mean latency of successful tasks is closest to 18.76 ms (C-1); at that c_cyc, record the success rate and the mean energy with kappa = 1e-27.
- Targets and tolerance: latency 18.76 ms +/- 1 ms; success 61.25% +/- 5 percentage points.
- Decision: the model with the smaller |success - 61.25%| at its calibrated c_cyc wins. If A-33 wins, A-6 is deleted (spec, config, code) and A-33 takes its place. If neither is within tolerance, the winner is still adopted, P-003 stays open, and the gap is reported.

**Test T-2 (pre-registered 2026-11-13, before the run; approved by the HUMAN): offloading physics, A-1 x A-3.**
- Why non-learning: every offloading number in the paper comes from a learned method, which must not be used for calibration (CLAUDE.md Rule 4). The only non-learning offloading evidence is **Table 4**: fixed positions (Table 3, Table 4), task sizes, deadlines, and the exact actions (UAV, carrier, bandwidth %, power %) with the paper's success/fail outcome for each sensor.
- Candidates (A-2 noise 1e-10 W kept fixed): (a) A-1 distance gain beta_0/(H^2+d^2) + A-3 per_carrier (current); (b) distance gain + total_split (B = 250 MHz split into 4 x 62.5 MHz); (c) constant gain 1e-5 for every link + per_carrier; (d) constant gain + total_split.
- Procedure: replay the Table 4 slot in `LinMECEnv` (one step, N = 8, K = 2, SIC, POS, c_cyc 24.5), using the table's numbers, under two readings of "UAV1": R1 = Table 4 literally (every offloading sensor -> uav1 at (30, 53)); R2 = the text and Fig. 6 (UAV1 serves S0, S4; UAV0 at (77, 87) serves S3, S5, S6, S7). Score = number of sensors whose success/fail matches Table 4, summed over R1 and R2 (16 cases).
- Decision: the candidate with the strictly highest score replaces the current one (A-1 and/or A-3 deleted and replaced). Ties with the current candidate (a) mean no change. With only 8 sensors this is weak evidence; it is reported as such, and P-003 stays open unless the trivial NearestUAVFullPower heuristic also drops clearly below 100%.
- Descriptive only (not used for the decision): NearestUAVFullPower and RandomPolicy on validation seeds 2000-2099 under each candidate.

**Test T-3 (pre-registered 2026-11-13, before the run; approved by the HUMAN): which tasks the "average energy" metric averages over (A-27).**
- E1 (current): mean sensor energy over all tasks. E2: mean over successful tasks only, the same set as the paper's "average latency of successful tasks".
- Paper evidence (non-learning, Local_Computing): Fig. 4c and Fig. 4d Local curves have the same shape point by point (checked on a 250 dpi render), and Local energy 18.76 mW = Local latency 18.76 ms.
- Procedure: LocalComputing, N = 8, seeds 1000-1099, c_cyc 24.5. For each candidate, set kappa by C-2 (closed form so the mean energy = 18.76 mW); then compute per-episode latency (ms) and energy (mW) series.
- Decision: the candidate under which the per-episode Local energy series equals the latency series (max abs difference < 0.01, as in Fig. 4c/4d) wins; if both or neither do, the one whose C-2 kappa is closer to the F^3 check value 1e-27 wins. The winner defines `mean_energy_mw` for every method, and kappa is set to its C-2 value.

**Test T-4 (pre-registered 2026-11-13, before the run; approved by the HUMAN): offloading energy formula (A-11, A-17, A-26).**
- Candidates: O1 = physical e0 = p_n * T0_n (current A-11, transmit time capped at one slot by A-18); O2 = paper literal e0 = tau * p_n with tau = slot length 1 s (A-17); O3 = paper literal with tau read as the task's latency requirement, e0 = p_n * D_n (W3 audit item A-26: in the paper tau denotes the latency limit).
- Evidence (non-learning): the paper's stated mechanism in Section 6.2 that offloading costs the sensor less energy than local computing (only transmission energy is spent when offloading). Replay the Table 3/4 slot exactly as in T-2 (N = 8, SIC, POS, c_cyc and kappa from the current config) under readings R1 and R2. For each of the 6 offloading sensors in each reading (12 cases), compare that sensor's offloading energy under the candidate with the local-computing energy of the same task (kappa * F^2 * c_cyc * C_n).
- Score = number of the 12 cases where offloading energy < local energy. Decision: the strictly highest score wins; a tie involving O1 keeps O1. Then the `offload_energy` config switch is removed and only the winner's formula stays in code.

Local_Computing **success rate is not calibrated**; it is a validation check against 61.25% (A-32). The tolerance for this check is **not yet set** and must be approved by the HUMAN before the calibration run.

## 6. Assumptions (values the paper does not state)

| ID | Ambiguity | Assumption | Why |
|---|---|---|---|
| A-1 | "Channel gain -50 dB" without a path-loss model | beta_0 = -50 dB at 1 m, free-space LoS: beta_0 / (H^2 + d^2) | Common in UAV-MEC papers; positions would otherwise not matter. Not supported by Lin's references (refs [7], [18], [19] are cited only for CPU, battery and power values). Alternative: constant gain 1e-5 for all links. Supported by Diao et al. 2021 (Lin's ref [31]): g0 = -50 dB with a distance-based gain. |
| A-2 | Noise -100 dB, bandwidth not stated | sigma^2 = 1e-10 W per link | Literal reading |
| A-3 | "Carrier bandwidth 250 MHz" vs "B split into M subcarriers, B/M" | B_m = 250 MHz per subcarrier (decided 2026-11-13; comparison switch removed) | Table 1 and Section 6.1 ("4 subcarriers of 250 MHz bandwidth") say per carrier; Section 3 B/M is consistent with B = 1 GHz; only the Fig. 4 caption "B_max = 250" is ambiguous. Test T-2 could not separate the readings (TE-008, TE-009, TE-010) |
| A-4 | Eq. 1 T^l = D_n / F_n | T^l = C_n * c_cyc / F_n | Dimensional consistency |
| A-5 | C and lambda of the Poisson task model | C = 0.05 Mbit, lambda = 16, C_n clipped to [0.1, 1.5] Mbit | Mean 0.8 Mbit, range of Table 1 |
| A-33 | D_n distribution: Table 1 "1-50 ms" vs text "proportional to C_n" | D_n ~ U(1, 50) ms, independent of C_n | Replaced A-6 after test T-1 (Section 5): matches both the paper's Local latency and Local success; the text's "proportional" claim is not reproduced (2026-11-13) |
| A-34 | Which tasks the "average energy" metric averages over (was proposed A-27) | Successful tasks only, the same set as latency | Test T-3 (2026-11-13): with all tasks, C-2 needs kappa 9.60e-28 and the Local energy series differs from the latency series by up to 1.36 mW; with successful tasks, kappa 1.0009e-27 (F^3 check 1e-27) and the series match within 0.018, as in Fig. 4c/4d. Artifact `results/T3_energy_metric_2026-11-13/` |
| A-35 | Paper-internal conflicts in the targets: Table 2 POS_MAPPO 61.25% vs ~71% in Fig. 4b/5a and the text; Fig. 5a FOS at N = 8 ~81% vs Table 2 60.88% (was proposed A-28) | Use the Fig. 4/text values for MAPPO; flag the conflict; never use the FOS-vs-MAPPO ordering at N = 8 as a gate item | Paper is internally inconsistent; HUMAN decision 2026-11-13 |
| A-36 | Whether all methods see the same task/deadline streams (was proposed A-30) | All methods are evaluated on the same seeded task/deadline streams (paired evaluation), as `src/uavmec/eval/runner.py` already does | HUMAN decision 2026-11-13 |
| A-23 (status: **locked 2026-11-16**) | Training hyperparameters the paper does not state | Our values (not Lin et al.'s), exactly as in `configs/train_lin2025.yaml` and Section 10. **Episodes: 20000 for MADDPG and 20000 for MAPPO** (all Table 2 configurations). This is not a value from Lin et al.; their Fig. 4 x-axis shows 10000 episodes, which was our provisional value. Other A-23 values, unchanged since pre-registration: T = 10 steps, warm-up 1000, Adam, tau_soft 0.01, Gumbel tau 1.0 hard straight-through, exploration noise sigma 0.1 -> 0.01 over a fixed 50000 env steps (not rescaled with the episode count), evaluation every 500 episodes on 20 validation episodes, checkpoint every 500; MAPPO: clip 0.2, 10 epochs, GAE lambda 0.95, 32 episodes per rollout, minibatch 320, ent_coef 0.01. Values inherited from Lin et al. (P, never changed by A-23 or A-39): batch 320, actor lr 3e-4, critic lr 5e-5, buffer 2^17, gamma 0.9, actor 128 ReLU6, critic 64/32 (Section 10). Reported results use the last checkpoint `final.pt`; no best-validation checkpoint selection | Pre-registered 2026-11-13 before any training run (episodes 10000, provisional). Locked by the A-39 pilot (TE-030, TE-032; local recheck TE-033, artifacts `results/pilot_A39/`, `results/pilot_A39_check_local/`): POS_MADDPG T1 failed at 10000 (Delta -4.21 pp), extended once to 20000, T1/T2 pass (Delta +0.13 pp); POS_MAPPO T1/T2 pass at 10000 (Delta +0.19 pp). A-39 did not say whether the episode count is per algorithm; the HUMAN chose 20000 for both (2026-11-16) so that both algorithms get the same training budget in episodes (same episode count does not mean equal compute or equal number of gradient updates). MAPPO at 20000 was not checked by the pilot: T1/T2 are computed on the Table 2 runs and reported; a MAPPO failure is reported and does not change the protocol automatically |
| A-38 | Gate item 3 (Fig. 5 trend): how "success decreases and latency increases with N" and "FOS best at N = 2, 4" are checked | N fixed to {2, 4, 6, 8, 10, 12}; a missing N for a method makes item 3 not_evaluable. Methods: POS_MADDPG_NOMA, FOS_MADDPG_NOMA, POS_MAPPO_NOMA. Each training seed (3 per method and N) is evaluated greedily on 100 test episodes (seeds 5000-5099). For each method and each training seed, take the ordinary least-squares slope of that seed's metric vs N over the 6 points. Success (percentage points): PASS iff the mean of the seed slopes <= -1.0 pp per sensor AND every seed slope < 0. Latency (ms, over successful tasks): PASS iff the mean slope >= +0.3 ms per sensor AND every seed slope > 0. Seeds are matched across N by training seed index; the seed set must be the same at all 6 N, else not_evaluable. "FOS best at N = 2, 4": mean success of FOS_MADDPG_NOMA >= mean success of every other NOMA learned method at that N, no tolerance. Item 3 passes only if all these checks pass | Pre-registered 2026-11-13 before any training run. Thresholds are about 1/3 of the smallest learned-method slope digitized from Fig. 5 (POS_MADDPG -2.79 pp, +0.88 ms per sensor; MAPPO -3.03, +1.31; FOS -3.79, +1.07) and well away from Local_Computing's flat line (+0.01 pp, +0.16 ms), from `docs/data/lin2025_digitized.csv` |
| A-39 | A-23 pilot rule: how A-23 is locked | Pilot = 2 runs, POS_MADDPG_NOMA and POS_MAPPO_NOMA, N = 8, SIC, training seed 0, config A-23. Only the validation log (`eval_log.csv`, validation seeds) and the `train_log.csv` losses are inspected; paper numbers are never used. **T1 (convergence):** S_last = mean validation success of the last 3 evaluations, S_prev = mean of the 3 evaluations just before them (at 10000 episodes: 9000-10000 vs 7500-8500); Delta = S_last - S_prev; PASS iff \|Delta\| <= 2 percentage points. **T2 (stability):** FAIL if any NaN/inf in the logged losses or validation metrics, or if (best validation success over all evaluations) - (last validation success) > 5 percentage points; else PASS. **Decision:** T1 and T2 pass -> lock A-23 unchanged. \|Delta\| > 2 and T2 passes -> the only allowed change is episodes 10000 -> 20000 (eval/ckpt schedule unchanged), then T1/T2 are rechecked on the extended run. T2 fails -> stop and report to the HUMAN; no automatic change. Paper-given values (lr, batch, gamma, buffer, network sizes) are never changed. At most one extension; if T1 still fails at 20000 -> stop and report (confirmed by the HUMAN 2026-11-13, during the pilot run, before any pilot result was inspected) | Pre-registered 2026-11-13 before any training run; implemented by `scripts/check_pilot.py` |
| A-40 | Readings and units for gate items 1, 2, 4 (as implemented in `scripts/evaluate_learned.py`) | Success is stored as a fraction in [0, 1] in all outputs; std over training seeds is the sample std (ddof = 1), 0 for one seed. Item 1 checks at N = 8: POS_MADDPG_NOMA > FOS_MADDPG_NOMA, POS_MADDPG_NOMA > POS_MAPPO_NOMA, FOS_MADDPG_NOMA > FOS_MADDPG_noSIC, POS_MAPPO_NOMA > POS_MAPPO_noSIC (each method vs its own noSIC twin; the FOS-vs-MAPPO ordering is never used, A-35). Item 2: every `*_NOMA` method beats its `*_noSIC` twin at the same N (mean success). Item 4: mean over training seeds at N = 8, \|success - 0.8563\| <= 0.10 | Pre-registered 2026-11-13 before any training run; fixes the readings of Section 7 items 1, 2, 4 |
| A-41 | Fig. 5 N-sweep runs for gate item 3 (A-38 fixes the test, not the runs) | Methods POS_MADDPG_NOMA, FOS_MADDPG_NOMA, POS_MAPPO_NOMA (all SIC); training seeds 0, 1, 2 (matched across N); N in {2, 4, 6, 10, 12} trained new; at N = 8 the Table 2 runs with seeds 0-2 are reused (identical configuration); 20000 episodes and every other value as A-23 (locked). 45 new runs. The A-39 pilot only covered N = 8; T1/T2 of every sweep run are reported, never used to change the protocol | HUMAN decision 2026-11-16, before any sweep run (TE-037) |
| A-42 (environment lin-env-v1.1 only; our assumption, NOT a rule confirmed by Lin) | Shared bandwidth on a carrier: the paper treats bandwidth as a shared "available" resource (Sec 4.1 B_k(t) "available bandwidth of the UAV's m carriers"; Sec 5.3 "proportion of available bandwidth"; Table 3; Table 4 fractions on a shared carrier sum below 100%; Sec 6.4) and R-6 (Lin's ref [7]) states a budget sum of fractions <= 1, but no source gives the allocation rule for independent agents | For every group (UAV k, subcarrier m) in a slot: B_n = f_n * B / max(1, sum_{j in group} f_j) (proportional rescaling, identical to S-3 variant N1-prop); the constraint sum B_n <= B per carrier holds by construction; order-independent. Observation B_k unchanged (constant 1.0): all agents act simultaneously and bandwidth renews every slot, so the bandwidth available at decision time is the full carrier | HUMAN decision 2026-11-18 (P3 reopened with a new condition: accept the per-carrier constraint and enforce it by proportional rescaling, recorded as our assumption). Chosen over N1-seq (depends on an arbitrary sensor order) and N1-eq (ignores the requested fraction). Evidence: S-2 audit + Addendum A, S-3 (F-3), F-4, F-6. Replace by Lin's rule if the authors answer (CLAUDE.md "Replacing an assumption") |
| A-43 (recorded 2026-11-19; code unchanged) | What happens at the end of a cycle T (episode = 10 slots, A-9). The paper recharges batteries every cycle (Eq. 9-10) but does not say whether the learner treats the cycle end as a terminal state | Time-limit **truncation**: `terminated` is always False and `truncated` is True at t = T; the critic still bootstraps from the next state (MADDPG stores terminal = 0, `agents/maddpg.py` `observe`; MAPPO cuts the GAE trace at the episode end but keeps the value bootstrap, `agents/mappo.py`). Alternative: **termination** at t = T (no bootstrap) | Was an implicit choice of the code since R3, found by an external review (TE-095), recorded with HUMAN approval 2026-11-19. Not a confirmed bug: with gamma = 0.9 and T = 10 the effect is expected to be small, but it is unmeasured. Not changed, nothing retrained; listed as future sensitivity analysis FS-1 (Section 11) |
| A-44 (adopted 2026-11-20 by test T-5, L* = 7.0 dB; lin-env-v1.2 only, v1.0 has L = 0; Section 13) | Unstated extra loss in the link budget | Extra link loss L dB on every sensor-UAV link: |h_nk|^2 = beta0 * 10^(-L/10) / (H^2 + d^2); L = 0 is v1.0. Equivalent to raising the noise by L dB. beta0 stays -50 dB (Table 1 literal), A-1 distance law unchanged | NOT stated by Lin. Candidate reading (antenna or implementation loss). Motivation: P-003 and test T-2 (MU6 of Table 4 predicted to succeed, paper says it fails). Value decided by T-5 only (rule: 0 in F or F empty means not adopted). T-5 result: F = [5.0, 8.75] dB under both readings (`results/t5_table4_snr_2026-11-20/`), 0 not in F, L* = 7.0 dB. Weak evidence (6 offloading sensors of one slot, range seen in an exploratory probe before registration). Added assumption, not a replacement; learned methods not retrained on v1.2 |
| A-45 (recorded 2026-11-20; code unchanged; documentation only, like A-43) | Actor head layout drawn in Lin Fig. 3 (p. 9): the `m` head has a Sigmoid and is labelled "Carrier bandwidth allocation"; the 2-unit head is labelled "Transmitting power & CPU allocation". Sections 4.2 and 5.3 of the text describe a subcarrier matching vector V_n (argmax), a bandwidth fraction and a power fraction | Our reading (Section 3, Section 10, `agents/common.py`): heads (K+1 Gumbel-Softmax target, M Gumbel-Softmax subcarrier, 2 sigmoid = power_frac and bw_frac); the subcarrier is chosen by argmax with a straight-through gradient. Alternative (Fig. 3 literal): sigmoid `m` head as a per-carrier bandwidth vector with argmax selection and no gradient path for the carrier choice; the second pair is "power and CPU", CPU irrelevant here (UAV compute time negligible, Sec. 3.1) | Found by the agent-side audit (`docs/repro_audit_agent.md`, E2/E3, TE-110). Figure and text disagree, and the authors cannot be asked (TE-111). Not changed, nothing retrained; the Fig. 3 literal architecture is a possible future sensitivity analysis (audit proposal T-A7, which needs training and is NOT registered or approved) |
| A-46 (env-v3.1 extension only, registered 2026-11-30; Section 15) | UAV computation time (Lin: negligible) | Offloaded tasks are processed on one UAV CPU of rate f_c with c_cyc = 24.5 cycles/bit; offload energy unchanged | Our design (extension, not a reading of Lin); design E-1 |
| A-47 (env-v3.1 only; Section 15) | Order of service on a UAV CPU | Non-preemptive work-conserving EDF among arrived tasks, drop a task that cannot finish by its deadline, failure label "compute" | Our design; matches the UB-0 structure; design E-8 |
| A-48 (env-v3.1 only; Section 15) | UAV CPU rate for the extension | f_c(rho) = Dbar / (K rho), rho in {0.8, 1.2, 1.6, 2.0}, Dbar from calibration seeds 1000-1099 | Our design; one load knob keeps N, K, M and the task law fixed; design E-9 |
| A-49 (env-v3.1 only; Section 15) | UAV load information for agents | Previous-slot arrivals_k / N and missed_k / max(1, arrivals_k) appended to every S_k, for every method | Our design; equal information for all methods; design E-10 |
| A-50 (direction (f), M4 prompt; registered with 19.6b, 2026-12-02) | What the "post-directive" estimate in the prompt means (design E-21) | Post = the E-11 energy allowance of the cap alone: `allow_c(a) = F_c * min(1, a / slots_left)`, with F_c = `energy_frac_by_class[c]`, shown for a = 2.5 (default) and for the reference directive's caps; no success prediction, no environment model. Pre = last-slot and cycle success fractions and F_c | HUMAN decision 2026-12-02 (cap alone; both a = 2.5 and reference caps shown). Keeps the prompt from exposing an environment model; uses only summary fields |
| A-51 (direction (f); registered with 19.6b) | Per-slot completion fraction and variance of the window statistics | `c_s` = unweighted successes / tasks over all classes, `c_s = 1` for a slot with no task; `v_t` = population variance (divisor W = 10) of the last W values of c_s; window carried across cycles; slots with a non-full window are excluded from the quantiles; cool-down = TTL (active or pending, two_timescale.py line 74) | Design choice accepted by HUMAN 2026-12-02 (O-24/O-26). Alternatives not used: class-weighted c_s, sample variance (divisor W-1), window reset per cycle |
| A-52 (direction (f); registered with 19.6b) | When a discarded (too slow) LLM answer takes effect, and what "latency > 1 slot" means | `ArbiterRuntime(timeout_slots = 1)`; discard iff `ceil(latency_s - 1e-12) > 1` (= `inference_latency_ms > 1000` for ms-resolution latencies; 1000 ms accepted); the fallback rule directive starts at t + 1, the same slot an accepted answer would start; pacing/back-off waits excluded | HUMAN decision 2026-12-02 (discard threshold); the t + 1 reading is a design choice accepted by HUMAN 2026-12-02 (O-24/O-26). Alternative (fallback at slot t) rejected: it would use a call that has not returned |
| A-53 (direction (f); registered with 19.6b) | Emergency-miss statistic of the trigger | `b_s = 1` iff >= 1 Emergency task missed in slot s (0 if the slot has none); `k_t = sum of b_s over the last W = 10 slots`; component fires iff `k_t >= tau_k`, tau_k = 0.95 quantile on nominal validation 2000-2099 per checkpoint; replaces the run length r_t of design 15.1 and the m_t of E-15. Degenerate components (fire rate > 50% or never fires, 19.6b (d)) are inert | HUMAN decision 2026-12-02 (the run length r_t was judged potentially degenerate, F-25 reasoning). The count is graded 0..W and does not need a strict inequality at its maximum |
| A-54 (direction (f); registered with 19.6b) | Prompt size gate | Gate = 1800 characters (3 characters per token x 600 tokens) at N = 24 worst case; real `usage.prompt_tokens` reported | HUMAN decision 2026-12-02 (chars/4 is optimistic for JSON). Not a property of any API tokenizer |
| A-55 (direction (f); registered with 19.6b) | Uncertainty u_t when the fast loop is the F2 GRU variant | The GRU critic keeps 5 ensemble value heads so that u_t = std_m V_m(s_t) exists (whether the heads are recurrent: O-22, open); if absent for a checkpoint, component (i) is "untested" there | HUMAN decision 2026-12-02 (A-55 confirmed) |
| A-56 (direction (f), F2; registered with 19.4b, 2026-12-02) | GRU position and sizes (O-20) | Actor: Linear(23,128)+ReLU6 -> GRU(128->128) -> Linear(128,10); critic and each ensemble head: Linear(86,64)+ReLU6 -> GRU(64->32) -> Linear(32,1); h0 = 0; PyTorch default GRU initialisation; per-slot hidden-state stores HA[t], HV[t] (19.4b (a)); no hidden state in checkpoints. Widths derived from the existing 128, 64, 32; no literature default is claimed | HUMAN decision 2026-12-02. Does not replace an assumption; completes A-55 together with A-58 |
| A-57 (direction (f), F2; registered with 19.4b) | PPO with sequences (O-21) | Whole-episode sequences of H = 10 slots; the 32 rollout episodes = one minibatch of 320 slot samples, 10 epochs; every A-23 value reused unchanged for the GRU runs; no gradient clipping; no tuning | HUMAN decision 2026-12-02. A-23 stays locked for the MLP runs; not replaced |
| A-58 (direction (f), F2; registered with 19.4b) | Variants trained and ensemble heads (O-22) | Variants: GRU fast loop and a matched MLP fast-loop control, each 50 000 episodes x seeds 0-2; the 5 ensemble heads are recurrent with the critic architecture (A-56); bootstrap mask Bernoulli(0.5) per (head, slot sample) as `fast_loop.py:88`; head seeds `seed*7919+17`/`+18` unchanged | HUMAN decision 2026-12-02. Resolves the open clause of A-55; not replaced |
| A-59 (direction (f), F2; registered with 19.4b) | Where F2 trains and which checkpoint is reported (O-23) | Colab CPU started by the HUMAN with `--resume`; the only reported checkpoint is the last, `final.pt` at 50 000 episodes; no selection among checkpoints and none on validation | HUMAN decision 2026-12-02. Applies the A-23 last-checkpoint rule to F2; not replaced |
| A-60 (direction (f); registered with 19.7b) | Reference, rule and means of the re-selection | WS_fast = 0.4545702080601491 (A0, GRU, 2000-2099, mean of the 3 checkpoints, F-28); margin 1.0 pp unchanged; rule of 18.9 / `select_e3` on the unchanged E2 grids (12 per method); means = pandas groupby means over all (checkpoint, episode) rows, NaN skipped, as `_grid`; violations and paired differences to A0 reported, not selected on | HUMAN decision 2026-12-02 |
| A-61 (registered with 19.7b) | How the rule arbiter is evaluated for selection | As A1 will run: GRU + hybrid trigger with the per-checkpoint `thresholds.json` (inert flags kept), `run_m4_episodes`, one continuous run per (configuration, checkpoint), ascending seeds, `timeout_slots = 1`, L = 0; an all-inert checkpoint runs as normal (trigger never fires); full tie -> first listed, stated in the finding | Accepted by the HUMAN 2026-12-02 (Q2 and the section) |
| A-62 (registered with 19.7b) | How PD is evaluated | As E2: `run_episodes` + `SlowLoop("pd")`, no trigger, slot-0 directive ttl = H, per-episode runtime (timeout 2), lambda_E updated once per episode (skipped without Emergency tasks) and carried across episodes, GRU in place of the MLP; reported only | HUMAN decision 2026-12-02 (Q1) |
| A-63 (registered with 19.7b) | Use of the selections and of the heuristic's results | Selected rule = A1 rule = A2 fallback = prompt reference directive (one object); selected DecOpportunisticPacedPrio = H-M4 reference (unchanged by construction: config 10 of `results/e2_heuristic_grid_2026-12-01/grid.csv`); the 12 heuristic results are recomputed as a determinism control (equal to `grid.csv` to 1e-12); 18.10 selections kept as history | HUMAN decision 2026-12-02 (Q3 and the section) |
| A-64 (registered with 19.7c, 2026-12-02) | Retry and fallback timing of A2 after a client failure | No retry: exactly one HTTP request per triggered call; a failed request (positive latency; a timeout returns the constant client timeout) installs the 19.7b rule fallback effective at t + 1; a refused call (cap, latency 0) installs it at slot t; the ttl-3 fallback blocks further triggers like a cool-down; `inference_latency_ms` statistics cover answered calls only | HUMAN decision 2026-12-02 |
| A-65 (registered with 19.7c) | Adaptive pacing of the A2 client | `p_base` 1.0 s, doubling on HTTP 429 up to `p_max` 8.0 s, halving to `p_base` after N = 5 consecutive client-level successes (a discarded or invalid-JSON answer counts as a success; non-429 failure resets the streak, `p` unchanged); `Retry-After` ignored; `p` is a minimum gap between request starts (t0 after the sleep); doublings/halvings counted only on actual change; pacing waits are never part of `inference_latency_ms`; values fixed a priori, never tuned on a real call | HUMAN decision 2026-12-02 |
| A-66 (registered with 19.7c) | Execution order and objects of the 12 A2 runs | Round-robin at episode level; the start run of round i is `i mod 12` in the base order (mode outer, checkpoint inner), wrapping; one env and one learner per run (12 each), only the client shared; per-run state independent; one process; one non-repeatable pass | HUMAN decision 2026-12-02 |
| A-67 (registered with 19.7c) | Per-slot `fallback_reason` and the exact "not measured" fraction | Labels {none, rate_limit_429, quota_exhausted, timeout_or_error} by the table of 19.7c (d), written on the issue slot, reports use `cause`; `quota_exhausted` = only the local 2 500 cap, provider 402/403 are `infra_other` with an `http_status` histogram; fraction = log entries with cause infra_* / entries with `cached == False` and `error != "budget_cap"`; A2 client `cache_dir = None`; slot records carry `run_id` and `global_call_index` | HUMAN decision 2026-12-02 |
| A-68 (registered with 19.7c) | Rendered prompt of the frozen record and its token estimate | Fixture (seed 1003, slot 0) and worst-case (N = 24) renderings with the selected rule, plus the system message, each with sha256 in `f3-frozen`; token estimate = ceil(chars/4) and ceil(chars/3) (no tokenizer offline), real `usage.prompt_tokens` reported later | HUMAN decision 2026-12-02 |
| A-69 (registered with 19.7c) | No resume, no probe, new paths | A crash or manual stop voids the A2 pass (8000-8099 counts as opened; a new pass needs a new HUMAN decision); the counter path must not exist at start and the output folder must be new; no stop-early rule; no real pacing or quota probe before the test pass (a probe needs its own approval and counter); no 8000-8099 data read before the test step | HUMAN decision 2026-12-02 |
| A-70 (registered with 19.7d, 2026-12-03) | Operating package of the M4 test runner | S5 = 3 runs, nominal only, `FaultInjector(MockLLMClient(0.5), timeout_rate 0.25, invalid_rate 0.25, seed 0)` (late call = 0.5 + 2.5 = 3.0 s), M4 pipeline with `timeout_slots = 1`; runner refuses a dirty tracked tree, `HEAD` != `f3-frozen`, a model other than `qwen/qwen3.8-27b`; `max_tokens` 200 and `temperature` 0.0 are client defaults; separate analysis script (10 000 resamples, seed 0) tested on synthetic data, sha256 in `f3-frozen`, rerunnable without reopening 8000-8099 | HUMAN decision 2026-12-03 |
| A-71 (registered with 19.7d, 2026-12-03) | Two-phase opening, reference package and analysis rules | One opening of 8000-8099 in two phases (phase 1 non-API arms, phase 2 A2), each in a NEW folder, A2 after its own HUMAN approval; a crash or manual stop in either voids the opening; before A2 the HUMAN sees only phase-1 completion and the G-E4 safe/unsafe flag (unsafe: no A2 quota spent); package A0 12, A1 12, S5 3, DecOpportunisticPacedPrio(2,3,2) 4, DecOpportunisticPaced(2,2) 4, selected PD (eta 0.1, lam0 0, fallback choice) 12 (3 checkpoints x 4 modes, one continuous run each, lambda_E carried across the 100 ascending seeds, `run_episodes` + `SlowLoop("pd")` form of A-62), UB-H-prio 4; only DecOpportunisticPacedPrio enters H-M4; tolerance 1e-9 on thresholds (guardrail -0.010 - 1e-9); pooled-OOD WS guardrail uses the primary metric's dropped episode set; nominal H-M4 uses `success_E`; inert checkpoint labelled "untested" in the headline plus a block on the remaining checkpoints; G-E4 `class_first` False is by construction (`force_edf = True`, `m4.py:489`; replaced in `arbiter.py:281-282`), the gate rests on violations == 0 and reserved_violations == 0 in every slot of A1, A2, S5 | HUMAN decision 2026-12-03 |
| A-7 | SIC decoding failure | d_j = 1 iff R_j >= R_0 at decoding time | Paper ties success to the rate threshold |
| A-8 | Eq. 5 uses |h_nk|^2 for interferers | Use |h_jk|^2 | Physical meaning |
| A-9 | "Number of time slots in a cycle: 10 s" | Episode = 10 slots of 1 s | Literal reading |
| A-10 | Battery capacity ranges | Sampled per episode | Literal reading; with mJ-scale task energy the battery constraint is almost never active (note in report) |
| A-11 | Eq. 8 e^0 = tau * p_n (tau also means the latency limit, A-26) | e^0 = p_n * T^0_n | Test T-4 (2026-11-13): offloading energy < local energy in 12/12 cases for p*T0, 10/12 for p*D_n, 0/12 for p*slot (1 s costs 0.3-1 J vs 7-42 mJ local), so the paper's Section 6.2 mechanism (offloading is cheaper than local computing) holds only for p*T0. Config switch removed. Artifact `results/T4_offload_energy_2026-11-13/` |
| A-37 | UAV energy model | Hover only: E_UAV = P_H * time per UAV, P_H = 168.4842 W (Diao et al. 2021 Eq. 17 and simulation settings, Lin's ref [31]); flight energy ignored as in Diao | Lin cites [31] for the UAV energy model; replaces the Zeng et al. stand-in (A-12/A-22), which gave the same value at hover (P0 + Pi = 168.4842 W); metrics only (2026-11-13) |
| A-13 | Who controls the UAV trajectory (not in the actor heads) | UAVs hover at positions sampled per episode (min separation d_s, A-16) | The paper claims joint trajectory optimization but its actor has no trajectory output (heads K+1, M, 2) and Table 3/Fig. 6 give fixed positions, so trajectory optimization is not reproducible from the paper's description; decided by the HUMAN 2026-11-13 |
| A-14 | Meaning of "partial offloading" | POS = may choose local or offload per task; FOS = must offload | Actor heads contain no offload ratio |
| A-32 | Local_Computing success rate (target for validation) | 61.25%: the text's relative percentages (85.63 is 39.8%, 40.6%, 20% higher than Local, FOS, MAPPO) give Local = 61.25%, FOS = 60.90%, MAPPO = 71.4%; Fig. 4b shows Local ~61%, MAPPO ~70%. Table 2's MAPPO 61.25% is the suspect entry | Replaces A-15 (W3 audit; checked by the main agent on the rendered Fig. 4b) |
| A-16 | d_s (UAV safe distance) | 10 m | Not stated. Diao et al. 2021 uses d_min = 10 m. |

| A-18 | Transmit time in the energy formula when the rate is ~0 | Capped at one slot for energy; the outcome latency stays uncapped (may be inf) | A transmission cannot outlast its slot (W1, 2026-11-13) |
| A-19 | Fail-reason labels | Under SIC "decode" == "rate" failure (via A-7), labelled "decode"; under noSIC "rate". Priority: decode/rate > deadline > energy | Metrics only (W1, 2026-11-13) |
| A-20 | Energy spent by a task that lacks battery | spent = min(required, battery) | Battery never negative (W1, 2026-11-13) |

**A-55 note (2026-12-02):** the ensemble heads are recurrent, resolved by A-58 (the A-55 row above is not edited; none of A-56..A-59 replaces an older assumption).

New ambiguities found later get the next A-number here, with the date.

**Assumption policy (HUMAN, 2026-11-13; CLAUDE.md Rule 4):** every assumption is noted here and marked `# A-n` in code. If an alternative is tested and is closer to the paper (more literal reading, or smaller gap to a paper number with a non-learning baseline against a pre-written target), the old assumption is deleted from this table, the config and the code, and the new one is added with a new ID. Config switches that exist only to compare two assumptions (e.g. `bandwidth_mode`, `offload_energy`) are removed once the comparison is decided.

**Replaced assumptions** (one line each: date, old ID -> new ID, evidence, TE entry):
- 2026-11-13, A-6 -> A-33: with D_n = r*C_n (A-6) Local success is independent of task size and no c_cyc meets both paper numbers; in test T-1, at the c_cyc that matches 18.76 ms, A-6 gives Local success 79.95% (gap 18.7 pp) vs A-33 61.94% (gap 0.69 pp, within tolerance). Artifact `results/T1_deadline_model_2026-11-13/`; TE-007.
- 2026-11-13, A-12 + A-22 -> A-37: Lin's ref [31] (Diao et al. 2021) read; its Eq. 17 hover model replaces the Zeng stand-in; identical value at hover, so no rerun needed; TE-015.
- 2026-11-13, A-15 -> A-32: A-15 offered two readings of the Local success rate (71.4% or 45.8%), both refuted by Fig. 4b (Local ~61%) and by the paper's consistent use of relative percentages; TE-005.

**Proposed, not yet adopted:** A-24..A-31 in `docs/lin2025_targets.md` Section (d) (carrier bandwidth sharing, reward-per-episode, symbol clash, energy unit, paper-internal conflicts). They need HUMAN approval before entering this table.

## 7. Reproduction gate (Stage R2)

Written before any learning run. Pass if all hold:
1. Ranking of success rate in Table 2 is reproduced: POS_MADDPG_NOMA > {FOS_MADDPG_NOMA, POS_MAPPO_NOMA} > noSIC variants of the same algorithm.
2. SIC helps: each NOMA method beats its noSIC variant.
3. Fig. 5 trend: success decreases and latency increases with N for the learned methods; FOS is best at N = 2, 4. Checked exactly as defined in A-38 (per-seed OLS slopes over N in {2, 4, 6, 8, 10, 12}, thresholds -1.0 pp and +0.3 ms per sensor, every seed slope with the right sign, FOS best at N = 2, 4 with no tolerance); readings of items 1, 2, 4 are in A-40.
4. POS_MADDPG_NOMA success within +/- 10 percentage points of 85.63%.
Anything that fails is reported as a negative result, not tuned away.

## 8. Seeds

| Use | Range |
|---|---|
| Unit tests | 0-99 |
| Calibration (C-1, C-2) | 1000-1099 |
| Training reset seeds | 10_000 + training_seed * 1_000_000 + episode |
| Validation | 2000-2999 |
| Test (final numbers only) | 5000-5999 |

## 9. Code contract (API all workers code against)

Package `uavmec` in `src/uavmec/`. Config `configs/lin2025.yaml` (every key commented with its source tag).

```python
# src/uavmec/config.py
@dataclass(frozen=True)
class LinConfig: ...                       # all values of Sections 1, 5, 6
def load_config(path: str | Path = "configs/lin2025.yaml", **overrides) -> LinConfig

# src/uavmec/env/types.py
@dataclass(frozen=True)
class SensorAction:
    target: int        # 0 = local, 1..K = UAV index + 1
    subcarrier: int    # 0..M-1 (ignored if target == 0)
    power_frac: float  # [0, 1], p_n = power_frac * p_max
    bw_frac: float     # [0, 1], B_n = bw_frac * B_m

@dataclass
class TaskOutcome:
    size_bits: float; deadline_s: float; mode: str  # "local" | "offload"
    uav: int | None; subcarrier: int | None
    sinr: float | None; rate_bps: float | None; decoded: bool | None
    latency_s: float; energy_j: float
    success: bool; fail_reason: str | None   # "deadline" | "energy" | "rate" | "decode" | None

# src/uavmec/env/lin_env.py
class LinMECEnv:
    def __init__(self, cfg: LinConfig, sic: bool = True, mode: str = "POS"): ...  # mode "POS" | "FOS"
    n_agents: int; obs_dim: int; state_dim: int
    def reset(self, seed: int | None = None) -> tuple[list[np.ndarray], dict]: ...
        # obs: one normalized vector per sensor (own S_n + all S_k); info["state"]: global vector
    def step(self, actions: list[SensorAction]) -> tuple[list[np.ndarray], np.ndarray, bool, bool, dict]: ...
        # returns obs, rewards (shape N, Eq. 15), terminated (False), truncated (t == T), info
        # info["outcomes"]: list[TaskOutcome]; info["state"]; info["uav_energy_j"]
```

Read-only public attributes of `LinMECEnv`, valid after `reset` and updated by `step` (used by non-learning policies): `cfg`, `t` (slot index), `sensor_pos` (N,2) m, `uav_pos` (K,2) m, `task_sizes` (N,) bits, `task_deadlines` (N,) s, `battery` (N,) J, `uav_battery` (K,) J, `channel_gain` (N,K) linear |h_nk|^2.

Non-learning policy interface (`src/uavmec/baselines/`): `class Policy: name: str; def act(self, env: LinMECEnv, obs: list[np.ndarray], rng: np.random.Generator) -> list[SensorAction]`.

Modules with pure functions (unit-tested one equation at a time): `env/channel.py` (A-1), `env/tasks.py` (A-5, A-33), `env/noma.py` (Eq. 5-7, SIC and noSIC), `env/energy.py` (Eq. 2, 8, 10, 12), `env/local.py` (Eq. 1).

Metrics (`src/uavmec/eval/metrics.py`): success rate = successful tasks / all tasks; average latency over successful tasks; average sensor energy per slot in mW (energy per 1 s slot in mJ); per-mode counts; fail-reason histogram.

## 10. Learning code contract (stage R3, 2026-11-13)

Training hyperparameters live in `configs/train_lin2025.yaml` (NOT in the frozen env config `configs/lin2025.yaml`). Values the paper does not state are **A-23 (locked 2026-11-16 by the A-39 pilot, Section 6)**: 20,000 episodes for both MADDPG and MAPPO (our value, not the paper's; the provisional 10,000 came from the Fig. 4 axis), L = T = 10 steps per episode, one gradient update per env step after a warm-up of 1,000 transitions, Adam, soft-update tau 0.01, Gumbel-Softmax temperature 1.0 with straight-through hard samples, Gaussian exploration noise sigma 0.1 on the two continuous heads (linearly decayed to 0.01 over the first 50,000 env steps, i.e. the first 5,000 episodes; kept fixed when the episode count changed), MAPPO: clip 0.2, 10 epochs per update, GAE lambda 0.95, rollout of 32 episodes per update, same learning rates as MADDPG. Paper values (P): batch 320, actor lr 3e-4, critic lr 5e-5, buffer 2^17, gamma 0.9, actor hidden 128 + ReLU6, critic hidden 64 then 32 (W3 audit, Fig. 3).

Package `src/uavmec/agents/`:
- `common.py` (owner W7): `decode_actions(raw: np.ndarray, n_uavs: int, n_sub: int, fos: bool) -> list[SensorAction]` where `raw` has shape (N, (K+1) + M + 2) = [target one-hot (K+1) | subcarrier scores (M) | power_frac, bw_frac in [0,1]]; in FOS mode the local entry is never chosen. `ACTION_DIM(K, M) = K + 1 + M + 2`. `Actor(obs_dim, K, M, hidden=128)` torch module: 128-unit ReLU6 trunk, three heads (K+1 logits, M logits, 2 sigmoid), `forward(obs, explore, tau, fos) -> raw` using Gumbel-Softmax (hard, straight-through) on the two discrete heads.
- `maddpg.py` (owner W7): `MADDPG(n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int)`.
- `mappo.py` (owner W8): `MAPPO(n_agents, obs_dim, state_dim, K, M, cfg: dict, fos: bool, seed: int)`.
- Both implement the Learner interface used by `scripts/train.py` (owner W9):
  - `name: str`
  - `act(obs: list[np.ndarray], state: np.ndarray, explore: bool) -> list[SensorAction]` (caches the raw action for `observe`)
  - `observe(obs, state, rewards: np.ndarray, next_obs, next_state, done: bool) -> None`
  - `update() -> dict[str, float]` (called after every env step; returns {} when no update happened)
  - `state_dict() -> dict` / `load_state_dict(d) -> None` (networks, optimizers, RNG, replay or rollout buffer, step counters) so `--resume` continues exactly.
- noSIC variants are the same learners on `LinMECEnv(cfg, sic=False)`; FOS variants use `mode="FOS"` and `fos=True`.

## 11. Secondary analyses and result milestones (pre-registered 2026-11-18, before any run)

**Result milestones (HUMAN, 2026-11-18). Never delete or overwrite any of them:**
- **v1.0**: environment `lin-env-v1` (commit 27db5c1), training code 4dee668, the 75 runs, and the primary test evaluation `results/eval_test_2026-11-18/` (TE-065).
- **gate_fix**: the gate recomputed after the P-021 fix: `results/eval_test_2026-11-18_gate_fix/` (TE-066) and its clean-commit copy `results/eval_test_2026-11-18_gate_clean_96215d0/` (TE-069). This is the primary reproduction result: all four items FAIL.
- **v1.1**: a new environment version is created only if the assumption audit (S-2) finds a reading of the paper that is demonstrably more literal, and the HUMAN approves it. Then every run is retrained and evaluated into new folders; v1.0 and gate_fix stay as they are.

**S-1 Extended test evaluation (secondary; HUMAN priority P2).** Purpose: check whether the gate items 1 and 2 comparisons, which differ by less than 0.5 pp at 100 episodes, keep their sign with ten times more test episodes. Design, fixed now:
- Same 75 runs (`final.pt`), same script `scripts/evaluate_learned.py` at commit 96215d0, same settings as TE-065 (greedy, CPU only, Local_Computing paired on the same seeds) except: seeds 5000-5999 (`--seeds-start 5000 --n-episodes 1000`).
- Output: a new folder `results/eval_test_ext1000_<date>/` (and a Drive copy); never written into the v1.0 or gate_fix folders.
- Reported: the same gate.json items and summary.csv, labelled "secondary (S-1), 1000 test episodes". The per-seed standard deviation over the 5 training seeds (Table 2) is the uncertainty reported for every N = 8 mean.
- Use: S-1 never replaces or changes the primary result (gate_fix). If an S-1 item differs from the primary item, both are reported side by side and the difference is attributed to sampling of test episodes. No training, environment, or protocol change may follow from S-1.

**S-2 Assumption audit (HUMAN priority P0).** Read-only re-reading of Lin et al. (R-1) for the assumptions that set how hard offloading is: A-1 (channel gain), A-2 (noise power), A-3 (bandwidth per subcarrier), and the UAV computing model (UAV CPU sharing, queueing, computation time of offloaded tasks); also any other assumption found to affect offloading latency/success. For each: the exact paper text (page, equation, table), the current reading and its code location, and every alternative reading with a literal support in the paper. Output: `docs/lin2025_audit.md`. No code, config, or result change follows from S-2 without a separate HUMAN approval (P3).

**S-3 Sensitivity analysis (HUMAN priority P1).** Registered in detail after S-2 and before running: the list of alternative readings from S-2, the non-learning policies (Local_Computing, NearestUAVFullPower, and random offloading if available), validation seeds 2000-2099 only, metrics success/latency/energy at N = 8 and N in {2, 12}. Purpose: report how offloading difficulty depends on each assumption. It is never used to choose readings by closeness to the paper's learned-method numbers (Rule 4).

### S-3 detailed registration (2026-11-18, written after S-2 and before any S-3 code or run; HUMAN process approval 2026-11-18)

**Hypothesis (from S-2, `docs/lin2025_audit.md`, TE-072).** Offloading is much easier in `lin-env-v1` than in the paper (P-003) mainly because of readings that set link capacity. Each variant below changes ONE reading; S-3 measures how much each changes offloading difficulty for non-learning policies. S-3 does not decide which reading is "correct per the paper" (the paper does not give enough information for N-1, A-1, A-8), does not make any variant the default, and is never compared with Lin's learned-method numbers to choose a variant (Rule 4).

**Variants (all off by default; v1.0 behaviour unchanged).** B = `subcarrier_bw_hz` (250 MHz), group (k, m) = sensors offloading to UAV k on subcarrier m in a slot, f_n = `bw_frac` of sensor n, p_n = transmit power, h_n = |h_nk|^2 of sensor n to its own UAV.
- **V0 (reference)**: v1.0 exactly. B_n = f_n B; interference/SIC as A-8; noise 1e-10 W; distance-law gain (A-1); zero UAV compute time.
- **N1-seq (sequential depletion)**: within each group, sensors in increasing sensor index n; remaining R starts at B; B_n = f_n R; R <- R - B_n.
- **N1-prop (proportional rescaling)**: S = sum of f_j in the group; B_n = f_n B / max(1, S).
- **N1-eq (equal split, bound)**: B_n = B / |group| (ignores f_n).
  - **Equivalence check, registered now:** when every sensor in a group requests f = 1 (NearestUAVFullPower, GreedyLocalOrOffload when it offloads), N1-prop and N1-eq give identical B_n = B / |group|, and N1-seq gives B to the lowest index and 0 to the others. These identities are tested in the regression tests; RandomPolicy (f drawn in [0, 1]) is the policy that separates N1-prop from N1-eq, and S-3 reports them separately only where they differ.
- **A1-const (constant gain)**: h_n = 1e-5 for every link (Table 1 "Channel gain -50 dB" read as a bare constant).
- **A8-lit (literal Eq. 5)**: interference of j on n = h_n p_j (the gain of the decoded sensor n times j's power); chi_jn = 1 iff p_j > p_n (since h_n cancels, the order is by transmit power only; equal powers give chi_jn = 0, i.e. never cancelled); d_j = 1 iff R_j >= R_0 (A-7). Sensors are processed in decreasing p; I_n = sum_{j != n} (1 - chi_jn d_j) h_n p_j; gamma_n = h_n p_n / (I_n + sigma^2); R_n = B_n log2(1 + gamma_n). Under noSIC, A8-lit gives I_n = sum_{j != n} h_n p_j (nothing cancelled; this differs from V0 noSIC, which uses sum_{j != n} h_j p_j).
- **A3-total (total split)**: subcarrier bandwidth B = 250 MHz / 4 = 62.5 MHz (Sec 3 "B/M").
- **A2-dBm**: sigma^2 = 1e-13 W ("-100 dBm", convention only). **A2-psd**: sigma^2 = 1e-12 W (-174 dBm/Hz x 250 MHz, convention only).
- **UAV-cb (bound only, not a literal reading)**: offloaded task latency += C_n c_cyc / (f_uav / n_k), f_uav = 1.4 GHz (Table 1), c_cyc = 24.5 cycles/bit (our calibrated LOCAL value, A-33; the paper gives no UAV value), n_k = number of sensors offloading to UAV k in the slot (equal CPU sharing). Energy unchanged.
- The observation B_k stays the constant 1.0 in every variant (non-learning policies do not read it).

**Policies**: LocalComputing, NearestUAVFullPower, RandomPolicy, GreedyLocalOrOffload (existing code in `src/uavmec/baselines/policies.py`, unchanged); mode POS; SIC on. A8-lit is also run with SIC off for NearestUAVFullPower only. LocalComputing is run under every variant as a control: no variant touches local computing, so its per-seed results must be identical to V0 in all variants (a difference is a bug).

**Review notes (2026-11-18, before code):**
- NearestUAVFullPower and GreedyLocalOrOffload assign subcarriers round-robin per UAV (`_offload_all`), so a group (k, m) has more than one sensor only when more than M = 4 sensors offload to the same UAV. N1-* variants can therefore change these two policies only in such groups (mostly N = 8, 12); at N = 2 they are expected to have no effect for them. This is a property of the policies, reported as such, not a reason to change them.
- All offloading sensors of NearestUAVFullPower/GreedyLocalOrOffload use p = 1 W, so under A8-lit no sensor is ever cancelled for them (equal powers, chi = 0); RandomPolicy has distinct powers and exercises the SIC order.
- RandomPolicy uses the `rng` passed to `act`: S-3 seeds it as `np.random.default_rng(seed)` per validation episode and the env does not consume it, so RandomPolicy takes the same actions in every variant (paired comparison). A regression test checks that its action sequence is identical between V0 and one variant.
- N1-seq depends on the arbitrary sensor index order; it is reported as one rule among three, not as a preferred rule.
- Added 2026-11-18 after the code review, before any S-3 run: the A8-lit noSIC rows (NearestUAVFullPower) need a like-with-like reference, so V0 is also run with SIC off for NearestUAVFullPower at each N. The registered effect of A8-lit noSIC is its paired difference to V0 noSIC; the difference to V0 SIC on is also listed (column `reference`) for information only.

**Seeds and N**: validation seeds 2000-2099 (100 episodes, the same task/deadline streams for every variant and policy, A-36); N in {2, 8, 12}. Test seeds (5000-5999) are never used in S-3.

**Metrics** (per episode, per seed stored): success rate, mean latency over successful tasks (ms), mean energy over successful tasks (mW, A-34), fail reasons (A-19). **Effect of a variant** = paired difference to V0 over the 100 validation seeds, same policy and N: mean and 95% bootstrap CI (10 000 resamples over seeds, resampling RNG seed 0). A variant is reported as "changes offloading difficulty" for a policy/N if the 95% CI of the success difference excludes 0 and |mean difference| >= 1 pp; otherwise "no clear change". These are descriptive labels only.

**Implementation rules**: variants are selected through a separate config (`configs/s3_variants.yaml`, one named block per variant) passed explicitly; `configs/lin2025.yaml` and every default code path stay byte-for-byte v1.0. A regression test proves that V0 through the new code path gives results identical to v1.0 on seeds 2000-2004 for all four policies at N in {2, 8, 12}; tests for each variant formula (including the equivalence check above and A8-lit on a hand-computed 3-sensor group). Code marks every variant line with its ID. The run script writes to a new folder `results/s3_sensitivity_<date>/`: config of every variant, git commit + dirty flag, seeds, per-seed CSV, aggregate CSV with CIs, manifest.

**Bug rule (HUMAN, 2026-11-18)**: if an implementation error is found in a variant during or after the run, it is fixed with a regression test, logged (problemsAndFixes + trialAndError), and that variant is rerun on ALL 100 validation seeds for every policy and N it covers, into a new folder; never only the seeds with unfavourable results.

**Not allowed in S-3**: changing v1.0; choosing a default variant because it is closer to the paper; retraining; using validation results to claim the paper is reproduced; calling any variant "the paper's model" when the paper does not state the rule.

### S-4 Equivalence analysis of the learned methods (registered 2026-11-18, before computing it; HUMAN approval "làm 123")

- **Question**: are the learned methods at N = 8 equivalent in success rate within a practically negligible margin, rather than only "not separable"?
- **Data (no new evaluation)**: primary `results/eval_test_2026-11-18/per_run.csv` (100 test episodes per run); repeated on S-1 `results/eval_test_ext1000_2026-11-18/per_run.csv` as secondary. Unit of analysis: the training run (5 training seeds per configuration at N = 8).
- **Pairs**: the five N = 8 comparisons of gate items 1-2: POS_MADDPG_NOMA vs FOS_MADDPG_NOMA, POS_MADDPG_NOMA vs POS_MAPPO_NOMA, and each NOMA method vs its noSIC variant (POS_MADDPG, FOS_MADDPG, POS_MAPPO).
- **Test**: TOST with Welch's t (independent runs, unequal variances), alpha = 0.05 per side, i.e. the 90% CI of the difference in mean success (A - B, in pp). Margin delta = 1.0 pp: the same "practically meaningful" threshold fixed for S-3 before its run (TE-074). Note: this margin is chosen after the primary results were seen (F-2), so the analysis also reports, margin-free, the smallest delta for which equivalence would hold (max |90% CI bound|).
- **Output**: new folder `results/s4_equivalence_<date>/` (pairs CSV with means, stds, n, difference, 90% CI, t-values, TOST p, "equivalent within 1 pp" yes/no, smallest equivalence margin; manifest with git commit/dirty, input sha256). Descriptive: it does not change the gate result.

### S-5 Diagnostics of the learned policies' actions (registered 2026-11-18, before any run; HUMAN approval "làm 123")

- **Question**: do the trained MADDPG/MAPPO policies behave like the trivial NearestUAVFullPower heuristic (offload to the nearest UAV at full power and bandwidth), which would explain the saturation near 99%?
- **Runs**: the 15 Table 2 runs at N = 8 with SIC: POS_MADDPG_NOMA, FOS_MADDPG_NOMA, POS_MAPPO_NOMA x training seeds 0-4 (`final.pt` from Drive, copied to a new local folder under `results/`; no training).
- **Episodes**: validation seeds 2000-2099 only (never test seeds), greedy actions (explore = False), environment v1.0 (default, no S-3 variant), the same task streams for all runs and for NearestUAVFullPower (A-36).
- **Metrics per run** (over all sensor-slots): fraction offloaded; fraction offloaded to the nearest UAV; agreement with NearestUAVFullPower's target choice (local/UAV id); mean and distribution (deciles) of power_frac and bw_frac for offloaded tasks; fraction of offloaded tasks sharing a (UAV, subcarrier) group with another sensor; success/latency of the run vs NearestUAVFullPower on the same seeds (paired difference over seeds, 95% bootstrap CI, 10 000 resamples, RNG seed 0).
- **Reading rule (fixed now)**: the policies are called "close to the heuristic" for a run if target agreement >= 90% AND mean power_frac >= 0.9 AND mean bw_frac >= 0.9 for offloaded tasks; otherwise the deviations are described. Descriptive only.
- **Output**: new folder `results/s5_policy_diagnostics_<date>/` (per-run CSV, summary, manifest with git commit/dirty and sha256 of each final.pt used). The analysis script comes with a unit test of its metric functions.

### Future sensitivity analyses (listed, NOT registered, NOT approved)

- **FS-1 (A-43)**: cycle end as termination (no bootstrap) instead of truncation. Would need a code switch, a regression test showing v1.0 unchanged by default, and retraining, so it needs its own registration and HUMAN approval.

## 12. Environment lin-env-v1.1 (registered 2026-11-18, before any v1.1 code or run)

**Decision (HUMAN, 2026-11-18)**: P3 reopened with a new condition: accept the per-carrier constraint "sum of bandwidth fractions on each carrier <= 1" and record its enforcement as our assumption A-42 (not a rule confirmed by Lin). Steps 1 (this spec) and 2 (implementation and tests) approved; step 3 (pilot training) and step 4 (75 training runs) NOT approved yet.

**Definition**: lin-env-v1.1 = lin-env-v1 (v1.0) + A-42, nothing else. Every other assumption, value, calibration (c_cyc, kappa), observation, action, reward and seed range is unchanged. Purpose: an environment closer to the paper's text, to serve as the base of the extension. It is NOT expected to reproduce Lin's numbers: S-3 measured NearestUAVFullPower at 0.973 / 0.935 success (N = 8 / 12) under N1-prop, so learned methods will probably still be near saturation; this is reported, not tuned.

**Implementation contract**:
- `LinConfig` gets a field `bandwidth_sharing` with values `"independent"` (v1.0, default) and `"proportional"` (A-42). New config file `configs/lin2025_v1_1.yaml` = `configs/lin2025.yaml` + `bandwidth_sharing: proportional`. `configs/lin2025.yaml` is not edited; v1.0 stays the default everywhere (train.py, evaluate_learned.py, run_s3.py), and v1.1 is selected only with `--env-config configs/lin2025_v1_1.yaml`.
- Note: the new field appears in `dataclasses.asdict(cfg)`, so the config hash recorded by train.py for NEW v1.0 runs will differ from the hash of the existing 75 runs although the environment is identical; existing artifacts are not touched.
- Code lines marked `# A-42`. The S-3 code path (`s3_variant`) stays as it is.

**Acceptance checks for step 2 (all must pass before step 3 is proposed)**:
1. v1.0 unchanged: with `configs/lin2025.yaml` the frozen v1.0 per-episode snapshot (`tests/data/v1_reference_s3.json`) is reproduced exactly (4 policies, N in {2, 8, 12}, seeds 2000-2004).
2. v1.1 equals the S-3 N1-prop variant per episode (same seeds/policies/N): two independent implementations of A-42 must agree exactly.
3. LocalComputing per-episode results identical under v1.0 and v1.1.
4. Unit tests of the A-42 allocation: single sensor (B_n = f_n B), group with sum f <= 1 (unchanged), group with sum f > 1 (rescaled, sums to B), independence from sensor order.
5. train.py and evaluate_learned.py run end-to-end with `--env-config configs/lin2025_v1_1.yaml` (tiny smoke into the session scratchpad, a few episodes, not a result).
6. Full test suite and ruff clean.
7. Report (descriptive, validation seeds 2000-2099 only, never test seeds): the four non-learning policies on v1.1 at N in {2, 8, 12} vs v1.0 (output `results/v1_1_heuristics_<date>/`, with manifest).

**Step 3 pilot (registered now for later approval, not to be run before approval)**: POS_MADDPG_NOMA and POS_MAPPO_NOMA, N = 8, SIC, training seed 0, A-23 settings (20 000 episodes), v1.1; T1/T2 as A-39 (reported); validation success of the final policy vs NearestUAVFullPower on v1.1 (seeds 2000-2099, paired 95% bootstrap CI). The pilot result is input for the HUMAN's step 4 decision; it never changes A-42 or any value.

**Status (2026-11-18, step 2 done; TE-087)**: A-42 implemented (`LinConfig.bandwidth_sharing`, `proportional_bandwidth` in `src/uavmec/env/lin_env.py`, `configs/lin2025_v1_1.yaml`; uncommitted). Acceptance checks 1-7 pass; full suite 231 passed (rerun by the main agent), ruff clean. Extra guard: an `s3_variant` cannot be combined with `bandwidth_sharing: proportional` (ValueError), so the S-3 path can never silently ignore A-42. Step 3 (pilot) still needs HUMAN approval.

## 13. Test T-5 and environment lin-env-v1.2 (registered 2026-11-20, before any T-5 code or run)

**Decision (HUMAN, 2026-11-20, "Nhanh A - Reproduction")**: pre-register a test of one extra parameter, the extra link loss L (our assumption A-44), against Table 4 of Lin et al. (the only non-learning offloading evidence, test T-2). The choices below were fixed before any T-5 code was written.

**Parameter (A-44)**: extra link loss L in dB, applied uniformly to every sensor-UAV link: |h_nk|^2 = beta0 * 10^(-L/10) / (H^2 + d^2). beta0 stays -50 dB (Table 1 literal), the A-1 distance law is unchanged, noise stays A-2. Reading: an unstated extra loss in the link budget (for example antenna or implementation loss). It is NOT stated by Lin. It is equivalent to raising the noise by L dB. L = 0 is lin-env-v1.0.

**Test T-5, replay**: the Table 4 slot (Table 3 positions, sizes, deadlines, exact actions: UAV, carrier, bandwidth %, power %) is replayed in `LinMECEnv` (the real env code: one step, N = 8, K = 2, SIC, POS, current c_cyc and kappa), exactly as in T-2 (Section 5), under both readings: R1 = Table 4 literal (every offloader -> UAV1 at (30, 53)); R2 = text and Fig. 6 (UAV1 serves S0, S4; UAV0 at (77, 87) serves S3, S5, S6, S7). The T-2 replay script was not kept in the repository, so it is re-implemented in `scripts/run_t5.py`; as a check, at L = 0 it must reproduce T-2's 14/16 and the per-sensor outcomes (sim_success, match) of candidate `a_dist_percarrier` in `results/T2_offload_physics_2026-11-13/table4_replay.csv`. If it does not, T-5 stops and is reported.
- Grid: L from -10 dB to +20 dB in steps of 0.25 dB (121 values). Score per reading = number of the 8 sensors (including the 2 local ones) whose success/fail matches Table 4.
- Feasible set F = {L : score 8/8 under R1 AND 8/8 under R2}.
- Decision rule (mechanical): if 0 is in F -> no change, A-44 not adopted. If F is non-empty and excludes 0 -> adopt L* = midpoint of the largest contiguous interval of F (contiguous on the 0.25 dB grid), rounded to the nearest 0.5 dB (a tie at x.25 or x.75 goes up; clarification added 2026-11-20 before the run; if two contiguous intervals have the same length, the one with the lower L is used). If F is empty -> no change, reported.
- Descriptive only (never decides): the same replay with a path-loss exponent alpha in {2.0, 2.2, ..., 3.0} instead of L (distance law (H^2 + d^2)^(-alpha/2) times beta0, L = 0).

**Disclosure (Rule 4)**: before this registration the main agent ran an exploratory standalone probe (TE-100; not the env code, not registered, no stored artifact) that found all 6 offloading outcomes matching only when every link is roughly 5 to 8.5 dB weaker. The midpoint rule was chosen after seeing that range, so T-5 is a confirmation of a range already seen, not a blind test. The evidence is the 6 offloading sensors of one slot (weak). Table 4 has known inconsistencies (UAV assignment, A-31). A-44 is a reading of the gap, not a measured paper parameter.

**Definition**: lin-env-v1.2 = lin-env-v1 (v1.0) + A-44 (A-42 OFF, bandwidth_sharing independent), nothing else. Purpose: a reproduction branch. v1.0 and all its results stay unchanged as the reproduction milestone. Learned methods are NOT retrained on v1.2 (that needs separate HUMAN approval and runs on Colab, started by the HUMAN).

**Implementation contract (only if A-44 is adopted)**: `LinConfig` gets `extra_link_loss_db: float = 0.0` (default keeps v1.0 bit-identical), applied in the channel gain, code marked `# A-44`. New config `configs/lin2025_v1_2.yaml` = `configs/lin2025.yaml` + `extra_link_loss_db: <L*>`. `configs/lin2025.yaml` and `configs/lin2025_v1_1.yaml` are not edited. Guard: `extra_link_loss_db != 0` combined with an `s3_variant` raises ValueError (like the A-42 guard).

**Acceptance checks**: (1) the frozen v1.0 snapshot `tests/data/v1_reference_s3.json` is reproduced exactly; (2) v1.1 unchanged (its existing tests pass); (3) LocalComputing per-episode results identical under v1.0 and v1.2; (4) unit tests of A-44 (L = 0 identity; gain scales by 10^(-L/10)); (5) `train.py` and `evaluate_learned.py` smoke with `--env-config configs/lin2025_v1_2.yaml` into a scratch folder only (a few episodes, not a result); (6) full test suite and ruff clean.

**Baseline report (descriptive, validation seeds 2000-2099 only, never test seeds)**: LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload, POS, SIC, N in {2, 4, 6, 8, 10, 12}, on v1.2 and v1.0, with the paired v1.2 - v1.0 difference and a 95% bootstrap CI (10 000 resamples, RNG seed 0); plus NearestUAVFullPower with noSIC at N = 8. Output `results/v1_2_baselines_2026-11-20/` with a manifest (config, commit, git_dirty, seeds, timestamp, llm_client "none"), produced from a clean commit.

**Status (2026-11-20, TE-101 draft)**: T-5 run from commit 5acb60a (outputs re-checked byte-identical after a lint-only edit of `scripts/run_t5.py`): the L = 0 replay reproduced T-2 (14/16, same per-sensor outcomes); F = [5.0, 8.75] dB (16 grid values, one contiguous interval), score 8/8 under R1 and R2; 0 not in F; midpoint 6.875 -> **L* = 7.0 dB, A-44 adopted**. Descriptive alpha scan at L = 0: alpha 2.4 gives 8/8 under both readings, 2.0 and 2.2 give 7/8, 2.6 gives 6/8 and 5/8, 2.8 and 3.0 give 4/8 (`t5_alpha_descriptive.csv`; not used for the decision). Implemented in commit f4e8f0c (`LinConfig.extra_link_loss_db`, `configs/lin2025_v1_2.yaml`, guard against `s3_variant`); acceptance checks 1-6 pass (263 tests, ruff clean). Baseline report from the clean commit f4e8f0c (git_dirty false): `results/v1_2_baselines_2026-11-20/`. No existing assumption was replaced, so the "Replaced assumptions" list is unchanged.

## 14. Audit tests T-6, T-7, T-9, T-11, T-A1, T-A2, T-A8 (registered 2026-11-20, before any code or run)

**Approval (HUMAN, 2026-11-20)**: these seven tests, no training. NOT approved: any training or pilot, any change of an environment default, a new environment version, changing A-44 or any other adopted assumption, test seeds (5000+), LLM calls, push. Author contact is abandoned (TE-111), so the tests rely on the paper text, Table 4 and non-learning evidence only. Proposals come from `docs/repro_audit_env.md` Sections 1 and 8 and `docs/repro_audit_agent.md` Section 7.

**Common rules.** Seeds: validation 2000-2099 (100 episodes), never test seeds (the scripts refuse seeds >= 5000); T-6 and T-A2 are deterministic or analytic. Policies are non-learning, or fresh/stored learned actors (no weight update, no training, T-A1, T-A8). Mode POS and SIC on unless a test says otherwise. Bootstrap CI = 95% percentile bootstrap of the mean over episodes, 10 000 resamples, RNG seed 0. Every run writes a NEW folder `results/audit_<test>_2026-11-20/` (the script refuses an existing folder) with a manifest (config, git commit, `git_dirty`, seeds, timestamp, runtime, `llm_client` "none"), produced from a clean commit after the code commit. Environment defaults, `configs/lin2025*.yaml` and every existing result stay unchanged. The only code touching the environment is two NEW values of `LinConfig.bandwidth_sharing`, `"equal"` and `"sequential"` (the S-3 rules N1-eq and N1-seq, `allocate_bandwidth`), default unchanged; v1.0, v1.1 and v1.2 bit-identity is proved with the existing reference tests. Variants (bandwidth reading, L, sharing rule) are in-memory config overrides: `bandwidth_hz` (250e6 per carrier, A-3; 62.5e6 total split, S-3 A3-total), `extra_link_loss_db` (A-44), `bandwidth_sharing`. None of these tests may be used to change an assumption, a config default or a deadline; any such change needs its own registration and HUMAN approval.

### T-6 Joint Table 4 replay over bandwidth reading x sharing rule x extra loss L

- **Purpose.** Find out which (bandwidth reading, sharing rule, L) are consistent with Table 4 (the only non-learning offloading evidence, as in T-2 and T-5), and whether Table 4 can discriminate between them at all.
- **Procedure.** Re-run the T-5 replay (the Table 4 slot in `LinMECEnv`: Table 3 positions, sizes, deadlines, the exact actions; N = 8, K = 2, SIC, POS, c_cyc, kappa) under readings R1 (every offloader to UAV1 at (30, 53)) and R2 (UAV1 serves S0, S4; UAV0 serves S3, S5, S6, S7), using the T-5 gain injection (`channel_gain` = beta0 10^(-L/10) / (H^2 + d^2)). Grid: bandwidth reading B in {250 MHz per carrier (A-3), 62.5 MHz total split} x sharing rule in {independent (v1.0, B_n = f_n B), proportional (A-42), equal split (S-3 N1-eq, B_n = B / |group|), sequential (S-3 N1-seq, increasing sensor index, B_n = f_n R; it depends on an arbitrary order and is reported as one rule among four, not preferred)} x L from -10 dB to +20 dB in 0.25 dB steps (121 values) x reading in {R1, R2}: 1 936 replays. Score = number of the 8 sensors (2 are local and carry no link information) whose success/fail equals Table 4.
- **Control (stop rule).** The cell (250 MHz, independent) must reproduce `results/t5_table4_snr_2026-11-20/t5_scores.csv` exactly (all 121 L, both readings), hence F = [5.0, 8.75] dB. If not, T-6 stops and is reported.
- **Feasible sets.** Per cell: F_R1, F_R2 (8/8 under that reading), and F = F_R1 intersect F_R2 (8/8 under both, the T-5 definition). Reported per cell as the full list of L values, the contiguous intervals on the 0.25 dB grid and their sizes. Also the best score reached by any L when F is empty.
- **R1 (HUMAN): no cherry-picking.** T-6 may find many (B, L, rule) triples consistent with Table 4. No triple is ever selected because its success rate is near 85.63% or for any other reason; the WHOLE feasible region is reported, per bandwidth reading and per sharing rule. No midpoint rule, no "L*", no adoption in T-6.
- **Decision/report rule (fixed now).** T-6 is called non-discriminating when two or more cells have a non-empty F (or one cell has a non-empty F that spans more than one distinct contiguous interval, or when F_R1 and F_R2 of a cell are non-empty but disjoint). If the data cannot discriminate configurations, the conclusion is that the paper does not contain enough information to select them. If exactly one cell has a non-empty F, it is reported as "the only one of the 8 tested cells consistent with Table 4", with the caveat that it rests on 6 offloading sensors of one slot and on a table with known inconsistencies (A-31). In every case, no assumption (A-3, A-42, A-44) is replaced or changed on the basis of T-6.
- **Outputs.** `t6_scores.csv` (cell, L, score_R1, score_R2), `t6_feasible_region.csv` (one row per cell: the sets and intervals), `t6_summary.json`, `manifest.json`, and the per-sensor replay rows of every feasible or best-score point.
- **May NOT be used for**: choosing or tuning B, L or a sharing rule; calibration against any learned number; claiming that a cell is "the paper's model".

### T-7 Oracle-ceiling consistency check (necessary condition, not calibration)

- **Definitions (HUMAN).** C_oracle = the maximum success achievable in the environment (upper bound over all policies, same metric definition and evaluation conditions); S_Lin = success reported by Lin. A necessary consistency condition is C_oracle >= S_Lin.
- **Oracle (this registration).** Per task (sensor n, slot t, on the environment's own task and channel draws), oracle success = local computing succeeds (T^l <= D_n) OR, for some UAV k, offloading alone on a carrier at full power p_max and full carrier bandwidth B succeeds: R*_nk = B log2(1 + g_nk p_max / sigma^2) >= R_0 and C_n / R*_nk <= D_n. The oracle ignores the energy condition. C_oracle(N) = mean oracle success over the validation episodes and slots (10 slots per episode).
- **Why it upper-bounds every policy (argued here, tested in `tests/test_audit.py`).** For any policy and any task: (a) if it computes locally, its outcome is the oracle's local option, except that the battery condition can only make it fail; (b) if it offloads to UAV k with p <= p_max and bandwidth B_n, then every sharing rule here gives B_n <= B (independent f B <= B; proportional, equal and sequential only reduce a share), and interference is >= 0, so SINR <= g_nk p_max / sigma^2 and, by monotonicity, R_n <= R*_nk; success needs R_n >= R_0 and C_n / R_n <= D_n, which then imply R*_nk >= R_0 and C_n / R*_nk <= D_n; decoding under A-7 is R_n >= R_0, implied too; dropping the energy condition only relaxes. So success of any policy implies oracle success on the same task, pointwise, hence C_policy <= C_oracle. The task stream does not depend on actions (the env RNG is not consumed by actions), so the comparison is paired; a unit test checks it with random policies.
- **Criterion (HUMAN).** C_oracle(N = 2) >= 0.98 (Lin reports FOS about 100% and POS_MADDPG about 99.6% at N = 2, Fig. 5a digitized, with about 1 pp allowance for reading the figure). Pass iff the point estimate is >= 0.98; the 95% bootstrap CI is reported, and a configuration whose CI contains 0.98 is labelled "borderline".
- **Not calibration.** It is a necessary consistency check: it is never used to tune B, L or deadlines until they match. Passing does not prove the environment is correct; it only excludes configurations in which even an oracle cannot reach the minimum required level. v1.2 is expected to fail (audit ceiling about 0.976); that is evidence to investigate, NOT a reason to change A-44 or any assumption automatically.
- **Grid.** N = 2 (criterion) and N in {4, 6, 8, 10, 12} (descriptive: C_oracle(N) against Lin's Fig. 5a values, necessary condition C_oracle(N) >= S_Lin(N) - 0.01), validation seeds 2000-2099. Configurations: v1.0 (250 MHz, L = 0), v1.2 (250 MHz, L = 7), the complete (B, L) grid of T-6 (2 x 121 pairs; the oracle does not depend on the sharing rule), and a pass/fail map of the T-6 feasible region (each feasible cell and L). No configuration is picked; the map lists pass and fail for all of them.
- **Outputs.** `t7_oracle_by_config.csv` (B, L, N, C_oracle, CI lo, CI hi, pass, borderline), `t7_pass_map_feasible_region.csv`, `t7_summary.json`, `manifest.json`.

### T-9 Signature consistency scan with non-learning policies

- **Signatures from the paper (consistency check only; HUMAN R2).** (S2) success falls by at least about 20 pp from N = 2 to N = 12 (Lin Fig. 5a: POS_MADDPG 99.6% to 71.2%, FOS 100% to 64.1%); (S3) SIC improves success by at least about 15 pp (Table 2: 85.63% vs 59.82% POS_MADDPG; 60.88% vs 42.11% FOS). They judge whether a model reproduces the corresponding behaviour. They must NOT be used as an objective to optimise environment parameters.
- **Procedure.** For a list of configurations, NearestUAVFullPower and GreedyLocalOrOffload (and the oracle for S2 only; the oracle has no interference, so S3 is undefined for it), N in {2, 4, 6, 8, 10, 12}, SIC and noSIC, 100 validation episodes. Drop = S(N = 2) - S(N = 12) with SIC (pp); SIC gain = S_SIC(N = 8) - S_noSIC(N = 8) (pp). Each configuration and policy gets two flags (drop >= 20 pp; SIC gain >= 15 pp). Reported: which configurations show each signature; nothing is optimised.
- **Configurations (decided now, before any T-9 run).** v1.0, v1.2, and the T-6 feasible configurations: every (B, sharing rule, L) in F. Budget about 1 CPU-hour (niced, 2 threads). The cost per configuration is measured on v1.0 before the full run; if (cost per configuration) x (number of configurations) is within 1.2 CPU-hours, ALL feasible points are run; otherwise a registered, unbiased subset is run: for each cell with a non-empty F, the lowest L, the grid point nearest the centre (ties to the lower L) and the highest L of its largest contiguous interval, plus v1.0 and v1.2, and the rest is reported as "not run". The choice depends only on |F| and the measured cost, never on any result. The actual runtime is recorded.
- **Outputs.** `t9_signatures.csv` (config, policy, S at each N, noSIC at each N, drop, SIC gain, flags), `t9_summary.json`, `manifest.json` with measured runtime.
- **May NOT be used for**: selecting a configuration because it shows the signatures, tuning B or L, claiming the paper is reproduced, or replacing an assumption. Learned numbers of Lin are used only as the thresholds above, as an audit consistency screen (HUMAN approval 2026-11-20).

### T-11 Sharing-rule scan at fixed B and L (non-learning)

- **Procedure.** On v1.2 (250 MHz per carrier, L = 7 dB) with `bandwidth_sharing` in {independent (= v1.2), proportional (A-42), equal, sequential}: LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload, POS, SIC on, N in {2, 4, 6, 8, 10, 12}, validation seeds 2000-2099; NearestUAVFullPower and GreedyLocalOrOffload also with noSIC. Metrics success, latency, energy (as `results/v1_2_baselines_2026-11-20/`).
- **Check (stop rule).** The independent rows must equal `results/v1_2_baselines_2026-11-20/per_seed.csv` for the same policies, N and seeds exactly. LocalComputing must be identical under all four rules.
- **Report.** Descriptive paired differences (rule minus independent) with a 95% bootstrap CI per policy and N. Purpose: bound how much of Lin's load dependence (S2) the sharing rule alone can create (extends F-3 and F-10 to v1.2). No rule is preferred; N1-seq is order dependent.
- **Outputs.** `t11_per_seed.csv`, `t11_summary.csv`, `manifest.json`.

### T-A1 Fresh (untrained) actors versus Lin's Fig. 4 start points (no training)

- **Procedure.** Freshly initialised learners with the same code and A-23 settings as training (`MADDPG`, `MAPPO`; no update step, no replay), init seeds 0-4, acting with the training-time exploration as at the start of training (`explore = True`: Gumbel-Softmax samples and, for MADDPG, Gaussian noise sigma 0.1; MAPPO samples its policy). Methods POS_MADDPG, FOS_MADDPG, POS_MAPPO (N = 8, SIC), on v1.0 and v1.2, 100 validation episodes per init seed. Metrics: success, latency, energy, offload fraction, mean power and bandwidth fraction, and the Fig. 4a reward equivalent R = 10 (4 SR - 1) (Eq. 15 with +3 / -1, the spec's own conversion 10 x 2.43 = 24 at 85.63%).
- **Comparison (descriptive, no decision).** With Lin's Fig. 4a first points from `docs/data/lin2025_digitized.csv`: POS_MADDPG 22.3, FOS_MADDPG 7.5, POS_MAPPO 17.7 reward per episode, visual estimates with recorded uncertainty +-1.0 reward (the digitized rows are labelled "reward per episode (sum of 10 slots?)": the conversion is an assumption of this test). The table lists the difference and whether it lies within the digitization uncertainty. No environment is chosen or rejected by this test. Both are untrained, so it says nothing about learning.
- **Outputs.** `ta1_fresh_actors.csv`, `ta1_summary.csv`, `manifest.json`.

### T-A2 Implied mean transmit power from Table 2 (analytic, no run beyond a deadline statistic)

- **Procedure.** From Table 2 (FOS_MADDPG_NOMA 4.195 mW / 8.11 ms; POS_MADDPG 5.68 mW / 7.48 ms; POS_MAPPO 11.41 mW / 12.50 ms; Local 18.76 / 18.76) compute the implied power under A-11 (e0 = p T0) and its rejected alternatives (O2 = p x slot, 1 s; O3 = p x D_n, with E[D_n | success] measured for NearestUAVFullPower on v1.0 and v1.2, N = 8, validation seeds), with energy averaged over successful tasks (A-34). FOS offloads all tasks, so p_implied = energy / latency under O1. For POS methods the ratio is a latency-weighted mean of the local "power" (1 W by C-2) and the offload power; p is reported as a function of the latency-weighted local share w in {0, 0.25, 0.5, 0.75} and as an upper bound p <= energy/latency. Compare the implied power with the power fractions of Table 4 offloaders (31.1% to 99.9%).
- **Statement required in the report (HUMAN R3).** The 0.517 W inference depends on the energy assumption e0 = p T0 (A-11) and on averaging over successful tasks (A-34). It is conditional evidence, not a power value confirmed by the authors. A different energy formula gives a different power.
- **Outputs.** `ta2_implied_power.csv`, `ta2_summary.json`, `manifest.json`.

### T-A8 Gaussian-noise sweep of stored actors (no training)

- **Procedure.** Every stored `final.pt` of an N = 8 run under `results/` (found by manifest: `n_sensors` = 8), de-duplicated by sha256 (duplicates listed), evaluated greedily on its own training environment (v1.0 or v1.1 config from its manifest; SIC flag and POS/FOS mode from its manifest), validation seeds 2000-2099, weights never updated. Gaussian noise of standard deviation sigma in {0, 0.1, 0.3, 0.5, 0.7, 1.0} is added to the continuous outputs (power and bandwidth fractions) and clipped to [0, 1]; discrete heads stay greedy (argmax). Noise RNG seeded per (run, sigma, episode). Metrics: success, latency, energy, local fraction, mean power and bandwidth fraction of offloaded tasks.
- **Report.** Per run and per method (mean over runs). Descriptive only; it shows how far stored actors tolerate perturbation of power and bandwidth and what mean fractions result, and no actor or environment is changed.
- **Outputs.** `ta8_runs.csv` (the list of checkpoints with sha256, method, environment), `ta8_noise_sweep.csv`, `ta8_summary.csv`, `manifest.json`.

### Addendum 2026-11-21 (registered before any audit run; HUMAN approval 2026-11-21)

Written after an external review of the environment (TE-113) and before any T-6..T-A8 run. Same common rules as above (validation seeds 2000-2099, new output folder, manifest, clean commit, no default change, nothing here can change an assumption).

- **T-9 pre-registered prediction (P-SIC).** In addition to the S3 flag, T-9 reports the SIC gain at N = 8 (`sic_gain_pp`, already defined above) grouped by sharing rule (min, max, mean per rule and policy). Prediction, written now: **for every T-9 configuration with `bandwidth_sharing` = independent and both heuristic policies, sic_gain_pp <= 5 pp.** The summary states whether the prediction holds and lists every violating configuration. The source of the prediction (an external exploratory sweep of 24 independent configurations) is disclosed; this is a confirmation of a claim seen before, not a blind test. Whether the SIC gain separates the independent rule from the other rules is reported descriptively; no rule is chosen by it.
- **T-12 C/D consistency check (report only).** Required rate C_n / D_n of the 8 Table 4 tasks (Mbit/s; `scripts/run_t5.py` SENSORS) versus the environment's task generator (A-5 sizes, A-33 deadlines; it does not depend on B, L, sharing rule or policy): all tasks of N = 8, seeds 2000-2099, 10 slots (8 000 tasks), drawn with `sample_tasks` from the env's own reset RNG. Reported: Table 4 values, min, max, max/min ratio, Spearman corr(C, D); env quantiles (p1, p5, p25, p50, p75, p95, p99), max/min-type spread p99/p1, fraction below R_0 = 10 Mbit/s and above 200 Mbit/s for both; two-sample Kolmogorov-Smirnov statistic and p-value (scipy `ks_2samp`, two-sided, exact method where available). It is a consistency check only: it is NOT used to choose a deadline law, a configuration or any value, and it does not reopen A-33 (T-1's Local evidence, and the HUMAN's 2026-11-21 decision to record the deadline-law issue as a threat to validity rather than test it). Outputs `t12_cd.csv`, `t12_summary.json`, `manifest.json`.
- **T-13 energy-headroom diagnostic (report only).** Supports a limitation statement for the report (HUMAN 2026-11-21: the energy conditions of Eq. 15 may never bind). Policies LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload, POS, SIC, N in {8, 12}, on v1.0 and v1.2, validation seeds 2000-2099. Per episode: max over sensors of the fraction of the initial battery spent, max over UAVs of the same, and the number of tasks failing for energy (`fail_energy`). Reported per configuration: max and mean over episodes of both fractions, total `fail_energy`. Statement rule (fixed now): if `fail_energy` = 0 everywhere, the report says the energy branches of Eq. 15 never triggered in these runs (not that they cannot trigger in general). Outputs `t13_energy.csv`, `t13_summary.json`, `manifest.json`.

### T-15 Power control under carrier sharing (registered 2026-11-21, before any T-15 code or run; HUMAN approval 2026-11-21)

- **Question.** Do the stored learned agents lower their transmit power when they share a carrier (where, under SIC, a sensor with the stronger channel can gain by dropping below its partner's received power and being decoded last), or do they keep near-full power as when alone? Background: P-028 (full power is NOT always optimal under SIC when sharing), F-11 (sharing is rare: 1.3-2.9% of sensor-slots), T-A8 (stored actors' mean power fraction 0.85-1.0).
- **Disclosure (Rule 4).** Parts B, C and D below were computed before this registration, in exploratory form, by the external reviewer (best-response fractions 26.5-28.6% below 0.85, median 0.98-1.00; MU5 at its Table 4 power 58.5 Mbit/s vs about 96.2 Mbit/s at its best response) and by the main agent in a scratch run (RandomPolicy on v1.0, FOS N = 8: SIC 0.8126 vs noSIC 0.7153; N = 12: 0.7908 vs 0.6531; POS N = 8: 0.7540 vs 0.7084). They are recomputed here only to give the numbers stored artifacts; they are descriptive, not confirmations. **Part A has not been computed by anyone** and is the only new evidence.
- **Common rules.** Validation seeds 2000-2099, N = 8 unless stated, no training, no weight update, no LLM, no environment default changed, nothing here can change an assumption. Output folder `results/audit_t15_2026-11-21/` from a clean commit, with manifest.
- **Group rates (exact, Eq. 5-7).** Groups are (UAV k, subcarrier m) as in the code; there is no cross-group interference, so the rate of sensor i in its group depends only on the group's received powers rx_j = |h_jk|^2 p_j p_max, the bandwidths B_j actually allocated in the slot (recovered from the outcome, B = R / log2(1 + SINR), so any sharing rule is covered), noise sigma^2 and SIC on/off. Best response (BR) of i: the power fraction p in the grid {0.01, 0.02, ..., 1.00} that maximises R_i with all other actions fixed (ties to the higher p); it maximises i's own rate, not success or the team reward. Stop rule: the recomputed rate at the actual action must equal the env outcome (relative error <= 1e-9), otherwise the part stops.
- **Part A (primary, new): stored actors.** The unique N = 8 checkpoints of T-A8 (same discovery and de-duplication), each on its own training environment (manifest config, SIC flag, POS/FOS mode), greedy (`explore = False`, no noise). For every offloading sensor-slot: alone (only member of its group) or shared (group size >= 2). Per run and per method (pooled over runs): counts, fraction shared, mean power fraction alone and shared, difference shared - alone with a 95% cluster bootstrap CI (resampling episodes, 10 000 resamples, RNG seed 0); for shared sensors: fraction with BR < 0.85, median BR, mean and median rate ratio R(BR) / R(actual), fraction with |p - BR| <= 0.05; for shared groups: fraction in which the received-power order differs from the channel-gain order (order inversion, i.e. a stronger-channel sensor decoded after a weaker one). Noise-free SIC methods only for the BR columns' interpretation; noSIC runs are reported too (under noSIC the decoding order does not matter).
- **Reading rule for Part A (fixed now).** For a method, "stored agents lower power when sharing" iff the pooled mean difference (shared - alone) is < -0.05 AND the upper CI bound is < 0. Otherwise: "no evidence that stored agents lower power when sharing". If a method has fewer than 30 shared sensor-slots in total, it is labelled "too few shared events" and no reading is given.
- **Part B (seen; descriptive): best response on the environment's geometry.** Configs v1.0 (L = 0) and v1.2 (L = 7 dB); N = 8; every slot of every validation episode; every ordered pair (n, j), n != j, both on the UAV with the larger gain for n, same carrier, bandwidth fraction f in {1.0, 0.45} for both (B_n = f B), partner at p_j = 1.0, SIC; BR of n over the grid. Reported: fraction BR < 0.85, median BR, median and mean of R(BR) / R(p = 1).
- **Part C (seen; descriptive): Table 4 sensors.** The Table 4 slot as in T-5/T-6 (`table4_replay` setup), readings R1 and R2, L in {0, 7} dB, 250 MHz per carrier, independent sharing. For each offloading sensor: group size, Table 4 power, actual rate, BR, rate at BR, ratio.
- **Part D (seen; descriptive): RandomPolicy SIC vs noSIC.** v1.0 and v1.2, POS and FOS, N in {2, 4, 6, 8, 10, 12}: success with SIC, without SIC, gap (pp).
- **Outputs.** `t15_a_runs.csv`, `t15_a_by_method.csv`, `t15_a_events.csv`, `t15_b_geometry.csv`, `t15_c_table4.csv`, `t15_d_random.csv`, `t15_summary.json`, `manifest.json`.
- **May NOT be used for**: changing an assumption, choosing a configuration, or claiming that Lin's agents were under-trained (the paper's agents are not available; Part C describes one slot of Table 4 only).

### Order, stop rules and reporting

Registration commit (this section only), then test-first code (each test run and seen to fail before the implementation), ruff, code commit, then every run from that clean commit. If any stop rule above triggers, the affected test stops and is reported; no reinterpretation. Results go to `docs/findings.md` as F-13 with artifact paths and sha256, with an explicit statement of what the tests do NOT show. No push.

## 15. Environment env-v3.1 and the non-learning rho sweep (registered 2026-11-30, before any v3.1 code or run)

**Approval (HUMAN, 2026-11-30)**: start of plan stage R5 (TE-118, TE-119; supervisor confirmation reported by the HUMAN). Design source: `docs/extension_design.md` Section 10. This section must be approved by the HUMAN as written before any v3.1 code is written. NOT approved by this section: training, pilots, LLM calls, priority classes (env-v3.2), test seeds (5000+), any change to v1.0/v1.1/v1.2 defaults or results, push.

**Status of this environment.** env-v3.1 is an **extension** designed by us, not a reproduction. It drops Lin's statement that UAV computation time is negligible (P: Section 3.1). Its numbers are never compared with Lin's published numbers and never mixed with the reproduction results. Base: lin-env-v1.2 (tag `lin-env-v1.2`, f4e8f0c): A-44 L = 7 dB, `bandwidth_sharing` independent, every other assumption and calibrated value unchanged (c_cyc = 24.5, kappa = 1.0009e-27), N = 8, K = 2, M = 4, POS, SIC.

### 15.1 New assumptions (extension only; never active in v1.x)

| ID | Design name | Assumption |
|---|---|---|
| A-46 | E-1 | **UAV compute budget.** An offloaded task must also be computed on its UAV: processing time `p_n = C_n * c_cyc / f_c`, with the sensor's c_cyc = 24.5 cycles/bit (C-1; the paper gives no UAV value) and one CPU of rate `f_c` per UAV (same for every UAV). Offload energy is unchanged (the sensor only transmits, Eq. 8, A-11); UAV compute energy is not modelled. |
| A-47 | E-8 | **Scheduler on each UAV.** A task enters UAV k's queue at its arrival time `a_n = T^0_n = C_n / R_n` (all tasks are generated at the slot start) only if its communication succeeded (decoded / R_n >= R_0, T^0_n <= D_n, offload energy available). The CPU serves queued tasks one at a time, non-preemptively, work-conserving, in EDF order (earliest D_n first; ties by sensor index). **Discard rule:** when a task would start at time s with `s + p_n > D_n`, it is dropped without using the CPU. A task succeeds iff it completes at `c_n <= D_n`; its latency is `c_n` (transmission + waiting + processing). Failure label `"compute"` (new; priority decode/rate > deadline > compute > energy, extends A-19). Queues are empty at each slot start (deadlines <= 50 ms, slot 1 s; no carry-over). |
| A-48 | E-9 | **CPU rate as the only load knob.** `f_c(rho) = Dbar / (K * rho)`, `Dbar` = mean over slots of the per-slot demand `sum_n 1[T^l_n > D_n] * c_cyc * C_n / D_n` (design 2.1; cycles/s), estimated on calibration seeds 1000-1099 (N = 8, 10 slots each, tasks from the env's own reset RNG). Levels rho in {0.8, 1.2, 1.6, 2.0}. f_c differs from Table 1's 1.4 GHz (which stays as `f_uav_hz`, unused). |
| A-49 | E-10 | **UAV load feedback in the observation.** For each UAV k, two features from the previous slot: `arrivals_k / N` (tasks that entered k's queue) and `missed_k / max(1, arrivals_k)` (queued tasks dropped or late). Zeros in the first slot of an episode. Appended to every UAV block S_k of every sensor's observation and of the critic state, for every method. No RNG draws. |

These rows are added to Section 6 with this section as reference. Each is marked `# A-46` ... `# A-49` in code.

### 15.2 Upper bound UB-0 (per slot, exact MILP)

For each slot, from the env state (positions, gains with A-44, C_n, D_n):
- Local value `l_n = 1[T^l_n <= D_n]`.
- Interference-free best rate to UAV k: `Rmax_nk = B_m log2(1 + |h_nk|^2 p_max / sigma^2)` (full power, full carrier, no co-channel user); `t_nk = C_n / Rmax_nk`. Eligibility `e_nk = 1[Rmax_nk >= R_0 and t_nk + p_n <= D_n]`.
- Binary `x_nk` (k = 1..K), `x_nk <= e_nk`, `sum_k x_nk <= 1`.
- EDF feasibility with common release 0 on each UAV: for every j and k, `sum_{i : (D_i, i) <= (D_j, j)} p_i x_ik <= D_j + M_big (1 - x_jk)`, `M_big = sum_i p_i`.
- Objective: maximise `sum_n [ l_n (1 - sum_k x_nk) + sum_k x_nk ]` (number of successful tasks). Solved with `scipy.optimize.milp`; UB-0 success of the slot = optimum / N.
- Why it is an upper bound (stated in the code docstring): in env-v3.1 an offloaded success needs R_n >= R_0 with R_n <= Rmax_nk, completes no earlier than T^0_n + p_n >= t_nk + p_n, and the set of tasks completed on time on one CPU with releases >= 0 is EDF-feasible with common release 0. Energy is never binding (T-13) and is ignored. So every policy's slot success <= UB-0.

### 15.3 Non-learning policies

Existing (unchanged code): LocalComputing, RandomPolicy, NearestUAVFullPower, GreedyLocalOrOffload. New:
- **LoadAwareGreedy (decentralised; uses only the own task, the own distances and A-49 features)**: local if T^l_n <= D_n; otherwise UAV `argmin_k [ arrivals_k / N + missed_k + d_nk / d_diag ]` (d_diag = area diagonal; ties to the lower k), subcarrier = own index mod M, full power, full bandwidth.
- **InformedEDFGreedy (informed, centralised reference; reads global state)**: locally feasible tasks stay local; the others in EDF order; each is tentatively added to each UAV with an estimated arrival `t_nk` (full power, full carrier, interference ignored; subcarrier = the least used on that UAV) and the A-47 schedule of that UAV is simulated; the task goes to the UAV where all its already accepted tasks and itself finish on time, choosing the earlier completion; if none, it stays local (and fails). Labelled "informed" in every table.

The best heuristic at a rho level is the policy with the highest mean success there, informed policies included (a conservative gate).

### 15.4 Implementation contract

- `LinConfig`: `uav_compute_hz: float | None = None` (None = v1.x behaviour, bit-identical; A-46/A-47 off) and `uav_load_obs: bool = False` (A-49). Guards: both raise ValueError with an `s3_variant`; `uav_load_obs` requires `uav_compute_hz`.
- Pure functions, unit-tested: `src/uavmec/env/uav_compute.py` (`edf_schedule(arrival, proc, deadline) -> completion, served`), `src/uavmec/eval/upper_bound.py` (`ub0_slot(...)`).
- Configs: `configs/lin2025_v3_1.yaml` = v1.2 + `uav_load_obs: true`; `uav_compute_hz` is supplied per rho level from the calibration artifact (15.5 step 1); after step 1 the four values are written into `configs/lin2025_v3_1_rho{08,12,16,20}.yaml` in a separate commit before step 2.
- Scripts (refuse seeds >= 5000 and existing output folders; manifest with config, config sha256, git commit, git_dirty, seeds, timestamp, runtime, `llm_client` "none"; run from a clean commit): `scripts/v3_1_rho_calibrate.py`, `scripts/run_v3_1_sweep.py`.
- Local resources: parallel workers allowed (HUMAN 2026-11-30); the sweep script checks available RAM before starting and keeps at least 1 GB free; niced.

### 15.5 Procedure

1. **Calibration (closed form, no policy):** `Dbar` and the four `f_c` from seeds 1000-1099. Output `results/v3_1_rho_calib_<date>/` (`f_values.json`, per-slot demand quantiles, manifest).
2. **Sweep (validation seeds 2000-2099, 100 episodes x 10 slots, N = 8):** for each rho level, the six policies of 15.3 and UB-0 on the same seeded task streams (A-36). Output `results/v3_1_sweep_<date>/`: `per_episode.csv`, `summary.csv`, `gate.json`, `rho_realised.csv` (per-slot rho_cpu on these seeds: mean, p10, p90), `manifest.json`.
3. **Reported per policy and level:** success, mean latency of successful tasks, energy (A-34), fail-reason counts (decode/rate, deadline, compute, energy), UAV CPU busy time per slot, load split between the UAVs.

### 15.6 Exit gate (fixed now)

Per rho level: `gap = mean_ep(SR_UB0) - mean_ep(SR_best)` with `best` the heuristic with the highest mean success; 95% CI of the paired per-episode difference (percentile bootstrap, 10 000 resamples, RNG seed 0). A level passes iff `gap >= 5.0 pp` and the CI lower bound > 0. **Gate passes iff at least 2 of the 4 levels pass.** DRL (R6) is proposed only at passing levels. If the gate fails, the result is reported and stage R5 stops; nothing is re-tuned toward passing (the HUMAN decides what follows). The gap is a necessary condition for learning to help, not evidence that it will.

### 15.7 Acceptance checks and stop rules

1. With `uav_compute_hz = None` and `uav_load_obs = False`: `tests/data/v1_reference_s3.json` reproduced exactly; existing v1.1 and v1.2 tests pass.
2. LocalComputing per-episode results identical between v3.1 (every rho level) and v1.2 (design 7.3 e).
3. Continuity: with `uav_compute_hz = 1e18`, NearestUAVFullPower per-episode success equals v1.2 exactly on 20 validation episodes.
4. `edf_schedule` unit tests (hand-computed cases: idle gaps, ties, discard rule) and env tests for the `"compute"` label and A-49 features (first slot zeros; values after a hand-built slot).
5. UB-0 equals brute force (all (K+1)^N assignments with the EDF test) on 200 random instances with N <= 6.
6. **Stop rule during the sweep:** if any policy's success count in any slot exceeds UB-0 for that slot, the sweep stops and the case is reported (bug in env or bound).
7. Full test suite and ruff clean before the code commit; runs only from the clean code commit.

**Order.** Registration commit (this section and the Section 6 rows only); HUMAN approves the text; test-first code (tests seen failing first); code commit; step 1; config commit; step 2; F-16 in `docs/findings.md` with artifact sha256 and what the results do NOT show; report at the gate.

**Status (2026-11-30, TE-122)**: code commit 3b04575 (339 tests, ruff clean; acceptance checks 1-5 and 7 as tests), configs commit 8b86276. Step 1: Dbar = 9.72e9 cycles/s, f_c = 6.08 / 4.05 / 3.04 / 2.43 GHz. Step 2 from clean 8b86276: stop rule not triggered; **exit gate FAILED** (0 of 4 levels; gap to InformedEDFGreedy 0.30-0.89 pp; F-16). Per 15.6, stage R5 stops here; nothing is re-tuned; the HUMAN decides what follows. Implementation reading recorded: LoadAwareGreedy uses the A-49 miss fraction as `missed_k`.

## 16. Direction (c): N-sweep audit and compact DRL runs (registered 2026-11-30, before any code or run of this section)

**Approval (HUMAN, 2026-11-30, TE-126)**: direction (c) (plan Section 2b), with the decentralised heuristics, the N-sweep N in {8, 16, 24, 32} and mandatory compact DRL runs. NOT approved by this section: push (needed for Colab; own approval), LLM calls, any change of an existing environment default, config or result, priority classes. Everything below is descriptive measurement; no environment value is calibrated here.

### 16.1 Regimes and scaling with N

K = 2, M = 4, POS, SIC, v1.2 link budget (A-44) in every regime; N in {8, 16, 24, 32} (carrier contention grows with N because K M = 8 is fixed).
- **R-A lin-env-v1.2**: `configs/lin2025_v1_2.yaml` (no UAV compute, Lin's battery).
- **R-B env-v3.1 at rho = 1.6**: `configs/lin2025_v3_1_rho16.yaml` with `uav_compute_hz = f_c(N) = 3037877644.5754967 * N / 8` (A-48 at N = 8, scaled with N because the demand Dbar is a sum of i.i.d. per-sensor terms, so rho stays 1.6 in expectation).
- **R-C env-v3.2e at eta = 0.05, rho = 1.6**: as R-B plus `sensor_energy_budget_j = 0.05 * 0.195574077146875` J per sensor (E_ref of F-17; per sensor, so independent of N).

### 16.2 Bounds
- R-A: UB-0 with zero processing time (`ub0_arrays` with f_c = inf): valid because v1.2 has no UAV compute time; per slot.
- R-B: UB-0 (Section 15.2), per slot. R-C: UB-H (extension design 11.3), per episode.
- Solver limit: 120 s per MILP. If HiGHS stops before proving optimality, the reported bound is floor(dual bound) (still a valid upper bound) and the case is flagged in the output; never the incumbent.
- Stop rule: a policy above the bound (per slot for UB-0, per episode for UB-H) stops the run and is reported.

### 16.3 Policies: centralised versus decentralised
- **Centralised (informed: read every sensor's task and channel)**: R-A GreedyLocalOrOffload, NearestUAVFullPower; R-B InformedEDFGreedy, GreedyLocalOrOffload, NearestUAVFullPower; R-C OpportunisticPaced(1.5, 2) (fixed best of F-18), BudgetPaced(2, 2), MyopicGreedy.
- **Decentralised (only the sensor's own observation of Section 3 plus E-4/A-49 features where present: own position, own task C, D, own battery and time-to-go, UAV positions, previous-slot UAV load; known constants of the config; the own channel gain follows from the positions and the A-1/A-44 law)**:
  - **DecGreedy** (all regimes): local if T^l <= D; otherwise UAV k* = argmin_k [ d_nk / d_diag + (arrivals_k / N + missed_k when A-49 features exist) ] (ties lower k), subcarrier n mod M, full power, full bandwidth.
  - **DecOpportunisticPaced(1.5, 2)** (R-C only): with the allowance a = 2 E_n / (H - t) (t 0-based): offload to k* at p = min(p_max, 1.5 p_min) (p_min from R_req = max(R_0, C / (D - p_n)), own interference-free gain) iff p_min <= p_max, D - p_n > 0 and p C / Rmax(p) <= a; else local iff T^l <= D and eL <= a; else skip (power 0).
  - Constants are those of the centralised OpportunisticPaced fixed by F-18; not tuned.
- Controls: LocalComputing in every regime.

### 16.4 Metrics (validation seeds 2000-2099, 100 episodes per (regime, N))
Per policy: success, mean latency of successful tasks, energy (A-34), fail-reason counts (decode/rate, deadline, compute, energy). Per (regime, N), paired percentile bootstrap 95% CI (10 000 resamples, RNG seed 0):
- optimisation gap = bound - best centralised; information gap = best centralised - best decentralised (bests by mean success).
- A (regime, N) is flagged "room for learning" iff the optimisation gap >= 5 pp and its CI lower bound > 0. Because the bounds drop co-channel interference, which grows with N, a flag is a necessary condition only; the decode-failure share of the best centralised heuristic is reported next to it.
Output `results/c1_nsweep_<date>/` (per_episode.csv, summary.csv, gaps.csv, solver_flags.csv, manifest.json), from a clean commit, workers chosen so that >= 1 GB RAM stays free.

### 16.5 Compact DRL runs (C2)
- POS_MADDPG_NOMA and POS_MAPPO_NOMA (SIC), N = 8, training seeds 0, 1, 2, A-23 settings unchanged (20 000 episodes), on (i) `configs/lin2025_v1_2.yaml` and (ii) a new config `configs/lin2025_v3_2e_eta005_rho16.yaml` = `lin2025_v3_1_rho16.yaml` + `sensor_energy_budget_j: 0.009778703857` (0.05 E_ref). 12 runs, Colab, started by the HUMAN.
- Evaluation after training, once: greedy (`explore = False`) on test seeds 5000-5099, with the regime's bound, centralised and decentralised heuristics and LocalComputing on the same seeds (paired). Output `results/c2_drl_eval_<date>/`. Learning curves: each run's `eval_log.csv` (validation seeds 2000-2019) plotted with the heuristics' and the bound's means on the same 20 seeds.
- Reported whatever the outcome; no environment or heuristic is changed after seeing learned results (Rule 4).

### 16.6 What this section cannot show
That no learning method can exceed the heuristics (only that the bounds leave little room where flags are absent); anything about N > 32, K != 2 or other task laws; the true optimum where the bound relaxations (no interference, release 0, smallest offload energy) are loose.

**Order.** Registration commit; test-first code (decentralised policies, solver limit, sweep script, C2 config, evaluation script, notebook section); full suite and ruff; code commit; C1 run from the clean commit; F-19. C2 needs a push (HUMAN approval) and Colab training by the HUMAN.

### 16.7 Descriptive follow-up: what the R-C failures are (registered 2026-11-30, before any code or run; HUMAN approval 2026-11-30)

Why: F-19 flags R-C at every N, but the registered decode-failure share mixes deliberate skips (power 0) with transmission failures, so it cannot tell bound looseness (UB-H ignores interference) from policy choices.
- Same regime, N in {8, 16, 24, 32}, validation seeds 2000-2099, policies: OpportunisticPaced(1.5, 2), BudgetPaced(2, 2), MyopicGreedy, DecOpportunisticPaced(1.5, 2). Same task streams as `results/c1_nsweep_2026-11-30/` (the success counts must equal that artifact per episode; otherwise stop and report).
- Each failed task gets one class: **skip** (offload chosen with power 0); **interference** (offload with power > 0 failing for decode/rate or deadline, that would have met R_0 and its transmission deadline T^0 <= D alone on its carrier with the same power and bandwidth fraction); **weak link** (same failure but it would fail alone too); **compute** (label "compute"); **local fail** (local, deadline); **energy** (label "energy").
- Per (policy, N): mean count of each class per episode. For the best centralised heuristic: `gap_tasks` = (UB-H - best) N H per episode (from F-19) and `r = interference / gap_tasks`.
- Reading rule (fixed now): r >= 0.5 -> "the flagged gap is mostly interference failures that UB-H does not model (bound looseness is the leading explanation)"; r < 0.5 -> "the flagged gap is mostly not interference (skips/pacing choices leave room)". Descriptive only; no flag is changed.
- Output `results/c1_rc_failures_<date>/` (per_episode.csv, summary.csv, manifest.json), from a clean commit.

## 17. Direction (d): PD-ES-MAPPO registration (registered 2026-12-01, before any PD-ES-MAPPO code or run)

**Approval (HUMAN, 2026-12-01, TE-139)**: specification, pre-registration and unit tests only. Not yet approved: implementation, training, any evaluation, push. Design: `docs/extension_design.md` Section 13 (E-11 adaptive power-budget shield, E-12 primal-dual energy shaping; proposed, not yet A-n).

### 17.1 Seeds (amends Section 8 for this direction)
| Use | Range |
|---|---|
| Calibration (debugging, convergence checks) | 1000-1099 |
| Validation (hyperparameters, ablations, model selection) | 2000-2099 |
| Test seeds already opened (F-21) | 5000-5099: **closed**, never used again for tuning, selection or new claims |
| **Fresh test (registered now)** | **6000-6099**: opened exactly once, after all weights and hyperparameters are frozen and written down |
Training reset seeds stay as in Section 8 (10 000 + seed x 1 000 000 + episode). Scripts must refuse 5000-5099 and refuse 6000-6099 unless an explicit final-evaluation flag is given.

### 17.2 Hypothesis (pre-registered)
H-D1: on env-v3.2e (`configs/lin2025_v3_2e_eta005_rho16.yaml`, N = 8), POS PD-ES-MAPPO (variant 4 below, mean over its training seeds) exceeds DecOpportunisticPaced(1.5, 2) by >= +3.0 pp mean success on validation seeds 2000-2099 (100 episodes). The fresh-test result (6000-6099) is reported whatever it is, with the paired difference and 95% bootstrap CI (10 000 resamples, RNG seed 0), together with the bound UB-H, the centralised and decentralised heuristics and the other ablation variants on the same seeds. Note (agent, recorded for the HUMAN): the validation criterion is also the selection set, so it is optimistic by construction; the claim of the paper should rest on the fresh-test difference.

### 17.3 Ablation matrix (all with observation parity, design 13.4)
1. MAPPO (as F-21, same settings).
2. MAPPO + fixed-pacing shield (E-11 with alpha = 1.0 fixed; no primal-dual).
3. MAPPO + adaptive shield (E-11 with learned alpha; no primal-dual).
4. PD-ES-MAPPO (E-11 learned alpha + E-12 primal-dual).
Each variant gets the same number of training seeds, episodes and validation tuning budget (to be fixed before D2).

### 17.4 Open before implementation
Design 13.6: O-12 (realised-energy guarantee), O-13 (the dual update as written never increases lambda; choose (a) or (b) and constants), O-14 (equal tuning budget for the heuristic), O-15 (training budget and where). Nothing in 17.1-17.3 changes when these are answered; their answers are appended here before code.

### 17.5 HUMAN decisions on O-12..O-15 (2026-12-01, before any PD-ES-MAPPO code; TE-140)
- **O-13 (dual update):** option (a), one shared lambda for all sensors. After each cycle (H slots) of a training episode: `g_bar = mean_i mean_t max(0, (e_{i,t} - ebar_{i,t}) / (E_budget / H))` with realised energy `e_{i,t}` and `ebar_{i,t} = E_{i,t} / R_t` at the slot start; `lambda <- max(0, lambda + eta_lambda (g_bar - delta))`, delta = 0.1. Defaults eta_lambda = 0.01, beta_deplete = 0.5, lambda_0 = 0; these two may be tuned on calibration 1000-1099 and validation 2000-2099 only. The shaping term of design 13.3 uses the same shared lambda.
- **O-12:** the shield's behaviour on shared carriers is accepted as is (it bounds the interference-free estimate; G1-G4); env-v3.2e is not changed.
- **O-14:** DecOpportunisticPaced(m, k) gets a (m, k) grid tuning on validation 2000-2099 before the fresh test (grid and budget to be written in 17.6 before that run); its tuned constants are frozen with the learners'.
- **O-15:** training on the laptop with the existing launcher (checkpoint every 500 episodes). Official budget: 20 000 episodes x 3 training seeds per variant (parity with F-21); variant 1 (MAPPO) reuses the F-21 runs `results/c2_runs_2026-12-01/mappo_v3_2e_seed{0,1,2}` (identical settings and environment). Exploratory tuning runs use 1 training seed.
- **Implementation names:** `--algo es_fixed` (variant 2), `es_adaptive` (variant 3), `pd_es` (variant 4); one training-config section `pdes` (MAPPO A-23 values + alpha_max 2.5, eta_lambda, delta, beta_deplete, lambda_0); method names POS_ES_FIXED_NOMA, POS_ES_ADAPTIVE_NOMA, POS_PD_ES_NOMA. The PPO log-probability is computed on the actor's proposal; the shield is treated as part of the environment.

### 17.6 D2 tuning, official runs and fresh test (registered 2026-12-01, before any D2 run; HUMAN approval "duyệt D2 a b c")
Environment `configs/lin2025_v3_2e_eta005_rho16.yaml`, N = 8, POS, SIC; selection set = validation 2000-2099 (100 episodes, greedy); calibration 1000-1099 only for debugging. Nothing here is evaluated on 5000-5099; 6000-6099 is opened once in step (d).
- **(a) PD-ES-MAPPO grid** (training seed 0, 20 000 episodes, all other `pdes` values as in configs/train_lin2025.yaml): eta_lambda in {0.003, 0.01, 0.03, 0.1} x beta_deplete in {0, 0.5, 1, 2} (16 configurations; (0.01, 0.5) reuses results/d1_verify_2026-12-01/pd_es_v3_2e_seed0). delta = 0.1, alpha_max = 2.5, lambda_0 = 0 fixed. Variants 2 and 3 have no E-12 constants and are not tuned. **Selection:** highest mean validation success; ties to the smaller eta_lambda, then the smaller beta_deplete.
- **(b) DecOpportunisticPaced grid** (O-14): m in {1.1, 1.25, 1.5, 2, 3} x k in {1, 1.5, 2, 3, 4} (25 settings), validation 2000-2099. **Selection:** highest mean success; ties to the smaller m, then the smaller k. The selected (m*, k*) is the comparator of H-D1.
- **(c) Official runs:** 3 training seeds (0, 1, 2), 20 000 episodes each: variant 1 = F-21 MAPPO runs (reused); variants 2 and 3 = their default configuration (seed 0 reused from results/d1_verify_2026-12-01); variant 4 = the (a)-selected configuration (seed 0 reused from the grid). New runs: seeds 1 and 2 of variants 2, 3, 4 (6 runs). Then one validation evaluation of all 4 variants with the tuned heuristic: the H-D1 check (>= +3.0 pp, mean over training seeds, on validation 2000-2099) is reported as registered.
- **(d) Freeze and fresh test:** commit and tag `d2-frozen` with the selected constants and the list of final.pt files (sha256), then one evaluation on 6000-6099 (`--final-test`) of the 4 variants, UB-H, the centralised heuristics, DecOpportunisticPaced(1.5, 2) and (m*, k*), LocalComputing; reported whatever the outcome, with paired 95% bootstrap CIs.
- Stop rules: a policy above UB-H in an episode stops an evaluation; a training run without final.pt is retried at most twice from its checkpoint, otherwise reported.

### 17.7 D2 frozen (2026-12-01, before the fresh test; TE-144)
Selected: PD-ES eta_lambda = 0.003, beta_deplete = 0 (results/d2_pdes_selection_2026-12-01, validation 0.4675); DecOpportunisticPaced (m*, k*) = (2, 2) (results/d2_heuristic_grid_2026-12-01, validation 0.5419). H-D1 on validation (results/d2_val_eval_2026-12-01): PD-ES 0.4674 (3 seeds) vs 0.5419, -7.45 pp [-8.26, -6.63]: **not met**. Frozen weights (final.pt sha256, first 16 hex):
- `results/c2_runs_2026-12-01/mappo_v3_2e_seed0`: 513780d889957e40
- `results/c2_runs_2026-12-01/mappo_v3_2e_seed1`: ee530bd22855d475
- `results/c2_runs_2026-12-01/mappo_v3_2e_seed2`: a3f5cedff74baa73
- `results/d1_verify_2026-12-01/es_fixed_v3_2e_seed0`: 6411043f43846c72
- `results/d2_official_2026-12-01/es_fixed_v3_2e_seed1`: 4d8d88895502433f
- `results/d2_official_2026-12-01/es_fixed_v3_2e_seed2`: 474ffaa231598587
- `results/d1_verify_2026-12-01/es_adaptive_v3_2e_seed0`: 0f768f09f4d216c3
- `results/d2_official_2026-12-01/es_adaptive_v3_2e_seed1`: 26872c52d6816a06
- `results/d2_official_2026-12-01/es_adaptive_v3_2e_seed2`: 180b22b25501ee7d
- `results/d2_grid_2026-12-01/pd_es_eta0.003_beta0_seed0`: 731dabfa3d967939
- `results/d2_official_2026-12-01/pd_es_v3_2e_seed1`: 74822c3570e961e7
- `results/d2_official_2026-12-01/pd_es_v3_2e_seed2`: 2c825f25bcddd863
Fresh test: one run of `scripts/c2_eval_drl.py --final-test --seeds-start 6000 --n-episodes 100 --extra-dec 2 2` on exactly these 12 runs.

## 18. Direction (e): env-v3.3 priority classes and two-timescale control (registered 2026-12-01, before any env-v3.3 code or run)

**Approval (HUMAN, 2026-12-01, "Huong 3")**: specification, pre-registration and unit tests only. Not yet approved: implementation, the E1 non-learning check, training, any LLM call, push. Design: `docs/extension_design.md` Section 14 (E-5..E-7 finalised, E-13..E-17 proposed; not yet A-n). lin-env-v1.2, env-v3.1 and env-v3.2e are unchanged; with every new switch off, env-v3.3 code must reproduce env-v3.2e bit for bit.

### 18.1 Seeds (amends Sections 8 and 17.1 for this direction)
| Use | Range |
|---|---|
| Calibration (debugging, E1 non-learning check, eps_E) | 1000-1099 |
| Validation (hyperparameters, thresholds tau_u and tau_m, arbiter parameters, prompt versions, model selection; in-distribution only) | 2000-2099 |
| Closed permanently (opened in F-21 and F-23) | 5000-5099 and 6000-6099: never used again for tuning, selection or claims of this direction |
| **Fresh test (registered now)** | **7000-7099**: opened exactly once, after all weights, thresholds, arbiter parameters and prompts are frozen and their sha256 recorded; in-distribution, O1-O3 and S5 are all evaluated in that single opening |
OOD scenarios (design 14.6) are evaluated only on 7000-7099. Scripts must refuse 5000-5099 and 6000-6099, and refuse 7000-7099 unless an explicit final-evaluation flag is given. Training reset seeds as in Section 8.

### 18.2 Hypotheses (pre-registered; thresholds open as O-17 until the E1 gate, then frozen)
Environment env-v3.3 (`configs/lin2025_v3_3.yaml`, N = 8, POS, SIC). Paired differences over the 100 test episodes, mean over 3 training seeds, percentile bootstrap 95% CI (10 000 resamples, RNG seed 0).
- **H-E1 (value of a slow loop):** variant 5 minus variant 2, Emergency success in OOD window slots pooled over O1-O3: >= +3.0 pp with CI lower bound > 0.
- **H-E2 (value of the LLM over rules):** variant 6 minus variant 5, same metric: >= +2.0 pp with CI lower bound > 0, and in-distribution WS of variant 6 not below variant 5 by more than 1.0 pp (non-inferiority).
- **H-E3 (against structure):** WS of variant 6 versus the tuned DecOpportunisticPaced-Prio, in-distribution and OOD: reported whatever it is (no threshold).
- **G-E4 (safety gate, deterministic):** zero executed actions outside the active directive (design 14.3) in every slot of every evaluation, including S5 fault injection.
- Cost (reported): LLM calls per cycle of variants 4 and 6, tokens, measured latency, fallback rate.

### 18.3 Ablation matrix (identical observation obs_i, design 14.1)
1. MAPPO (no shield, no slow loop), trained on env-v3.3.
2. Fast loop: shielded PD-ES-MAPPO (E-11; E-12 training only, D2-frozen constants) with ensemble value heads (trigger only); no slow loop.
3. Fast loop + PD slow loop (lambda_E on the Emergency miss rate, per cycle).
4. Fast loop + periodic LLM arbiter (every cycle start, TTL = H).
5. Fast loop + uncertainty/miss-triggered rule arbiter.
6. Fast loop + uncertainty/miss-triggered LLM arbiter, TTL and deterministic rule fallback (proposed method).
Variants 3-6 use the weights of variant 2. Training: variants 1 and 2, 3 training seeds x 20 000 episodes. Non-learning controls: LocalComputing, MyopicGreedy, DecOpportunisticPaced-Prio(m, k, s), OpportunisticPaced-Prio (centralised, informed), UB-H-prio.
**Equal tuning budget:** the PD arbiter (eta_E), the rule arbiter (a_I, a_N, r), the LLM arbiter (prompt versions) and DecOpportunisticPaced-Prio each get at most 12 validation evaluations (100 episodes each, in-distribution 2000-2099); the grids are written here before the first validation run. tau_u, tau_m = 0.95 quantile on validation (fixed, not tuned). Selection: highest validation WS subject to Emergency miss rate <= eps_E; ties to the earliest listed configuration.

### 18.4 E1 non-learning check (calibration 1000-1099, before any training)
(a) Stop rule: any policy (with random valid directives) above UB-H-prio in an episode stops the check. (b) Report WS and per-class success of every non-learning policy and UB-H-prio. (c) eps_E = Emergency miss rate of the best informed heuristic, rounded up to a multiple of 0.05. (d) Gate: WS_UB-H-prio minus the best heuristic WS >= 5.0 pp (paired 95% CI lower bound > 0); otherwise stop and report (Rule 4).

### 18.5 Open before implementation
Design 14.11: O-16 (weights and shares), O-17 (H-E1/H-E2 thresholds), O-18 (training with randomised directives or not), O-19 (real-LLM budget). Their answers are appended here before code.

### 18.6 HUMAN decisions O-16..O-19 (2026-12-01, before any env-v3.3 code; TE-146)
- **O-16:** shares 0.2 / 0.3 / 0.5, weights 3 / 2 / 1, deadline bands 5-15 / 15-30 / 30-50 ms, as in 14.1.
- **O-17:** H-E1 +3.0 pp and H-E2 +2.0 pp as written in 18.2, both with the added condition that the network-wide weighted objective of the slow-loop variant is **not lower than the fast loop alone** (variant 2): mean paired difference in WS >= 0 on the same episodes (the total class-weighted reward of an episode is 4 sum_success w - sum w, affine in WS for a fixed task stream, so the two are equivalent). Results on 7000-7099 are reported whether they pass or not.
- **O-18:** no training with randomised directives; variants 3-6 reuse the variant-2 checkpoints (18.3).
- **O-19:** real LLM budget approved for E2/E3: about 100 calls per periodic evaluation and about 50 per triggered evaluation of 100 cycles; a small "Flash/Mini" class model with structured JSON output; every response cached on disk. S5 uses the local fault injector (no API cost). No real call in E1.

### 18.7 E1 non-learning check: amendment and fixed policy set (2026-12-01, before the E1 run; HUMAN request)
- **Amendment to 18.1 (HUMAN request 2026-12-01):** the E1 check also runs the OOD scenarios O1-O3 on **calibration** seeds 1000-1099, with non-learning policies and the bound only. These numbers are descriptive; nothing learned, no trigger threshold and no arbiter parameter is fitted on them. The fresh test 7000-7099 stays unopened. Risk (stated): the rule arbiter's grid is written in E2 after these numbers are known.
- **Policies (fixed now):** LocalComputing, MyopicGreedy, InformedEDFGreedy, OpportunisticPaced(1.5, 2) (F-18 fixed best), DecOpportunisticPaced(1.5, 2), DecOpportunisticPaced(2, 2) (D2 tuned), DecOpportunisticPacedPrio(2, 2, s) for s in {1.5, 2, 3}, OpportunisticPacedPrio(1.5, 2, s, order) for (s, order) in {1, 1.5, 2, 3} x {edf, class} without (1, edf) (equal to OpportunisticPaced(1.5, 2)); plus "RandomDirected" (RandomPolicy through PrioShield with a random alpha and a random valid directive every slot) for the stop rule only. All other policies run with the default directive, unshielded (as in F-21/F-23).
- **Gate (18.4 (d), per mode):** best heuristic = the policy (RandomDirected excluded) with the highest mean WS in that mode; gap = mean (WS_UB-H-prio - WS_best) over episodes, paired percentile bootstrap 95% CI (10 000 resamples, RNG seed 0). **Pass iff the nominal gap >= 5.0 pp with CI lower bound > 0** (the registered gate); the OOD gaps are reported per scenario, not part of the pass rule. Also reported: Emergency success inside the OOD window slots, best decentralised policy and the information gap.
- **eps_E (18.4 (c)):** the nominal Emergency miss rate of the best informed (centralised) heuristic, rounded up to a multiple of 0.05.
- **Stop rule (18.4 (a)):** any policy's weighted successes above UB-H-prio in an episode (tolerance 1e-9) stops the run and is reported.
- Script `scripts/e1_gate.py`, output `results/e1_gate_<date>/` (per_episode.csv, summary.csv, gate.json, manifest.json).

### 18.8 E2 registration (HUMAN decision 2026-12-01, written and committed before any E2 training or tuning run)
**Amendments.**
- **class_first is removed from tuning:** every variant runs the UAV scheduler in EDF (`class_first = False`; the runtime forces it to False on every directive, including LLM answers). Reason: F-24 item 7, EDF and class-first admission gave identical results in every episode (energy binds, not CPU).
- **eps_E = 0.50** (replaces 0.65 of F-24 item 5; HUMAN decision): Emergency success >= 50%, i.e. miss rate <= 0.50, so that the constraint binds on the Pareto front seen in F-24 item 6.
- **Disclosure:** the descriptive OOD numbers on calibration seeds (F-24) were seen before these grids were written. The whole tuning budget (at most 12 configurations per method) is spent on **nominal validation 2000-2099 only**; no OOD and no 7000-7099 in E2.

**Fast loop (variant 2, `--algo fast_loop`, config section `fast`).** PD-ES-MAPPO (variant pd_es) with the D2-frozen constants (eta_lambda 0.003, beta_deplete 0, delta 0.1, alpha_max 2.5, lambda_0 0) and the A-23 MAPPO values, trained on env-v3.3 (obs 23, class-weighted reward) with the default directive; plus an ensemble of 5 value heads (same architecture as the critic, own initialisation, own Adam optimiser, own RNG) regressed on the critic's GAE returns with a Bernoulli(0.5) bootstrap mask per sample and head, at every PPO update; the heads never feed back into the actor or the critic. At execution the actor's subcarrier logits of reserved carriers are masked for non-Emergency sensors and PrioShield (14.3) applies the directive. Variant 1: `--algo mappo` on env-v3.3. Both: training seeds 0, 1, 2; 20 000 episodes; checkpoint every 500; sha256 of final.pt recorded.

**One validation evaluation** = one configuration on validation 2000-2099 (100 episodes); for the arbiters (variants 3-6) it is run with each of the 3 variant-2 checkpoints and averaged (300 episode-runs). Slow-loop state (lambda_E) carries over the 100 cycles in ascending seed order per checkpoint (14.4).

**Trigger thresholds (variants 5, 6).** Per training seed, tau_u and tau_m = the 0.95 quantile of u_t and m_t over all 1 000 slots of validation 2000-2099 under variant 2 with the default directive (not tuned; counted outside the 12-configuration budget). m_t = Emergency miss fraction of the previous slot (0 at slot 0 or with no Emergency task); trigger iff u_t > tau_u or m_t > tau_m (strict) and no non-default directive active.

**Grids (fixed now; class_first = False everywhere).**
- DecOpportunisticPacedPrio(m = 2, k, s): k in {2, 3} x s in {1, 1.25, 1.5, 1.75, 2, 3} (12).
- PD arbiter (variant 3): eta_E in {0.1, 0.3, 1, 3, 10, 30} x lambda_0 in {0, 0.5} (12); eps_E = 0.50; directive at every cycle start (ttl = H), no reservation.
- Rule arbiter (variant 5): a_I in {2.5, 1.5} x a_N in {1.0, 0.5, 0.25} x r in {0, 1} reserved subcarriers (12); a_E = 2.5; ttl = 3.
- LLM arbiter (variant 6): prompt variant in {P1 state only, P2 + the class trade-off statement, P3 = P2 + the selected rule arbiter's (a_I, a_N, r) as a reference} x ttl hint in {2, 3} (6 <= 12); the LLM chooses alpha_cap and reserved_subcarriers itself. Variant 4 (periodic) uses the prompt and ttl selected for variant 6 with ttl = H, no own tuning (API cost).

**Selection (every method, nominal validation):** highest mean WS among the configurations with mean Emergency miss rate <= 0.50; if none qualifies, the one with the lowest miss rate (ties: higher WS); remaining ties: the first in the order listed above.

**Real LLM.** OpenAI-compatible chat endpoint from `.env` (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY; never printed or logged), temperature 0, JSON-object output, HTTP timeout 2.5 s (a decision later than 2 slots is a failure, 14.4), disk cache keyed by sha256(model, prompt, parameters). The manifest records the model id returned by the API, token usage and latency of every call. E2 step 4: smoke test only, on calibration 1000-1004 (one checkpoint, prompt P2, ttl 3, one forced call per slot: at most 50 calls); the validation LLM grid and every test-set call wait for a separate HUMAN approval with the cost estimate.

### 18.9 E3 registration (HUMAN decision 2026-12-01, after F-25, before any E3 run; test 7000-7099 still unopened)
**Selection rule (replaces the rule of 18.8 for every method: PD, rule, LLM, DecOpportunisticPacedPrio).** Reference WS_fast = mean validation WS of variant 2 = 0.43329 (`results/e2_baseline_val_2026-12-01/per_episode.csv`, three checkpoints). Choose the configuration with the **highest mean Emergency success** among those with mean WS >= WS_fast - 1.0 pp = 0.42329; if none qualifies, the configuration with the highest WS; remaining ties: first listed. Applied to the stored E2 grids (no rerun; F-25 data) and to the LLM grid below. eps_E no longer enters selection; it stays in the PD arbiter's dual update (0.50).
**Kept as is (F-25):** checkpoints of variants 1 and 2 (no retraining of the fast loop). The test result on 7000-7099 is reported whatever it is (Rule 4); F-25 already indicates that H-E1/H-E2 are unlikely to hold.
**Centralised heuristic:** OpportunisticPacedPrio(m 1.5, k 2, s 2, EDF), chosen by the same rule on the E1 calibration numbers (F-24; WS 0.456 >= 0.423, Emergency 0.548); OpportunisticPaced(1.5, 2) (the WS-best of F-24) is reported as a second, labelled reference. DecOpportunisticPaced(2, 2) (D2-tuned, class-agnostic) is also reported.
**LLM client (P-043).** Model `qwen/qwen3.8-27b` (HUMAN). Wall-clock pacing: at least 0.5 s between request starts (one client, LLM jobs run sequentially). HTTP 429: up to 2 retries after 1.0 s and 2.0 s waits. The latency used by the runtime is the duration of the final (answered or failed) attempt only; pacing and back-off waits are excluded (HUMAN decision) and logged separately (`wait_s`, `retries`).
**LLM grid (variant 6, nominal validation):** P1, P2, P3 x ttl hint {2, 3} (6 configurations), P3's reference = the rule arbiter selected under this rule; triggered with the 18.8 thresholds; selection as above. Variant 4 (periodic) uses the selected prompt variant with ttl hint H = 10.
**E3 protocol (one opening of 7000-7099, `scripts/e3_test.py --final-test`).** Modes: nominal, emergency_surge (O1), cpu_drop (O2), load_concentration (O3). Methods: UB-H-prio; the centralised heuristic(s) above; DecOpportunisticPacedPrio (selected) and DecOpportunisticPaced(2, 2); variants 1-6, each learned variant with its 3 checkpoints (variants 3-6 on the variant-2 checkpoints, slow-loop state carried over the 100 cycles in ascending seed order per checkpoint and mode). S5: variant 6 with its selected configuration on nominal 7000-7099 with the LLM replaced by FaultInjector(MockLLMClient(latency 0.5 s)) that times out (2.5 s extra latency) on 25% and returns invalid JSON on 25% of calls (local, no API; llm_client "mock"; it checks the fallback and G-E4 only, never the LLM's value).
**Metrics:** per (mode, method): WS and per-class success with percentile bootstrap 95% CI over the 100 episodes (learned methods: per-episode mean over the 3 checkpoints); Emergency success in the OOD window slots; G-E4 violations; triggers per cycle and directive-slot fraction; LLM calls, fallback rate, latency (median, p90), tokens.
**Hypotheses (as 18.2 and 18.6), computed on per-episode means over the 3 checkpoints, paired, 10 000 resamples, RNG seed 0:** H-E1: v5 - v2 window Emergency success pooled over O1-O3 (300 episode pairs; episodes without window Emergency tasks dropped) >= +3.0 pp with CI low > 0, **and** v5 - v2 WS on the same 300 episodes >= 0 (mean). H-E2: v6 - v5 window Emergency success (same pooling) >= +2.0 pp with CI low > 0, **and** nominal WS v6 - v5 >= -1.0 pp (mean), **and** v6 - v2 WS on the pooled OOD episodes >= 0 (mean). H-E3: reported. G-E4: zero violations in every run including S5.
**Freeze:** before the run, the sha256 of the 6 checkpoints, the env config, thresholds.json, the selected configurations and the rendered prompt templates are written to `results/e3_frozen_2026-12-01/frozen.json`, its sha256 is appended here, and the commit is tagged `e3-frozen`.

### 18.10 E3 frozen (2026-12-01, before opening 7000-7099; TE-148)
Selections under the 18.9 rule on nominal validation (WS_fast 0.43329, threshold 0.42329): DecOpportunisticPacedPrio(m 2, k 3, s 2) (WS 0.460, Emergency 0.475; qualified); PD eta_E 0.1, lambda_0 0 (no configuration qualified; highest WS 0.349, Emergency 0.195); rule a_I 1.5, a_N 0.25, r 0 (WS 0.425, Emergency 0.152; qualified); LLM prompt P3, ttl hint 2 (WS 0.432, Emergency 0.151; qualified; `results/e3_llm_grid_2026-12-01/`, 452 real calls, 162 fallbacks: 80 HTTP 429 after 2 retries, 15 timeouts); centralised OpportunisticPacedPrio(1.5, 2, 2, EDF). Thresholds and checkpoints as in F-25. Frozen record `results/e3_frozen_2026-12-01/frozen.json`, sha256 **3a7e3b1efd1c74008570b00f5e1640deb5fff78676016c0bb79a6570f510fef5** (it lists the sha256 of the 6 final.pt files, the env and training configs, thresholds.json, the four selection files, the two rendered prompt templates, arbiter.py, llm_client.py, two_timescale.py and e3_test.py). Commit tagged `e3-frozen`. Test run: `scripts/e3_test.py --final-test --frozen results/e3_frozen_2026-12-01/frozen.json --out results/e3_test_2026-12-01`, once.

## 19. Direction (f), "Huong 1": sensitivity sweep, LLM client fix and recurrent fast loop (registered 2026-12-02, before any code or run of this direction)

**Approval (HUMAN, 2026-12-02):** stages F0 (this registration; P-045 client fix with tests) and F1 (non-learning sensitivity sweep F-27 on seeds 1000-1099 and 2000-2099). Not yet approved: F2 training, any real-LLM call, opening 8000-8099, push. Paper writing (direction A) is paused by the HUMAN, not cancelled.

### 19.1 Seeds
| Use | Range |
|---|---|
| Calibration (smoke, descriptive) | 1000-1099 |
| Validation (sweep, later tuning and selection) | 2000-2099 |
| Closed permanently (never used again for tuning, selection or new claims) | 5000-5099, 6000-6099, 7000-7099 |
| **Fresh test of this direction** | **8000-8099**: opened exactly once, after tag `f3-frozen` (all weights, constants, thresholds, prompts frozen and their sha256 recorded) |
Scripts of this direction refuse 5000-7099 and refuse 8000-8099 unless an explicit final-test flag is given.

### 19.2 F1: non-learning sensitivity sweep (finding F-27)
- Environment: env-v3.3 (`configs/lin2025_v3_3.yaml`, unchanged) with per-cell overrides only: `n_sensors = N`, `uav_compute_hz = 3037877644.5754967 * N / 8` (A-48 at N = 8 scaled with N so that rho = 1.6 in expectation, as spec 16.1 R-B/R-C), `sensor_energy_budget_j = eta * 0.195574077146875` (E_ref of F-17, per sensor, independent of N). K = 2, M = 4, H = 10, classes, bands, shares and weights (3, 2, 1) unchanged. Nominal mode only (no OOD; OOD stays a test-only scenario).
- Grid: N in {8, 16, 24} x eta in {0.03, 0.05, 0.07} (9 cells). The cell (N 8, eta 0.05) is env-v3.3 itself (control: its calibration numbers must equal F-24 for the policies run in both).
- Policies, constants frozen from `e3-frozen` (no tuning in F1): UB-H-prio (bound); centralised OpportunisticPaced(1.5, 2) (WS-best of F-24) and OpportunisticPacedPrio(1.5, 2, 2, EDF) (E3 selection, 18.10); decentralised DecOpportunisticPaced(2, 2) (D2) and DecOpportunisticPacedPrio(2, 3, 2) (18.10); control LocalComputing.
- Seeds: 1000-1099 and 2000-2099, 100 episodes per (cell, seed set), each reported separately (validation is the reference; calibration is descriptive).
- Metrics per policy and cell: WS, per-class success, Emergency success, energy. Optimisation gap = UB-H-prio WS - best centralised WS; information gap = best centralised - best decentralised (bests by mean WS); paired percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. Room flag (descriptive, necessary condition only): optimisation gap >= 5.0 pp and CI lower bound > 0.
- Stop rule: any policy above UB-H-prio in an episode stops the run (exit 3). MILP: time limit 120 s, floor of the dual bound if not optimal, flagged.
- Decision: F1 does not select an operating point by itself. The (N, eta) cells for F2 are a HUMAN decision after F-27, written into this section before any F2 run.
- Output: `results/f1_sweep_<date>/` (per_episode.csv, summary.csv, gaps.csv, solver_flags.csv, manifest.json) from a clean commit.

### 19.3 F0: LLM client fix for P-045 (code change only; no real call)
- Requests are paced by a rate limiter with a configurable `min_interval_s` between request starts; at most one request in flight (`concurrency = 1`), also across worker processes (a file lock shared by all processes of one run, which also stores the last request start).
- HTTP 429: exponential back-off `wait_r = min(backoff_max_s, backoff_base_s * 2^r)`, r = 0, 1, ..., up to `max_retries`; then the call fails and the runtime uses the rule fallback (unchanged, E-14).
- Log per call, in addition to the existing fields: `inference_latency_ms` (duration of the final request attempt, the model response time used by the simulated latency L) and `rate_limit_wait_ms` (pacing plus back-off waits, excluded from L, as in 18.9); the client reports the failure/fallback rate of its calls (network attempts, successes, 429 failures).
- Limitation, stated now: P-045 was a provider quota (about one admitted request every 250 s after the first ~47). Client-side pacing can avoid 429 errors only by pacing at or below the quota, which makes a test of E3's size take days of wall-clock time; it cannot raise the quota. A real-LLM measurement still needs an endpoint whose quota fits the call budget (HUMAN decision) and its own approval.
- Tests (written first and seen failing): pacing between request starts; exponential back-off sequence on mocked 429 responses; success after retries; failure after max_retries; the two log fields; the lock serialises two clients sharing a lock file.

### 19.4 F2: recurrent fast loop (registered now; training NOT approved yet)
- Actor and critic of the fast loop get a GRU layer; the per-slot input stays exactly obs_i (23 features, observation parity); the hidden state is reset at each episode start and carries over the H = 10 slots; the centralised critic input stays the state s_t.
- Training reward: unchanged class-weighted Eq. 15 with w = (3, 2, 1) (E-7 is already the env-v3.3 reward; no new weighting).
- Budget: 50 000 episodes x 3 training seeds per trained variant.
- Open before F2 (O-20..O-23, answered and written here before any F2 run): O-20 GRU hidden size and position (before or after the MLP trunk); O-21 PPO with sequences (whole-episode chunks of H = 10 vs truncated BPTT) and the other A-23 values; O-22 which variants are trained (fast loop only, or MAPPO + fast loop), the env cell(s) from F-27, and whether the ensemble heads become recurrent; O-23 where training runs (laptop or Colab) and the selection rule on validation.

### 19.4b Answers to O-20..O-23 and F2 gates (HUMAN decisions 2026-12-02)

Binding text; it answers the four open questions of 19.4 and is written before any F2 code or run. Status: every item below is a HUMAN decision of 2026-12-02 (the HUMAN approved all ten decisions of the reviewed proposal and A-56..A-59), except where marked "from the code" or "to be measured". Assumptions A-56..A-59 are in Section 6. Training itself is still started by the HUMAN on Colab. The F2 result is finding F-28.

**(a) O-20 architecture (A-56; HUMAN decision).**
- Actor: Linear(23,128)+ReLU6 -> GRU(128 -> 128) -> Linear(128,10). Critic: Linear(86,64)+ReLU6 -> GRU(64 -> 32) -> Linear(32,1). Each of the 5 ensemble value heads has the critic architecture, own initialisation, own Adam, own generator (18.8). Input sizes 23 (obs_i) and 86 (state) are unchanged (observation parity).
- Initial hidden state h0 = 0. PyTorch default GRU initialisation.
- Hidden state per slot, in two stores: HA[t] (actor) and HV[t] (critic and ensemble heads); separate because `uncertainty()` runs before `act()` in every slot including t = 0. At slot t: `H[t] = step(H[t-1], input_t)`, with `H[-1]` = zeros when t == 0. For t > 0 the call reads H[t-1] and raises if it is missing. H[t] is recomputed from H[t-1] on every call, so a repeated call at the same t overwrites it with the same value (idempotent) and nothing leaks across episodes. The env identity is asserted at bind (`act` and `uncertainty` assert `env is self.env`). No hidden state is saved in checkpoints (they are written on episode boundaries).
- Parameter counts (by hand, to be confirmed by the smoke run): MLP actor about 4 362, GRU actor about 103 000; MLP critic about 7 681, GRU critic about 15 000.
- Code boundary: the new class lives in a new file (`src/uavmec/agents/recurrent.py`, `FastLoopGRU`); the MLP `fast_loop` code path stays bit-identical. Regression requirement: a test loads the E2 `final.pt` (`results/e2_runs_2026-12-01/fast_loop_v3_3_seed0`) and compares greedy `act` and `uncertainty` outputs with arrays stored from the unchanged HEAD before the change, tolerance 0.

**(b) O-21 PPO with sequences (A-57; HUMAN decision).** Whole-episode sequences of 10 slots; 32 rollout episodes = one minibatch of 320 slot samples, 10 epochs (10 gradient steps per update); every A-23 value unchanged (actor lr 3e-4, critic lr 5e-5, gamma 0.9, GAE lambda 0.95, clip 0.2, ent_coef 0.01, ensemble head lr = critic lr, 5 heads, mask p 0.5); no gradient clipping. The bootstrap value V(s_10) comes from the critic hidden state after s_9. No tuning on validation; if training diverges it is reported (T2), not repaired.

**(c) O-22 variants and heads (A-58; HUMAN decision).** Two variants, each 50 000 episodes x training seeds 0-2: the GRU fast loop and a matched MLP fast-loop control (the existing `fast_loop` at 50 000 episodes; 3 extra runs). MAPPO-GRU is not trained. The 5 ensemble heads are recurrent with the critic architecture. Bootstrap mask: one Bernoulli(0.5) draw per (head, slot sample), as `fast_loop.py:88`. The MLP control keeps its non-recurrent heads. Cell: N = 8, eta = 0.05 (19.6b (0)); env config `configs/lin2025_v3_3.yaml`.

**(d) O-23 where and which checkpoint (A-59; HUMAN decision).** Training runs on Colab, started by the HUMAN with `--resume`. The only reported checkpoint is the last, `final.pt` at 50 000 episodes; there is no selection among checkpoints and none on validation. `final.pt` sha256 is recorded per run.

**(e) Names and configuration (HUMAN decision).** New file `configs/train_f2.yaml` (`configs/train_lin2025.yaml` stays unchanged because `results/e3_frozen_2026-12-01/frozen.json` hashes it); algorithm `fast_loop_gru`; config section `fast_gru`; output `results/f2_runs_<date>/` (per run: `fast_loop_gru_v3_3_seed{0,1,2}`, `fast_loop_v3_3_seed{0,1,2}_50k`). Smoke and test runs write to a scratch directory, never to the default output path (Rule 6). T1/T2 and the in-training monitor keep the unweighted success rate (A-39); the class-weighted success WS is evaluated post-training only. The 500-episode monitor evals (validation 2000-2019) never select anything.

**(f) F2 gates (HUMAN decision; the margin 1.0 pp is copied from the 19.7 guardrail).** All comparisons: validation 2000-2099, nominal, greedy, default directive, mean over the 3 training seeds, paired percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0.
- **G-F2.1 Training sanity (per run):** T2 passes (A-39 definition) and no NaN/inf in the logs. T1 is reported. A run that fails T2 is reported as failed, not repaired, and not replaced by another seed or episode count without a new registration.
- **G-F2.2 Safety (deterministic):** zero G-E4 violations (energy-cap estimate and reserved-carrier violations) on validation 2000-2099 (i) with the default directive and (ii) with one random valid directive per slot, drawn by the `_RandomDirected` rule of 18.7 (`scripts/e1_gate.py:52-62`: reserved set of size 0..M-1, alpha ~ U(0, 2.5)^3, random class_first, ttl 1) and set as `learner.directive`, rng = `default_rng(episode seed)`. The rule exists but drives a random policy in E1, so a probe that drives the GRU learner with it is new code (written test-first).
- **G-F2.3 Not worse than the MLP on weighted success:** WS(GRU) - WS(MLP control, 50 000 episodes) >= -1.0 pp on the mean paired difference; the CI is reported and is not a pass condition. Also reported: WS(GRU) - 0.43329 (F-25, MLP, 20 000 episodes, 18.9).
- **G-F2.4 Usable for M4 (diagnostic only, not pass/fail):** per checkpoint, tau_u, its fire rate and the degenerate flag from the 19.6b (d)/(j) threshold script. "Inert" is a labelled M4 outcome, not an F2 failure.
- **Outcome:** F2 passes if G-F2.1, G-F2.2 and G-F2.3 hold on the mean over the 3 seeds. If G-F2.3 fails, the result is still F-28, reported plainly, and the HUMAN decides whether M4 proceeds on the GRU or on the F-25 MLP (a new registration). No gain threshold is registered; "GRU improves" is a descriptive claim only.
- **Reported, no threshold:** Emergency/Important/Normal success; GRU vs MLP-50k and vs F-25; training curves (`eval_log.csv`); wall time per run; seed spread.

**(g) F-28 limitations (stated now).** (1) Capacity confound: the GRU actor has about 24x and the GRU critic about 2x the parameters of the MLP counterparts (exact counts from the smoke run); no wider tuned MLP is trained, so a GRU gain cannot be attributed to recurrence alone. (2) The MLP control (50 000 episodes) removes the episode-count confound against F-25 but not the capacity confound.

**(h) Tests and smoke run (to be measured; no numbers claimed).** Tests are written first and seen failing: A-B-A (seed A, B, A on one learner and env object give identical u_t and actions), repeated `uncertainty` and `act` at the same t identical, a call at t > 0 without H[t-1] raises, env identity asserted, step log-prob equals sequence log-prob (< 1e-5), obs parity, h0 reset, state_dict round trip, shield and directive tests repeated with the GRU learner, ensemble heads do not change actor or critic learning, mask shape and mean, `--resume` reproduces an uninterrupted run, the MLP regression above. A local niced smoke run (scratch output) reports episodes/s and peak RSS of both variants before the HUMAN starts Colab; the GRU run time is unknown until then.

### 19.5 F3: freeze and fresh test
Tag `f3-frozen` with frozen.json (sha256 of weights, configs, thresholds, prompts, scripts), then one run on 8000-8099. Hypotheses and the test protocol are registered in 19.6 before the tag (not written yet).


### 19.6 Amendment (2026-12-02, before any code of the slow-loop upgrade)

**Scope (HUMAN brief 2026-12-02; registration text only: no code, no run, no commit).**
1. **M4 slow-loop upgrade.** The design is `docs/extension_design.md` Section 15 (E-18 to E-22): hybrid trigger (uncertainty plus a sliding window of W = 10 slots with the variance of the per-slot completion fraction and the run length of consecutive Emergency-miss slots, thresholds from nominal validation 2000-2099 only), compact 5-block prompt with pre/post-directive energy estimates, rate-limit pacer (19.3) with a 1000 ms latency bound and rule fallback. It is test-first (tests listed in design 15.4 must be seen failing before any code). Choices not stated by the HUMAN are marked "design choice (proposed)" in Section 15 and wait for HUMAN confirmation (O-24, O-25 there). Assumption entries (A-n) for them are added to Section 6 together with the spec amendment that freezes the prompt.
2. **F2 DRL upgrade, exactly as 19.4:** GRU actor and critic (per-slot input stays obs_i, 23 features, observation parity; hidden state reset at each episode start, carried over the H = 10 slots; centralised critic input s_t), training reward unchanged (class weights (3, 2, 1), already E-7), **50 000 episodes x 3 training seeds** per trained variant. Training is not approved yet; O-20..O-23 of 19.4 remain open. Its results will be **finding F-28** (F-n numbers are results; F-27 is the F1 sensitivity sweep of 19.2).

**Seeds (restated from 19.1).** Closed permanently: 5000-5099, 6000-6099, 7000-7099. Fresh test: **8000-8099**, opened exactly once, after tag `f3-frozen`. Calibration 1000-1099, validation 2000-2099 as in 19.1. All M4 thresholds, prompts and parameters are fixed on validation (nominal only) and recorded in the frozen record before 8000-8099 is touched.

**Not yet registered.** The hypotheses and the test protocol of the M4 upgrade for 8000-8099 are **not registered** (19.5 states that they are registered before the `f3-frozen` tag). The F1 and F2 hypotheses are also not registered. Note: 19.5 refers to its hypotheses as "19.6"; this amendment takes that number, so the hypotheses section will be numbered 19.7 (19.5 is not edited).

### 19.6b Binding definitions of the M4 upgrade (HUMAN decisions 2026-12-02)

This subsection is self-contained: the code and the tests are written against it, not against `docs/extension_design.md` 15 (where 15.1-15.3 are superseded for direction (f) wherever they differ: r_t is replaced by k_t, the post-directive estimate is the cap alone, the prompt gate is 1800 characters, the discard test is the ceil rule below). Status of every item: "HUMAN decision" = stated by the HUMAN on 2026-12-02; "design choice accepted by HUMAN 2026-12-02 (O-24/O-26)" = a design choice of design 15 or of the drafting, accepted by the HUMAN as a whole on 2026-12-02. Nothing in this subsection is still proposed. Assumption IDs A-50..A-55 are in Section 6.

**(0) Operating cell, model, budget (HUMAN decisions 2026-12-02).**
- **F2 training cell (answers the env-cell part of O-22):** N = 8, eta = 0.05 (rho = 1.6, K = 2, M = 4), i.e. the nominal env-v3.3 of `configs/lin2025_v3_3.yaml`. M4 is trained, validated and tested in this cell. The 9 cells of F-27 (19.2) are used as the scaling/sensitivity study of M1/M2 (non-learning; reported, not used to select the cell). O-20, O-21, O-23 and the recurrent-head part of O-22 stay open (19.4).
- **Test modes:** the OOD scenarios O1-O3 and S5 stay on the fresh test set 8000-8099 (as 18.2/18.9).
- **LLM:** model `qwen/qwen3.8-27b`; requests go through the pacer, the back-off and the cross-process lock of 19.3.
- **Hard call cap: 2 500 network calls** for the whole M4 (validation only computes thresholds and runs the pipeline check; no configuration is selected on validation; validation and test calls together count toward the cap). The LLM client must **refuse** any network call beyond the cap (no request is sent). Every HTTP request actually sent counts, retries after 429 included. The call counter is persisted in a file next to the pacer lock and incremented under the same flock before each HTTP attempt (429 retries count); it is shared by all processes, read at start, and its final value is stored in every manifest. Cached replays are not network calls and do not count. A call or retry that would exceed the cap is refused without a request, returns a distinguishable result, is logged with cause `budget_cap`, does not increment failures or http_429_failures, and the runtime applies the rule fallback. A refused call is not an infrastructure failure for the "not measured" test of 19.7; the number of calls made and refused is stored in every manifest. The cap is a client feature with its own tests (a mock transport: call 2 500 is sent, call 2 501 is refused without a request); it is code and needs its own tests-first step.

**(a) Window and per-slot quantities.** W = 10 slots. The window holds the last W slots played in one continuous run (seeds in ascending order, spec 18.9 "slow-loop state carried over"), carried across cycle boundaries, empty at the start of the run, never reset by an episode start (the GRU hidden state of F2 is reset at each episode; the window is not). `ArbiterRuntime` is created once per (checkpoint, mode) run with timeout_slots=1 and is not recreated per episode, so a directive active or pending at the end of cycle j stays active or pending at the start of cycle j+1. The E3 code path (run_episodes with its per-episode runtime and TIMEOUT_SLOTS = 2) is unchanged. Until the window holds W slots, the window components (v, k) cannot fire. Per slot s (outcomes only, no label, no seed, no OOD flag):
- `c_s = (successful tasks in slot s) / (tasks in slot s)`, all classes, unweighted; `c_s = 1` if slot s has no task. (A-51; design choice accepted by HUMAN 2026-12-02 (O-24/O-26))
- `b_s = 1` iff at least one Emergency task of slot s missed its deadline; `b_s = 0` otherwise, including a slot with no Emergency task. (A-53; HUMAN decision)
At the boundary before slot t (last window slot is t-1):
- `v_t = (1/W) sum_{s=t-W}^{t-1} (c_s - mean_c)^2`, population variance (divisor W). (A-51)
- `k_t = sum_{s=t-W}^{t-1} b_s`, an integer in {0, ..., W}: the COUNT of Emergency-miss slots in the window. It replaces the run length r_t of design 15.1 (the run length is not used anywhere in direction (f)). (A-53; HUMAN decision)
- `u_t = std_m V_m(s_t)`, the ensemble uncertainty of E-15 (5 centralised value heads), unchanged.

**(b) Hybrid trigger (new Trigger kind, e.g. `hybrid_window`; the E-15 `uncertainty_or_miss` kind and every E3 code path stay unchanged).**
Components: (i) `u_t > tau_u`; (ii-a) `v_t > tau_v`; (ii-b) `k_t >= tau_k`. Note: (i) and (ii-a) are strict, (ii-b) uses >=. Rule: **fire at slot t iff at least one non-inert component holds and no non-default directive is active or pending.** "Active or pending" = the behaviour of `two_timescale.py` line 74: `directive_for_slot(t)` is not the default directive, or a submitted directive has a start slot > t (this includes a fallback waiting for its effective slot). Cool-down = TTL. While active or pending: no new trigger and no second LLM call. The old `m_t > tau_m` is not part of this trigger.

**(c) Thresholds.** `tau_u`, `tau_v`, `tau_k` = the 0.95 quantile (`numpy.quantile`, default linear interpolation, as `scripts/e2_tune.py`) of u_t, v_t, k_t over all slots of nominal validation 2000-2099, played as one continuous run in ascending seed order under the fast loop with the default directive (`DEFAULT_DIRECTIVE`, no slow loop), **one set per checkpoint of the fast loop it is paired with** (O-25: the three F2 GRU checkpoints). Slots whose window is not full (the first W slots of the run) are excluded from the quantiles of v_t and k_t. Because k_t is an integer, a non-integer tau_k means that `k_t >= tau_k` is equivalent to `k_t >= ceil(tau_k)`; the stored value is the quantile as computed, the equivalent integer is also stored. The quantile level 0.95 is fixed and not tuned (HUMAN decision for tau_k; design choice accepted by HUMAN 2026-12-02 (O-24/O-26) for tau_u and tau_v). The threshold script: (1) asserts `info.get("ood") is None` on every step (the key is absent in nominal mode; `lin_env.py` sets `info["ood"]` only when OOD is active) and refuses any config that has an OOD scenario switched on; (2) refuses seeds outside 2000-2099; (3) writes `thresholds.json`, which enters the frozen record (`f3-frozen`). No OOD data (no O1-O3 window, no S5) enters any threshold, selection or prompt. (HUMAN decision; spec 19.1 seeds)

**(d) Degenerate and inert components (HUMAN decision 2026-12-02; no tuning).** Per component and checkpoint the validation fire rate is the fraction of validation slots (full-window slots for v and k; all slots for u) on which the component's own condition holds, measured on nominal validation under the default directive with no cool-down. A component is **degenerate** iff its validation fire rate is **> 50%** (strictly greater) or the component **never fires** (fire rate 0, which includes `tau_u = max u_t` under the strict comparison). A degenerate component is declared **inert for that checkpoint**: it is ignored by the rule (it can never fire), and for that checkpoint the finding states **"untested"** for that component. `tau_k = W` is not degenerate by itself (it fires on an all-miss window); `tau_v = 0` is not degenerate by itself (only the fire-rate tests decide). There is no re-tuning, no lowering of a quantile and no replacement statistic without a new registration (Rule 4). If all components of a checkpoint are inert, the M4 trigger never fires for that checkpoint and the finding states it. Also, if the fire rate of the union rule on validation (default directive, no cool-down) is > 50%, or the union never fires, the whole trigger of that checkpoint is degenerate and the finding states 'untested'. Thresholds are computed and written to `thresholds.json` before validating any slow-loop configuration and before `f3-frozen`.

**(e) Latency rule.** The binding rule is the ceil rule on `latency_s`; `inference_latency_ms > 1000` is its equivalent (1000.0 ms exactly is accepted). L = 0 only for rule and PD arbiters; LLM tests use latency > 0. The latency tested is `inference_latency_ms` (response time of the final request attempt; pacing and back-off waits, `rate_limit_wait_ms`, are excluded, spec 18.9/19.3). `ArbiterRuntime(timeout_slots = 1)`; the answer is discarded iff `ceil(latency_s / 1.0 - 1e-12) > 1`, which for latencies with millisecond resolution equals `inference_latency_ms > 1000`. Discard: the answer content is not used; the RuleArbiter directive for the same summary is applied with `source = fallback_rule`, `n_fallbacks` incremented. **Effective slot t + 1 in both cases** (accepted answer: L = 1; discard: decided when the 1 s deadline passes, i.e. at the start of slot t + 1, the rule directive starts at that same slot); until t + 1 the previously active directive or the default stays. Invalid or unparseable JSON, a failed call (429 after `max_retries = 5`, timeout): fallback effective at t + L as before. The S5 fault injector (2.5 s latency) therefore falls back at t + 1. The rule and PD arbiters have L = 0. (A-52; HUMAN decision for the 1000 ms discard; the t + 1 reading is a design choice accepted by HUMAN 2026-12-02 (O-24/O-26))

**(f) Prompt (new builder; E3 prompts and `arbiter_summary` stay byte-identical).**
- Inputs: `arbiter_summary(...)` (unchanged function and output), the reference directive, and the trigger statistics `(u_t, v_t, k_t)` passed as **a separate argument** to the new prompt builder (never added to the summary dict). A regression test renders the three E3 templates P1-P3 on the E3 fixtures and checks them byte for byte (sha256) against `results/e3_frozen_2026-12-01/frozen.json`.
- Five blocks, in this order, each started by a fixed header line `ROLE`, `CONSTRAINTS`, `STATE`, `RULES`, `OUTPUT`:
  1. ROLE: one sentence: central arbiter of a UAV edge network that sets hard limits for the next slots; classes 0 Emergency (weight 3), 1 Important (2), 2 Normal (1).
  2. CONSTRAINTS: Directive schema E-13 and bounds. **The hard bound range is shown: `alpha_cap` = 3 numbers in [0.0, 2.5]** (order Emergency, Important, Normal); `reserved_subcarriers` = list of at most M - 1 distinct integers in [0, M - 1]; `class_first` must be `false`; `ttl_slots` = integer >= 1 (suggested value as in the frozen template); `source` = `"llm"`; no other field.
  3. STATE: one line of key=value per group: slot, slots_left, per-class success counts of the last slot and of the cycle so far, per-UAV previous load and misses, n_subcarriers, `u_t`, `v_t`, `k_t`, and the pre/post estimates of (g). **The reference caps** (the reference directive of 18.10: a_E, a_I, a_N and the reserved set, labelled "reference") are shown here, next to the hard bound range of block 2.
  4. RULES: at most five short if-then lines, fixed and frozen (content classes: lowering a_I and a_N saves energy for later Emergency tasks; reserving subcarriers protects Emergency transmissions but removes carriers from the others; if k_t is high lower a_I and a_N; if the state looks normal keep the caps high). No scenario name, no description of OOD windows.
  5. OUTPUT: "Answer with exactly one JSON object with the keys alpha_cap, reserved_subcarriers, class_first, ttl_slots, source. No explanation, no other text, no markdown."
- **Forbidden words, enforced by a test** (case-insensitive, anti-leak of OOD/test labels): "window" (use "recent slots"), "surge", "drop", "concentration", "scenario", "OOD", "seed", "fault", "attack". Nothing else from outside the summary and (u_t, v_t, k_t): no OOD id, no window flag, no ground-truth label.
- Budget: target <= 600 tokens. **Gate: `len(prompt_text) <= 1800` characters**, built on the worst-case summary (N = 24, all counts non-zero, 5-digit numbers). The proxy `ceil(len/4)` is optimistic for JSON-like text, so the gate uses 3 characters per token; the real `usage.prompt_tokens` is reported in every real run and any proxy mismatch is reported, not hidden. The whitespace word count is reported, not gated. (HUMAN decision: 1800 characters)
- Reference directive (O-25): the frozen rule of 18.10 (a_I 1.5, a_N 0.25, r 0, `RuleArbiter.decide(summary)`); no new rule tuning for M4.

**(g) Pre/post-directive estimates (E-21).** Fields of the arbiter summary only. For class c: `F_c = energy_frac_by_class[c]`, `R = slots_left`. Pre: per-class success fractions of the last slot and of the cycle so far ("n/a" if count is 0), and `F_c`. Post: the energy allowance of the E-11 cap alone, `allow_c(a) = F_c * min(1, a / R)` (exact for the class mean because `e_cap` is linear in E), shown for the default a = 2.5 and for the caps `a_c^ref` of the reference directive, rounded to 3 decimals. No success prediction, no model of the environment. (A-50; HUMAN decision: the cap alone; showing both a = 2.5 and the reference caps is a HUMAN decision of 2026-12-02)

**(h) Fast loop pairing and u_t for the GRU variant (O-25).** M4 is paired with the F2 GRU fast loop; thresholds are per GRU checkpoint. **HUMAN decision (A-55): the GRU critic keeps its 5 ensemble value heads** (bootstrap masks as E-15), so that u_t = std_m V_m(s_t) exists. Whether the heads are recurrent is still part of O-22 (open). If a checkpoint nevertheless has no ensemble heads, component (i) does not exist for it and is "untested" (like an inert component); the trigger then uses (ii-a) and (ii-b) only.

**(i) Run discipline.** No M4 run (thresholds, validation, test) splits its seed list across workers or processes: each (checkpoint, mode) is one continuous run in ascending seed order, because window, directive and runtime state are carried across cycles. Parallelism is across (checkpoint, mode) pairs only. Real LLM calls need their own approval (O-19 covered E2/E3 only), inside the cap of (0).

**(j) Threshold report (per checkpoint, from the validation run).** For each of u_t, v_t, k_t: the threshold (and for k_t the integer equivalent), the fire rate of the component, the number of distinct values, the inert/degenerate flag with the reason. For k_t: the full distribution, i.e. the fraction of full-window slots for each value 0..W. For v_t: the number of distinct values and the fraction of zeros. The fraction of slots with no Emergency task (b_s = 0 by convention), the fire rate of the hybrid rule, and the expected LLM calls per cycle on validation: (1) raw = number of slots with the rule condition true / 100 cycles (no cool-down); (2) with cool-down simulated by blocking the next `ttl` slots after each fire (ttl = 2, the frozen P3 hint of 18.10; design choice accepted by HUMAN 2026-12-02 (O-24/O-26), for this report only). Both are descriptive and fix nothing; they are compared with the 2 500-call cap of (0) before any real call.

**(k) Tests first (seen failing before code; no network).** (1) k_t: sums of b_s over a hand-made window (k = 0..W), carried across a cycle boundary, empty at run start (no fire in the first W slots), `>=` at tau_k, a slot without an Emergency task has b = 0. (2) v_t: population variance, c_s = 1 on an empty slot. (3) Thresholds: quantile of a known series, non-full windows excluded, integer equivalent of tau_k, degenerate/inert flags (fire rate 0, fire rate > 50% but not exactly 50%, and tau_k = W with fire rate > 0 NOT flagged; that case needs a fixture with fire rate > 0, because a 0.95 quantile at W implies >= 5% of full-window slots at W), inert component never fires, all inert never fires; the script raises if `info.get("ood")` is not None on any step and on seeds outside 2000-2099. (4) Rule: no fire while a directive is active or pending (including a fallback waiting for t + 1); fires on u alone; strict vs >= comparisons. (5) Prompt: five headers in order, schema keys and the bound range [0.0, 2.5], reference caps present, forbidden words absent (matched as whole words, case-insensitive, regex `\b(window|surge|drop|concentration|scenario|OOD|seed|fault|attack)\b`; the fixed RULES text must not contain any of them), `len <= 1800` at N = 24, estimates equal `F_c * min(1, a / R)`, `arbiter_summary` output unchanged, E3 templates byte-identical. (6) Latency: 1000 ms accepted at t + 1 with source llm; 1001 ms discarded, rule directive at t + 1 with `fallback_rule`; waits excluded; invalid JSON falls back at t + L. (7) Seed list is not split. (8) Call cap: with a mock transport, calls up to 2 500 are sent and call 2 501 is refused with no request sent and cause `budget_cap`. (8b) Two clients sharing one counter file never send more than 2 500 in total. (9) With a real client, fake clock and fake transport, `inference_latency_ms` and `rate_limit_wait_ms` are logged separately and pacing/back-off waits never enter the discard decision. (10) 429 retries count against the cap and a refused call does not increment failures/http_429_failures. (11) The cap is checked inside the retry loop: a retry beyond the cap is refused and logged `budget_cap`. (12) With FaultInjector (2.5 s latency, invalid JSON) and with a `budget_cap` refusal over a full episode: viol == 0 and reserved_violations == 0 (G-E4) and every applied directive has class_first=False. (13) Trigger decisions and prompt text are identical for a run with info['ood'] set and the same run with the key removed. (14) A client failure with latency > 1 s is classified infrastructure, not discard.

### 19.7 Hypotheses of the M4 upgrade (HUMAN-approved 2026-12-02)

This section supersedes the 'Not yet registered' paragraph of 19.6 and the 'proposed' wording of item 1 in 19.6. H-M3 is not defined (the HUMAN gave two thresholds); the hypotheses are H-M1, H-M2, H-M4. Registered before any M4 code or run; test seeds 8000-8099 untouched. Numbers below are HUMAN decisions of 2026-12-02 unless a line says "design choice accepted by HUMAN 2026-12-02 (O-24/O-26)". 19.5 pointer: the hypotheses referred to as 19.6 in 19.5 are in 19.7 (19.5 is not edited).

**Setting.** Environment env-v3.3, cell N = 8, eta = 0.05 (19.6b (0)), POS, SIC. Fast loop = the frozen F2 GRU checkpoints (3 training seeds), i.e. O-25. Slow-loop definitions: 19.6b. Compared arms (all on the same GRU checkpoints and the same task streams, A-36):
- **A0 fast loop alone:** GRU fast loop, default directive, no slow loop.
- **A1 M4-rule:** GRU fast loop + hybrid trigger (19.6b) + triggered rule arbiter (frozen 18.10 rule: a_I 1.5, a_N 0.25, r 0), L = 0.
- **A2 M4-LLM:** GRU fast loop + hybrid trigger + the 5-block prompt, real LLM client `qwen/qwen3.8-27b` with the 19.3 pacer, the 2 500-call cap, 1000 ms latency bound, rule fallback.
- References (reported only): UB-H-prio; DecOpportunisticPacedPrio (frozen 18.10 configuration) and the other F-27 policies at the cell; the 9-cell F-27 results as the scaling/sensitivity context of M1/M2 (non-learning).

**Seeds and modes.** One opening of 8000-8099 after `f3-frozen`: nominal, O1 Emergency surge, O2 CPU drop, O3 load concentration (HUMAN decision: kept), plus S5 (local fault injector, no API cost: FaultInjector(MockLLMClient) with 2.5 s latency on 25% and invalid JSON on 25% of calls as 18.9; it checks the fallback and G-E4 only). Each (checkpoint, mode, arm) is one continuous run in ascending seed order (19.6b (i)). The A2 test calls count toward the 2 500-call cap together with validation.

**Statistics (as 18.2/18.9).** Paired differences over the 100 episodes of each mode; learned arms use the per-episode mean over the 3 checkpoints; pooled OOD = O1 + O2 + O3 (300 episode pairs; episodes without Emergency tasks in the OOD window dropped); percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0. The CI rule is as in 18.2: a hypothesis with a gain threshold passes only if the mean paired difference is >= the threshold **and** the CI lower bound is > 0.

**Primary metric:** Emergency success in the OOD window slots (class 0 successes / class 0 tasks in the three window slots), pooled over O1-O3.

**Hypotheses.**
- **H-M1 (value of the hybrid-triggered slow loop, rule arbiter):** A1 minus A0, primary metric, **>= +3.0 pp** with CI lower bound > 0, **and** the WS guardrail below.
- **H-M2 (value of the LLM over rules under the same trigger):** A2 minus A1, primary metric, **>= +2.0 pp** with CI lower bound > 0, **and** the WS guardrail below for A2.
- **WS guardrail (HUMAN decision):** WS(slow-loop arm) >= WS(A0, fast loop alone) - 1.0 pp, compared on the mean paired difference; the 95% paired bootstrap CI of that difference is **reported, not a pass condition**. Applied to A1 (for H-M1) and to A2 (for H-M2), on the nominal mode and on the pooled OOD episodes (reading, see report). If the guardrail fails, the hypothesis it belongs to is reported as failed regardless of the OOD gain.
- **H-M4 (against structure):** WS and Emergency success of A2 versus the frozen DecOpportunisticPacedPrio, nominal and OOD: reported whatever it is, no threshold (as H-E3).
- **G-E4 (safety, deterministic):** zero executed actions outside the active directive and zero constraint violations (estimated energy <= e_cap(E, R, min(alpha, a_c)); no non-Emergency offload on a reserved subcarrier; 14.3) in every slot of every run of A1 and A2, including S5. Any violation fails the gate and the result is reported as unsafe.
- **Valid only if measured (HUMAN decision):** the LLM arm is "not measured" iff the fraction of its calls failed by infrastructure (HTTP 429 after max_retries, network error, no response) is **> 50%** (strictly greater); denominator = all network calls of the arm pooled over modes and checkpoints, S5 excluded. Infrastructure only: discards by the 1000 ms rule and invalid JSON are LLM outcomes, stay in the arm, are reported by cause, and H-M2 is evaluated as is. The failure cause of each call is taken from the client log (error, http_status), not from the runtime: a failed call with error != None is infrastructure even if its latency also exceeds 1 s. Calls refused by the budget cap are reported per arm as a fraction of triggered calls, next to the H-M2 result (reported only; no threshold). If the arm is not measured, H-M2 is "untested".
- **Inert components (19.6b (d); consequence accepted by HUMAN 2026-12-02 (O-24/O-26)):** a degenerate component (fire rate > 50% or never fires on validation) is "untested". H-M1/H-M2 are evaluated on the arms as run. For a checkpoint whose components are all inert, A1 = A0 and A2 = A0; if that holds for >= 1 of the 3 checkpoints, the hypotheses are reported as "untested for checkpoint c" and also on the remaining checkpoints, labelled. One inert component does not make a hypothesis untested; the finding lists the active components.
- **Statistical conventions:** the WS guardrail is a point-estimate condition on the mean, with its CI reported (see above). The bootstrap resamples episodes although slow-loop state carries over (known approximation, as 18.9). No multiplicity correction; hypotheses are reported individually. "Untested" / "not measured" = the condition needed to measure the hypothesis was not met; it is neither passed nor failed and is not counted in any pass rate.

**Cost and diagnostics (reported, no threshold):** LLM calls per cycle (per mode, per checkpoint; plus the expected calls per cycle on validation from 19.6b (j)) and calls made against the 2 500 cap; triggers per cycle by component (u, v, k) and directive-slot fraction; `inference_latency_ms` (median, p90, max) and the fraction discarded by the 1000 ms rule; `rate_limit_wait_ms` (total, per call); fallback rate by cause (429 after retries, timeout/discard, invalid JSON, budget cap); real `usage.prompt_tokens` and completion tokens against the proxy and the 1800-character gate; the llm_client type (`real`/`mock`) and the model name in every manifest; thresholds and fire rates per checkpoint from `thresholds.json`.

**Result record.** Finding **F-29** (F-27 = F1 sweep, F-28 = F2 GRU result, F-29 = M4 result). Reported on 8000-8099 whether the hypotheses pass or not (Rule 4); MockLLM results are pipeline checks only; the old E3 numbers (7000-7099) are not reused as evidence for M4.

**Dependencies:** F2 must be trained, selected on validation and frozen first; thresholds per GRU checkpoint come after that; real LLM calls need their own approval, inside the 2 500-call cap; 8000-8099 is opened once.

### 19.7b Re-selection of the non-API slow-loop configurations on the GRU fast loop (HUMAN decision 2026-12-02)

Binding text, written before any re-selection run, before `f3-frozen` and before 8000-8099 is opened. It amends 19.5, 19.6b (0), (e), (f) and 19.7 only where listed in "Changed meanings" below; nothing else in 19.6b/19.7 changes. Assumption IDs A-60..A-63 are in Section 6. Status: every item is a HUMAN decision of 2026-12-02 (re-selection, grids, rule; answers Q1-Q3 and A-60..A-63 accepted).

**Why.** 19.7 fixed A1's rule arbiter and the DecOpportunisticPacedPrio reference to the 18.10 selections. Those were chosen against the MLP fast loop (WS_fast = 0.43329, 18.9/18.10). The fast loop of direction (f) is the frozen F2 GRU (F-28), so the selections are redone against it.

**Scope.** Three methods, 12 configurations each (36 configurations), nominal validation only: (1) DecOpportunisticPacedPrio (becomes the H-M4 reference); (2) the rule arbiter (becomes the rule of A1, the rule fallback of A2 and the reference directive of the A2 prompt); (3) the PD arbiter (reported reference only; not an arm). Run count: the rule and PD are each run on 3 checkpoints, 12 x 3 = 36 runs each = 72 runs of 100 episodes, plus 12 heuristic runs of 100 episodes. The LLM arm is not tuned here (19.6b (0): no LLM configuration is selected on validation; no API call, `llm_client = "none"`).

**Seeds and data.** Validation 2000-2099, nominal mode only (no OOD, no 5000-7099, no 8000-8099). The new re-selection script itself (not `run_m4_episodes`, which only checks that the seed list is ascending and contiguous per 19.6b (i)) must: assert every seed is within 2000-2099; assert `info.get("ood") is None` on every reset (and refuse a config with an OOD scenario on); refuse an existing output folder (as `e2_tune.py` lines 204-206). These are tests-first items. The same validation seeds were already used for the E2/E3 selection and for the thresholds; this is disclosed.

**Fast loop and reference.** `final.pt` of `fast_loop_gru_seed{0,1,2}` (`results/f2_runs_2026-12-02/`, F-28; sha256 in the manifest), the learner bound to the env as in the F-28 evaluation. WS_fast = **0.45457** = mean WS of A0 (GRU, default directive, no slow loop) on 2000-2099 over the 3 checkpoints (`results/f2_eval_2026-12-02/gates.json`, `ws_gru_mean` = 0.4545702080601491). Threshold = WS_fast - 1.0 pp = **0.44457** (0.4445702080601491; tolerance 1e-12 as `select_e3`). WS_fast is read from that stored file, not re-estimated. (A-60)

**Selection rule (as 18.9, `select_e3`; same for the three methods).** Among the configurations with mean WS >= 0.44457, choose the one with the highest mean Emergency success (`success_E`); if none qualifies, the one with the highest mean WS; remaining ties: the first listed. **Means are the pandas groupby means over all (checkpoint, episode) rows with NaN skipped, exactly as `_grid` in `scripts/e2_tune.py`** (`success_E` is NaN in an episode without Emergency tasks, `metrics.py:91`; for a single-checkpoint method the same code gives the plain episode mean). eps_E does not enter selection (it stays 0.50 inside the PD dual update). Violations (`violations`, `reserved_violations`) are reported per configuration and must be 0 for the selected rule (G-E4 pipeline check); not a selection criterion. (A-60)

**Reported per configuration, not used for selection.** Mean paired difference to A0 (same GRU checkpoint and seeds; A0 per-episode values from `results/f2_eval_2026-12-02/eval_fast_loop_gru_seed*.json`) in WS and in `success_E`, with the 95% paired percentile bootstrap CI (10 000 resamples, RNG seed 0), plus `n_triggers` and `n_directive_slots` per cycle. A selected rule with a near-zero effect (including a difference of zero) is possible and is reported as such; it is not a reason to re-select.

**Grids (the E2 grids of `scripts/e2_tune.py`, 18.8, unchanged; class_first = False everywhere).**
- DecOpportunisticPacedPrio(m = 2, k, s): `HEUR_GRID` = k in {2, 3} x s in {1, 1.25, 1.5, 1.75, 2, 3} (12), code order (k outer, s inner).
- PD arbiter: `PD_GRID` = eta_E in {0.1, 0.3, 1, 3, 10, 30} x lambda_0 in {0, 0.5} (12; eta_E outer); eps_E = 0.50; directive at the start of every cycle, ttl = H, no reservation.
- Rule arbiter: `RULE_GRID` = a_I in {2.5, 1.5} x a_N in {1.0, 0.5, 0.25} x r in {0, 1} (12; a_I outer, then a_N, then r); a_E = 2.5; ttl = 3 (the `RuleArbiter` default and the 18.8 value).

**How each method is run (A-61, A-62, A-63).**
- *DecOpportunisticPacedPrio* (non-learning, independent of the fast loop): run as in E2 (`_job` kind `heuristic`: per seed `env.reset(seed)`, `default_rng(seed)`, no directive, no checkpoint). **The selection cannot change by construction:** in the stored `results/e2_heuristic_grid_2026-12-01/grid.csv`, config 10 (m 2, k 3, s 2) has WS 0.460026 and success_E 0.475429; the only configuration with a higher success_E is config 11 (WS 0.358703 < 0.44457), so config 10 qualifies and is the maximum under both thresholds. The 12 results are recomputed only as a determinism control and must equal `grid.csv` to 1e-12; the selection is then the 18.10 one (the rule is applied again for the record). (A-63)
- *Rule arbiter*, evaluated exactly as arm A1 will run on test: GRU fast loop + hybrid trigger (19.6b (b)) with the per-checkpoint thresholds and inert flags of the `thresholds.json` written by `scripts/m4_thresholds.py` (19.6b (c), (j)), loaded with `trigger_from_thresholds(path, checkpoint)` in `src/uavmec/control/m4.py` (schema `m4_thresholds_v1`; returns a `HybridTrigger` with inert components disabled), and `run_m4_episodes(env, learner, seeds, trigger, arbiter = rule, fallback = rule)`. Seeds 2000-2099 ascending, **one continuous run per (configuration, checkpoint)**: one window and one `ArbiterRuntime(timeout_slots = 1, force_edf = True)` for the whole run, a pending directive carried across episodes (19.6b (a), (i)); L = 0. Parallelism only across (configuration, checkpoint) pairs. `thresholds.json` is computed first (19.6b (d)) and is the one that enters the frozen record; it does not depend on the rule (default directive, no slow loop). The old E2 trigger (`Trigger`, u or m) and `run_episodes` are not used for the rule. A checkpoint with an all-inert trigger is run as normal and the trigger never fires there (it behaves as A0, as it will in A1); partial inertness (some components inert) also dilutes between-configuration differences and is reported per checkpoint. If every number ties across configurations, the first listed (a_I 2.5, a_N 1.0, r 0) is selected and the finding says that the trigger decided nothing. (A-61)
- *PD arbiter*, as E2 ran it, with the GRU in place of the MLP: `run_episodes` with `SlowLoop("pd", arbiter = PDArbiter(eta_E, 0.50, lambda_0, class_first = False))`; no trigger, no window; a directive is submitted at slot 0 of every episode (ttl = H, L = 0); a **per-episode `ArbiterRuntime` with the default `timeout_slots = 2`** (unlike the rule runs, which use one continuous runtime with timeout 1; irrelevant for L = 0); lambda_E is updated once per episode from the Emergency miss fraction of that episode, **skipped when the episode has no Emergency task**; lambda_E carried across the 100 episodes in ascending seed order, one run per (configuration, checkpoint) (14.4, 18.8). `run_m4_episodes` cannot run PD without new code (no per-cycle `end_cycle`, no slot-0 submission), and PD is not triggered by design, so the hybrid trigger does not apply; the form needs no new code. PD is reported only: its choice affects no hypothesis. (A-62)
- Every run stores config, git commit hash, seeds, timestamp, checkpoint sha256, `thresholds.json` sha256, `llm_client = "none"` (Rule 4). Output goes to a new folder (e.g. `results/f3_reselect_2026-12-02/`), never over an existing one. Three `selection_*.json` files hold the 12 rows per method, the threshold 0.44457, the qualifying set and the choice.

**Use of the selections (replaces the 18.10 configurations in 19.6b/19.7).**
- **A1:** the rule selected here replaces the 18.10 rule (a_I 1.5, a_N 0.25, r 0), L = 0.
- **A2 rule fallback:** the same selected rule. Before this amendment: 19.6b (e) says "the RuleArbiter directive for the same summary" without parameters, 19.6b (f) names "the frozen rule of 18.10 (a_I 1.5, a_N 0.25, r 0)" as the reference directive, and 19.7 says only "rule fallback" for A2. Now the runtime fallback of A2 (`ArbiterRuntime(fallback_rule)`) and the reference directive of the prompt (STATE-block caps and the post-directive estimates of 19.6b (g)) are explicitly **the selected rule**, one and the same object as in A1. The runner passes that one object to `arbiter` (A1), `fallback`, and `M4LLMArbiter(client, rule, reference = None)` so that STATE caps, (g) estimates and fallback cannot diverge. The tests keep their own fixture rules (19.6b (k)); a new regression test checks that for a given rule object the prompt's reference caps, the (g) estimates and the fallback directive come from it. The 1800-character prompt gate (19.6b (f)) is re-run with the selected rule.
- **H-M4 reference:** the selected DecOpportunisticPacedPrio replaces DecOpportunisticPacedPrio(2, 3, 2) of 18.10 (by construction it is the same configuration, see above); DecOpportunisticPaced(2, 2) and the other references of 19.7 are unchanged.
- **PD:** the selected PD is a reported reference only; on 8000-8099 it is run in the form above.
- **History.** The 18.10 selections, the frozen record `e3-frozen` (sha256 3a7e3b1e...) and the F-25/F-27 numbers are kept as history, not deleted. Results under the old configurations are not part of any 19.7 test and are not reused as evidence for M4. F-27 stays a descriptive sensitivity result with the 18.10 constants.
- The three selected configurations and `thresholds.json` enter `frozen.json` of `f3-frozen`. The result is a finding (number assigned when written) and a log entry.

**Order of work.** (1) `thresholds.json` per GRU checkpoint (19.6b (j)); (2) re-selection on validation (this section; no API); (3) F3 freeze; (4) 8000-8099 once. The re-selection script (rule runs via `run_m4_episodes`, PD and heuristic runs as E2, `select_e3` reused) is tests-first and not written yet.

**Changed meanings (places in 19.5, 19.6b, 19.7 that this section changes).**
1. 19.7 Setting, A1: "frozen 18.10 rule: a_I 1.5, a_N 0.25, r 0" becomes "the rule arbiter selected in 19.7b".
2. 19.7 Setting, A2: "rule fallback" becomes explicit: the rule selected in 19.7b.
3. 19.7 References and H-M4: "DecOpportunisticPacedPrio (frozen 18.10 configuration)" becomes the configuration selected in 19.7b (the same one by construction). The "other F-27 policies at the cell" keep the 18.10 constants (history, descriptive).
4. 19.6b (f) last bullet (reference directive, O-25): "the frozen rule of 18.10" becomes the rule selected in 19.7b; it feeds the STATE-block reference caps and the estimates of (g) (A-50).
5. 19.6b (e): the rule directive applied on discard or failure is that of the selected rule (the text names no parameters; stated here).
6. 19.6b (0): "no configuration is selected on validation" now reads "no LLM configuration is selected on validation"; the non-API configurations are selected on validation by 19.7b. The 2 500-call cap is unaffected (19.7b makes no call).
7. 19.6 "parameters ... fixed on validation" now includes these three selections.
8. 19.6b (j): descriptive only, unchanged. A1's rule has ttl = 3 and fires at most once per 3 slots; the ttl = 2 expected-calls figure of (j) is an A2 hint figure (the frozen P3 hint) and is not the rule's ttl. The re-selection reports the actual triggers per cycle per configuration (`n_triggers`, `n_directive_slots`). On discard or failure in A2 the fallback rule applies with ttl 3 (as before).
9. **19.5 amended:** `frozen.json` also lists the three `selection_*.json` files and their sha256.

### 19.7c Operating rules of arm A2 and the M4 test runner (HUMAN decisions 2026-12-02)

Binding text, written before any A2 code, before any real LLM call, before `f3-frozen` and before 8000-8099 is opened. It amends 19.3, 19.5, 19.6b and 19.7 only where listed in "Changed meanings" below; nothing else changes. Assumption IDs A-64..A-69 are in Section 6. Status: every item is a HUMAN decision of 2026-12-02 (including the pacing numbers, answered the same day).

**Arms (unchanged).** A0, A1 and A2 are exactly as in 19.7 and 19.7b. A2 = GRU fast loop + hybrid trigger (19.6b (b)) + 5-block prompt (19.6b (f)) + real LLM `qwen/qwen3.8-27b`; its fallback and the prompt reference directive are the rule selected in 19.7b (a_I 1.5, a_N 1.0, r 0, a_E 2.5, ttl 3), one object. DecOpportunisticPacedPrio(2, 3, 2) stays the H-M4 reference (no LLM). S5 is unchanged (19.7: FaultInjector(MockLLMClient), no API). A0, A1 and S5 make no API call and run as 19.7 says.

**Thresholds.** `results/m4_thresholds_2026-12-02_frozen/thresholds.json`, sha256 `1ad7b4e42408fd2242cf5da637c662fcd37631b84381a1a3e046b45e42032ac6`, one set per checkpoint (loaded with `trigger_from_thresholds`); the sha256 is recorded in `f3-frozen`.

**(a) Call cap.** Hard cap **2 500 HTTP requests** for the whole A2 test (8000-8099, all 12 runs together). The counter file is **new and starts at 0**; its path is fixed in the frozen record (next to the pacer lock, as 19.6b (0)); validation made 0 counted calls. The mechanics of 19.6b (0) are unchanged (checked under the flock before every HTTP attempt; a call beyond the cap sends no request, returns `BudgetRefusal`, cause `budget_cap`, no increment of failures or http_429_failures, rule fallback). With no retry (b), every triggered call is at most one request, so the cap equals the maximum number of non-cached triggered calls; the final counter value is stored in every manifest.

**(b) No retry after HTTP 429; rule fallback (A-64).** The A2 client has no back-off (`retry_429_s = ()`, `backoff_base_s = None`): **exactly one HTTP request per triggered call**. A 429, a timeout or any other client error returns `("", latency)`; the runtime applies the rule fallback (`source = fallback_rule`, `n_fallbacks` incremented). Timing of the fallback (A-64):
- a **failed request** (429, timeout, other error; the attempt has a positive latency): the fallback directive is effective at t + 1 (L = ceil(latency) >= 1; a 429 is faster than 1 s, so L = 1; a timeout gives latency > 1 s and the fallback is effective at t + `timeout_slots` = t + 1);
- a **refused call** (cap reached; no request, latency 0): the fallback directive is installed at slot t itself (the runtime gets latency 0 and an empty answer; this is the existing `BudgetRefusal` behaviour);
- tests give every failed attempt a positive latency; a **timeout returns the constant client timeout** (`timeout_s`, 2.5 s) as its latency, not a measured duration; `inference_latency_ms` statistics (median, p90, max) cover **answered calls only** (error is None), failed and refused calls are excluded from them.
No second request is sent for the same trigger; the next request is made only at a later trigger, after the pacing of (c). The fallback directive has ttl 3 (the 19.7b rule) and blocks further triggers while it is active or pending (19.6b (b)), exactly like a cool-down. This replaces, for A2 only, the "429 after `max_retries = 5`" wording of 19.6b (e) (the client keeps the retry feature; A2 does not use it).

**(c) Adaptive pacing (A-65; HUMAN decision for the numbers; fixed a priori, never tuned on any real call).**
- Base minimum interval between request starts `p_base` = **1.0 s** (E3 used 0.5 s, 18.9 / P-043). Current interval `p` starts at `p_base`.
- After an HTTP 429 response: `p <- min(p_max, 2 p)`, `p_max` = **8.0 s**; the success streak resets to 0. A doubling is counted only when `p` actually changes (at `p_max` a further 429 changes nothing and is not counted).
- A **success** is a client-level success: a response received without client error (HTTP 2xx, parsed), **even if the answer is later discarded by the 1000 ms rule or is invalid JSON**. After **N = 5** consecutive successes: `p <- max(p_base, p / 2)` (counted as a halving only if `p` changes) and the streak resets to 0. A non-429 failure (timeout, other error) leaves `p` unchanged and resets the streak. A refused call (no request) changes nothing.
- `Retry-After` headers are ignored. The "request start" is `t0`, the clock read after the pacing sleep, as in the client now. `p` is a **minimum gap** between request starts: the actual wall wait is `min(last_start + p - now, p)` and is often 0 because the simulation takes time between calls.
- `p` and the streak are shared by all 12 runs (one client, (f)) and are never reset between runs. **Client code change (tests first):** `min_interval` becomes the adaptive `p`; the call log records `p` used for the call, the streak, and `rate_limit_wait_ms`; the manifest stores final `p`, number of doublings, number of halvings and a histogram of `http_status` of failed requests.
- **Latency (checked in `llm_client.py`):** `inference_latency_ms` is the duration of the single request attempt only; the pacing sleep is added to `wait_s` / `rate_limit_wait_ms` and is never part of `latency_s`. Therefore **pacing waits do NOT count toward the 1000 ms rule of 19.6b (a)/(e) and never produce a discard**; the spec already says this (19.3, 19.6b (e)) and this section keeps it. Wall-clock pacing does not advance simulated time.
- Tests (mock transport, fake clock): doubling on 429 up to `p_max`, no count at `p_max`; halving after exactly 5 successes down to `p_base`; a discarded or invalid-JSON answer counts as a success for the streak; a non-429 failure leaves `p` and resets the streak; the wait is in `rate_limit_wait_ms` and not in `inference_latency_ms`; a 1.0 s pacing wait with a 900 ms response is accepted; no second request after a 429.

**(d) Fallback labels (A-67; HUMAN decision: four labels, reports use `cause`).** Every A2 slot record gets a field `fallback_reason` in {`none`, `rate_limit_429`, `quota_exhausted`, `timeout_or_error`}, **in addition to** the existing 19.7 `cause` field, which is kept unchanged (`ok`, `infra_429`, `infra_timeout`, `infra_other`, `discard`, `invalid_json`, `budget_cap`, or null when no call was made). The label is written on the slot where the call was issued; every slot without a call, and every call with cause `ok`, has `none`. **Reports (fallback rates, H-M2 text) use `cause`;** `fallback_reason` is the per-slot summary label only. Mapping:

| `cause` | `fallback_reason` | infrastructure for the "not measured" test |
|---|---|---|
| null (no call), `ok` | `none` | no |
| `infra_429` | `rate_limit_429` | yes |
| `budget_cap` | `quota_exhausted` | no |
| `infra_timeout`, `infra_other` | `timeout_or_error` | yes |
| `discard` (answer later than 1000 ms) | `timeout_or_error` | no (LLM outcome) |
| `invalid_json` | `timeout_or_error` | no (LLM outcome) |

`quota_exhausted` means **only the local 2 500-request cap** of (a). Provider-side errors such as HTTP 402 or 403 are `infra_other` (hence `timeout_or_error`), and the manifest stores the histogram of their `http_status`. The label is a pure function of `cause` (tested). Every A2 slot record also carries `run_id` (checkpoint, mode) and `global_call_index` (the order of the call over the whole pass, from 0; null if no call at that slot).

**(e) "Not measured" rule: unchanged, defined exactly, risk stated (MED-4, MED-6).** The 19.7 rule is kept: A2 is "not measured" iff the infrastructure fraction is > 50% (strictly). **Exact definition:** over the A2 client log entries pooled over all modes and checkpoints (S5 excluded), numerator = entries with `cause` infra_* (`infra_429`, `infra_timeout`, `infra_other`); denominator = entries with `cached == False` and `error != "budget_cap"`. The A2 client uses **`cache_dir = None`** (no cached replay exists; the `cached == False` condition is kept as a guard). **Risk, stated now:** (1) no retry means a call that a retry would have rescued is now an infrastructure failure at its first 429; with a quota like P-045 (about one admitted request per 250 s after the first ~47) the fraction can exceed 50% even with pacing at 8 s. (2) Every failed or refused call installs the ttl-3 rule directive, which blocks further triggers like a cool-down, so under heavy 429 A2 behaves more and more like A1 and the H-M2 difference tends to 0, while "not measured" fires only above 50%: between 0% and 50% failures A2 is "measured" but diluted. This is reported by `cause` (calls, failures, share of triggered calls that ended in the rule fallback), not corrected; the threshold is not changed after the fact. If it fires, H-M2 is "untested".

**(f) Balanced order and run objects (A-66; HUMAN decision: rotate the start of each round).** The 12 runs (3 checkpoints x modes nominal, O1, O2, O3) are **interleaved round-robin at episode level**. The base list is mode (nominal, O1, O2, O3) outer, checkpoint (0, 1, 2) inner = runs 0..11. For round i = 0..99 (seed 8000 + i), the runs are played in the order starting at run `i mod 12` and wrapping around; episode i of every run is played before episode i + 1 of any run (deterministic; no randomness). Seeds are ascending and contiguous within each run (19.6b (i), `check_run_seeds`, test (7)).
- **One env object and one learner object per run (12 of each).** Only the client is shared by the runs (pacer `p`, streak, counter, call log, lock). Reason: the recurrent learner binds to one env (`bind_env`, `_slot_index`, `_previous` asserts in the recurrent fast-loop code); sharing an env or learner across runs would break those asserts and mix state.
- Each run keeps its **own continuous state** (slot window, `ArbiterRuntime(timeout_slots = 1, force_edf = True)`, pending directive, absolute slot time `t_abs`, trigger) independent of the other 11; state is reset only between runs, never between a run's episodes (19.6b (a) unchanged). Switching between runs happens only at episode boundaries. Every episode starts with `env.reset(seed)` and a reset GRU hidden state.
- One process, one client, one pacer, one counter; no cross-process parallelism for A2. A0, A1 and S5 are not interleaved (no API) and may run in parallel across pairs as before.
- Needs a stepwise runner (per-run state object with `run_episode(i)`) refactored out of `run_m4_episodes` with the same per-slot logic. **Equivalence tests (written first):** (1) with the **real GRU learner and real env** and a deterministic mock client, the per-episode rows and slot records of each run in the interleaved pass equal those of the same run executed alone; (2) a mock-client case with a **mid-run budget refusal and an injected 429**, checking that the interleaved order, the rotation by i mod 12, the counter and the per-run state are as specified, and that G-E4 (viol == 0, reserved_violations == 0, class_first False) holds in every run.
- Effect: if the cap binds, the refusals fall on the last calls of the global order, spread over runs by the rotation, not on whole runs.

**(g) Disclosure and independence (HIGH-2).** The A2 runs are **not independent**: the pacer `p`, the success streak, the cap counter and the provider's 429 behaviour depend on the global call order fixed by (f), so a run's failures depend on the other 11 runs. A2 is **one non-repeatable pass** (no resume, (h)). `p`, the streak, the counter and `fallback_reason` **never enter the prompt, the summary, the trigger or any controller input** (a test checks that the prompt text and the trigger decisions are identical with these values changed). Per-run counts (calls, failures by cause, refusals) are computed from the slot records tagged with `run_id` and `global_call_index`, not from the shared client totals. The paired bootstrap treats episodes as independent (known approximation, as 18.9; here also the cross-run coupling through the client). The finding states this.

**(h) One pass, no resume, new paths (HIGH-3; HUMAN decision).** The A2 pass has **no resume**. A crash or a manual stop **voids the pass**; 8000-8099 then counts as **opened**, and a new pass needs a new HUMAN decision (and a new registration of what changes). Preconditions checked by the runner (it refuses otherwise): the counter file path **does not exist at start**; the output folder is **new** (never over an existing one); `thresholds.json` sha256 equals the frozen value; the seeds are 8000-8099 and the final-test flag is given. No partial result of a voided pass is used as evidence.

**(i) Freeze and probes (MED-9, LOW-10).** `f3-frozen` records that the counter path is **absent** at freeze. **No real pacing or quota probe is run before the test pass**; a probe would need its own HUMAN approval and its own counter file (never the A2 counter). **No 8000-8099 slot, file or result is read before the test step**; the rendered prompts of (j) use only the calibration seed 1003 and a synthetic worst case.

**(j) Rendered prompt for the frozen record (A-68).** Before `f3-frozen`, a script renders offline (no client, no network, no cap use) the 5-block prompt with `build_m4_prompt` into a new folder (never over an existing one), `results/f3_frozen_<date>/prompt_m4_*.txt`, in the E3 convention (`results/e3_frozen_2026-12-01/prompt_v6_triggered.txt`: a fixed fixture summary rendered into the template; sha256 listed in `frozen.json` under `prompts_rendered`). Two files: (1) `prompt_m4_fixture.txt`: the slot-0 summary of calibration seed 1003 (the E3 fixture), fixed `TriggerStats`, ttl hint 2, reference = the selected rule's directive; (2) `prompt_m4_worstcase.txt`: the worst-case summary of the gate (N = 24, all counts non-zero, 5-digit numbers). Also stored: the client system message (`SYSTEM`, 150 characters) and its sha256, because the request contains it. The sha256 of the files, of the system message and of the fixed ROLE/RULES/OUTPUT texts enter `f3-frozen`. The rendered text is a pipeline fixture; the real run uses the live summary and statistics. `prompt_report.json` stores the characters of each file, the ratio to the 1800-character gate, and the token estimate. **Method:** no tokenizer is installed offline (`tiktoken` missing), so the estimate is `ceil(characters / 4)` (optimistic) and `ceil(characters / 3)` (the gate's basis, A-54), both labelled estimates; the real `usage.prompt_tokens` (system + user) is reported from the real calls and any mismatch is stated. The character counts and token estimates are computed by the rendering script and stored in `prompt_report.json`; no number is registered here.

**(k) Expected cost (estimates for planning, not results; LOW-12, LOW-13).** About 1 400-1 500 triggered calls are expected on nominal-like firing, against the 2 500 cap (recompute from the 19.6b (j) report before the pass; OOD modes may fire more). Wall time is dominated by pacing and the response time: at least about 25 minutes at p = 1 s, about 3.2 hours if `p` sits at 8 s, and far longer if the provider quota is as tight as in P-045. There is no stop-early rule (HUMAN decision): the pass runs to the end or is voided by a manual stop.

**Changed meanings (places in 19.3, 19.5, 19.6b, 19.7, 19.7b that this section changes).**
1. 19.6b (0), hard cap: "validation and test calls together count toward the cap" -> the A2 test counter is new and starts at 0; validation made 0 counted calls. "Retries after 429 included" stays true in the client but does not occur in A2.
2. **19.7 "Seeds and modes", last sentence ("The A2 test calls count toward the 2 500-call cap together with validation"):** now reads "the A2 test calls count toward the 2 500-call cap; validation made 0 counted calls".
3. 19.6b (e), "a failed call (429 after `max_retries = 5`, timeout): fallback effective at t + L": for A2 a 429 fails at the first response, no retry; a failed request falls back at t + 1, a refused call at t (b).
4. 19.3 back-off and `min_interval_s`: exponential back-off is off for A2; the interval is the adaptive `p` of (c) (client code change).
5. 19.6b (i) "Parallelism is across (checkpoint, mode) pairs only": for A2, the 12 runs are interleaved in one process (f); each run is still one continuous ascending run (test (7) holds). A0, A1, S5 keep the rule.
6. 19.7 "Each (checkpoint, mode, arm) is one continuous run": the run definition is unchanged; the A2 execution order is the rotated round-robin of (f).
7. 19.7 "Valid only if measured": "HTTP 429 after max_retries" becomes "HTTP 429 (no retry)"; the threshold is unchanged; the numerator and denominator are now exact (e).
8. 19.7 cost and diagnostics: "429 after retries" reads "429 (no retry)"; fallback rates are reported by `cause` (and `fallback_reason` is stored per slot); also reported: final `p`, doublings, halvings, `http_status` histogram, total `rate_limit_wait_ms`; `inference_latency_ms` median/p90/max over answered calls only.
9. 19.7 manifests: also the counter path (absent at freeze) and final count, the pacing parameters (p_base, p_max, N), the rendered-prompt sha256, `cache_dir = None`.
10. 19.5 / `f3-frozen`: `frozen.json` also lists the sha256 of `thresholds.json`, of the rendered prompt files and the system message, and the counter path with "absent at freeze".
11. 19.7 statistical conventions: A2 runs are not independent and the pass is non-repeatable (g).
12. 19.7b: the A2 rule fallback is the selected rule of 19.7b (a_I 1.5, a_N 1.0, r 0, a_E 2.5, ttl 3); restated to fix the parameters.

**Order of work.** (1) tests first (seen failing): no-retry client with fallback timing, adaptive pacing, `fallback_reason` mapping, run_id and global call index, stepwise runner and interleaving equivalence, preconditions of (h), rendered-prompt script; (2) code; (3) offline rendered prompts and `prompt_report.json`; (4) freeze (`f3-frozen`); (5) one A2 pass on 8000-8099 with its own HUMAN approval. No real call before step (5).

---

### 19.7d M4 test runner, two phases, reference package and analysis split (HUMAN decisions 2026-12-03)

Binding text, written before the runner `scripts/f3_test.py` has a `main()`, before the analysis script, before `f3-frozen`, before any real LLM call and before 8000-8099 is opened. It amends 19.7, 19.7b and 19.7c only where listed in "Changed meanings" below; nothing else changes. Assumption IDs A-70 and A-71 are in Section 6. Status: every item is a HUMAN decision of 2026-12-03 (log: TE-176).

**(a) S5 runs on nominal only.** S5 = 3 runs: the 3 GRU checkpoints x the nominal mode, seeds 8000-8099, as E3 (18.9: "nominal 7000-7099"). S5 does not run on O1-O3. It checks the fallback and G-E4 only, never the LLM's value. No API call; llm_client "mock".
- **Parameters are those of E3; the pipeline is that of M4.** Fault parameters come from `scripts/e3_test.py` (constant `S5`, line 35; injector built in `_loop`, lines 144-146): `MockLLMClient(latency_s = 0.5)` and `FaultInjector(inner, timeout_rate = 0.25, invalid_rate = 0.25, seed = 0)`; `extra_latency_s` is left at 0. The pipeline is arm A2's M4 pipeline (hybrid trigger, `M4LLMArbiter`, selected rule as fallback, **`timeout_slots = 1`** (`TIMEOUT_SLOTS_M4`, `src/uavmec/control/m4.py:37`, used at `m4.py:489`), 1000 ms rule), with the client replaced by the fault-injected mock. `max_tokens` and `temperature` are the client defaults (not overridden); the retry and pacing settings of 19.7c apply to the real client of A2 and are overridden there only (they have no role for the mock).
- **Realisation of the 19.7 wording.** `FaultInjector.complete` (`src/uavmec/control/arbiter.py:239-247`) draws one uniform u per call from `default_rng(0)`. u < 0.25: the call gets `TIMEOUT_EXTRA_S = 2.5` s (`arbiter.py:229`) added; 0.25 <= u < 0.50: the answer is replaced by invalid JSON; otherwise the mock's valid answer. So 25% of calls are late and 25% are invalid JSON (disjoint events, 50% of calls faulty). A late call takes 0.5 s (mock) + 2.5 s = **3.0 s**; 18.9 says "2.5 s extra latency", and 19.7's "2.5 s latency" is read as "2.5 s added". Both values are far above the 1000 ms bound, so every late call is discarded and falls back at t + 1 (19.6b (e)); the other calls answer in 0.5 s and are accepted at t + 1.
- One `FaultInjector` per run, seed 0 each, as E3 (`scripts/e3_test.py:144-146`: one injector per `SlowLoop`): one RNG stream per run, not shared between runs. S5 runs are not interleaved and may run in parallel across checkpoints.

**(b) Two phases in ONE opening of 8000-8099.**
- **Phase 1 (non-API arms):** A0, A1, S5 and the reference arms of (c), written to a NEW output folder. No API call.
- **Phase 2 (A2):** the only arm with the real LLM, written to ANOTHER NEW output folder. It starts only after phase 1 has finished and the HUMAN has given its own explicit approval (19.7c "Order of work", step 5; one approval, one phase). The two phases never run in parallel.
- **Voiding (19.7c (h) extended):** a crash or a manual stop in either phase voids the whole opening of 8000-8099 (not only that phase); the counter rule and the new-folder rule of (h) apply to each phase's folder, and a partly written folder is never resumed or reused.
- **Named exception to 19.7c (i) (no result read before the test step):** before approving A2 the HUMAN sees only (1) that phase 1 completed and (2) the G-E4 safe/unsafe flag. No metric, no WS, no success number, no per-arm value is shown or read. In phase 1 the runner prints only those two items. If G-E4 is unsafe after phase 1, A2 is not run (no quota is spent on A2) and the finding reports the unsafe result. The approval of A2 is not conditional on any other phase-1 result.
- Arms inside phase 1 may run in parallel (see (c)); A2 stays one process, one client, episode-level round-robin interleaving (19.7c (f)).

**(c) Reference package (A-71).** Run counts per arm; each (checkpoint, mode, arm) is one continuous run in ascending seed order (19.6b (i)) and is never split across workers; arms without a checkpoint have one run per mode. Total 12 + 12 + 3 + 4 + 4 + 12 + 4 = 51 non-API runs.

| Arm | Form | Modes | Runs |
|---|---|---|---|
| A0 | GRU alone, default directive, no slow loop (19.7) | nominal, O1, O2, O3 | 12 (3 checkpoints x 4 modes) |
| A1 | GRU + hybrid trigger + selected rule (19.7b, 19.7c) | nominal, O1, O2, O3 | 12 |
| S5 | (a) | nominal | 3 |
| DecOpportunisticPacedPrio (2, 3, 2), frozen config | as the E2 `heuristic` job (E3 `heur` job), no checkpoint (19.7b, A-63) | 4 modes | 4 |
| DecOpportunisticPaced (2, 2) | as E3, no checkpoint | 4 modes | 4 |
| PD selected of 19.7b (eta 0.1, lam0 0; fallback choice because no PD qualified) | `run_episodes` + `SlowLoop("pd")` form of 19.7b / A-62 (GRU in place of the MLP, per-episode `ArbiterRuntime` with default `timeout_slots = 2`); one continuous run per (checkpoint, mode), lambda_E carried across the 100 ascending seeds | nominal, O1, O2, O3 | 12 (3 checkpoints x 4 modes) |
| UB-H-prio | as E3 `ub` job (`scripts/e3_test.py:172`), no checkpoint | 4 modes | 4 |

- **Only DecOpportunisticPacedPrio enters H-M4** (A2 vs this heuristic, "nominal and OOD", 19.7), so it runs on the same modes and seeds as A2. The other references are reported only; no threshold is attached to them.
- **Non-API arms may run in parallel across (checkpoint, mode) pairs** (and across modes for the checkpoint-free heuristics and UB-H-prio), not interleaved.

**(d) The runner writes raw data only; hypotheses are computed by a separate script.**
- **Runner output** (new folders only): per-episode rows, per-slot records (with `run_id`, and for A2 `global_call_index` and `fallback_reason`, 19.7c (d)), the LLM call log, and `manifest.json`. Plus two computed items that are gates, not hypotheses: **G-E4** and the **"not measured" flag** (19.7c (e), definition unchanged). A G-E4 failure is reported as unsafe.
- **G-E4 meaning.** The `class_first` False check (19.7c (f), equivalence test (2): "G-E4 (viol == 0, reserved_violations == 0, class_first False)") holds **by construction**: `run_m4_episodes` builds `ArbiterRuntime(..., force_edf = True)` (`src/uavmec/control/m4.py:489`), and `ArbiterRuntime._add` then replaces `class_first` by False in every applied directive (`src/uavmec/control/arbiter.py:281-282`; the class default is `force_edf = False`, `arbiter.py:269`). It is reported but **cannot fail**. The gate rests on `violations == 0` and `reserved_violations == 0` in **every slot of A1, A2 and S5**. 
- **What `violations` and `reserved_violations` count** (`run_m4_episodes`, `m4.py:527-536`; both are summed per episode, `m4.py:548`). The "actions outside the active directive" of 19.7 G-E4 has three parts. (1) **Alpha cap / energy:** for every sensor and slot, `violations` += 1 when `shield.estimate(env, i, a) > energy_cap(E_i, R, min(alpha_i, a_cap[c_i])) + 1e-6` (`m4.py:527-531`), with `a` the executed action, `alpha_i = learner.last_alphas[i]` and `a_cap` the active directive's cap for the sensor's class; this is the "estimated energy <= e_cap(E, R, min(alpha, a_c))" clause. (2) **Reserved subcarrier:** the env counts, per slot, the offloads of non-Emergency tasks on a subcarrier in the active directive's `reserved_subcarriers` (`src/uavmec/env/lin_env.py:368-374`, returned as `info["reserved_violations"]`, `lin_env.py:384`); the runner adds it to both `reserved_violations` and `violations` (`m4.py:534-536`). (3) **`class_first`:** holds by construction (above), not counted. The directive the checks refer to is the one applied in the slot (`directive_for_slot`, `env.set_directive(d)`, `learner.directive = d`, `m4.py:520-524`), so "outside the active directive" is measured against the directive the env and the shield actually used.
- **Gaps and guards.** (i) The energy clause uses the shield's *estimate* of the executed action, not the energy the env spent, with a 1e-6 tolerance; this is the 19.7 definition ("estimated energy <= e_cap") and is kept. (ii) The energy clause is skipped when the learner has no `last_alphas` (`m4.py:527`); the GRU checkpoints have it (`src/uavmec/agents/recurrent.py:183`), but the runner does not assert it. (iii) `reserved_violations` is read with `info.get(..., 0)` (`m4.py:533`) and the env only sets the key when `priority_classes` is on (`lin_env.py:383-384`), so a missing key would read as 0. (iv) Nothing counts a slot in which the active directive was not the one the arbiter last accepted (directive selection and TTL expiry, `ArbiterRuntime`); that is covered by the arbiter tests, not by G-E4. **Guards (main-agent ruling, they only make the gate fail loudly instead of passing silently):** the runner refuses to start unless every learner of A1, A2 and S5 exposes `last_alphas` (closes (ii)) and every env has `priority_classes` on so that `info["reserved_violations"]` is always present; a missing key during a run raises instead of reading 0 (closes (iii)). Each guard has a test. A unit test shows that a `class_first` True answer is applied as False.
- **The runner does not compute** H-M1, H-M2, H-M4, the WS guardrail or any bootstrap CI.
- **Analysis script** (e.g. `scripts/f3_analyse.py`; name fixed at writing time): reads the stored files and computes H-M1, H-M2, H-M4, the WS guardrail and their CIs by 19.7 "Statistics" and "Hypotheses" (percentile bootstrap, **10 000 resamples, RNG seed 0**, `metrics.bootstrap_ci` (`src/uavmec/eval/metrics.py:67`, called with `n_boot = 10000`; its default is 2000); "untested" and "not measured" as in 19.7). It is written and tested **on synthetic data before `f3-frozen`** (pass, fail, CI lower bound <= 0, guardrail failure, all-inert checkpoint, not-measured flag, episodes without a window Emergency task dropped, float-tolerance edge, nominal H-M4). Its **sha256 is listed in `f3-frozen`**, together with the sha256 of the runner `scripts/f3_test.py` (19.5: "sha256 of ... scripts").
- **Re-running the analysis does not reopen the test seeds.** The runner is the only step that plays 8000-8099; the analysis reads stored output, may be rerun, and writes only to a new folder. Changing it after `f3-frozen` needs a new version, a log entry and a statement of what to rerun (Rule 5), and may not depend on seeing the results.

**(e) Analysis rules (A-71).**
1. **Tolerance:** because of floating point, threshold comparisons use 1e-9: a threshold test passes when `mean >= threshold - 1e-9`; the WS guardrail passes when `mean >= -0.010 - 1e-9`. The CI-lower-bound > 0 conditions are unchanged.
2. **Pooled-OOD WS guardrail** uses the **same dropped episode set** as the primary metric (episodes without Emergency tasks in the window are dropped; this matches 18.9 "same 300 episodes").
3. **Nominal H-M4** uses `success_E`, because window metrics are undefined in nominal.
4. **Inert checkpoints:** the headline H-M1 and H-M2 use the arms as run (3 checkpoints), with an inert checkpoint labelled "untested"; a second block reports the remaining (non-inert) checkpoints. Both blocks are computed from the same stored runs.

**(f) A-70 operating package of the runner (`--final-test`).** The runner refuses to start unless all hold, in addition to 19.7c (h) (counter path absent for A2, new output folder, `thresholds.json` sha256 equals the frozen value, seeds 8000-8099, final-test flag, valid unique arms):
1. the tracked tree is clean (untracked files such as `results/` do not count);
2. `HEAD` is the commit tagged `f3-frozen`;
3. for any arm that uses the real client (A2): the model name read from the client (`client.model`, `src/uavmec/control/llm_client.py:86`, from `LLM_MODEL`, `llm_client.py:126`) is exactly `qwen/qwen3.8-27b`; otherwise it refuses before any request. Only the model name is printed, never a key, URL secret or `.env` content;
4. `max_tokens = 200` and `temperature = 0.0` are the **client defaults** (`llm_client.py:62-63`; as E3); the runner does not override them and records the values read from the client in the manifest (retry and pacing are overridden by 19.7c);
5. S5 as (a).
Each check has a test. Smoke and test runs write to a scratch directory (Rule 6).

**Changed meanings (places in 19.7, 19.7b and 19.7c that this section changes or fixes; each quotes the earlier sentence).**
1. 19.7 "Seeds and modes" (line 894): "S5 (local fault injector ... FaultInjector(MockLLMClient) with 2.5 s latency on 25% and invalid JSON on 25% of calls as 18.9)" is fixed to the parameters of (a): S5 = nominal only, 3 runs (the sentence names no mode); "2.5 s latency" is read as 2.5 s added, so a late call lasts 3.0 s (0.5 s + 2.5 s).
2. 19.7c "Arms (unchanged)" (line 968): "S5 is unchanged (19.7: FaultInjector(MockLLMClient), no API)" is made explicit: E3 parameters with the M4 pipeline (`timeout_slots = 1`), client-default `max_tokens`/`temperature`.
3. 19.7 "Setting", References (line 892): "References (reported only): UB-H-prio; DecOpportunisticPacedPrio ... and the other F-27 policies at the cell" names no run on 8000-8099; now the reference arms of (c) are run on 8000-8099 by the same runner, in phase 1 before A2, with the modes and run counts of (c). The other F-27 policies and the 9-cell F-27 results stay validation-seed context and are not run on the test seeds.
4. 19.7c "Order of work" (line 1035), step (5): "one A2 pass on 8000-8099 with its own HUMAN approval" becomes: A2 is phase 2 in its own new folder after its own approval; before it the HUMAN sees only phase-1 completion and the G-E4 flag (b).
5. 19.7c (h) (line 1013): "A crash or a manual stop voids the pass ... the output folder is new" now voids the whole opening of 8000-8099 (both phases), the new-folder and counter rules apply to each phase's folder, and the preconditions gain (f) items 1-3 (clean tracked tree, `HEAD` = `f3-frozen`, model name); the rest of the list is unchanged.
6. 19.7c (i) (line 1015): "No 8000-8099 slot, file or result is read before the test step" gets the named exception of (b): phase-1 completion and the G-E4 flag only.
7. 19.7 "Statistics" (line 896) and 19.7c "Order of work" step (1) (line 1035, "tests first"): the statistics are computed by a separate analysis script, tested on synthetic data before `f3-frozen`, rerunnable on stored output; (e) fixes the reading of three points that 19.7 leaves open: the 1e-9 tolerance on thresholds, the same dropped episode set for the pooled-OOD WS guardrail ("on the nominal mode and on the pooled OOD episodes (reading, see report)", line 903), and `success_E` for H-M4 in nominal ("nominal and OOD", line 904).
8. 19.7c "Changed meanings" 10 (line 1031, contents of `frozen.json`): also lists the sha256 of the analysis script and of the runner script (19.5: "sha256 of ... scripts"; `f3-frozen` includes both).
9. 19.7 G-E4 (line 905) and 19.7c (f) equivalence test (2) (line 1008, "class_first False"): the `class_first` False part holds by construction and cannot fail; the gate rests on violations == 0 and reserved_violations == 0 in every slot of A1, A2 and S5; (d) states which parts of "outside the active directive" these two counters cover and four gaps.

Not changed by this section (checked against the earlier text): the PD reference ("on 8000-8099 it is run in the form above", 19.7b) and the inert-checkpoint rule (19.7, "Inert components": "reported as 'untested for checkpoint c' and also on the remaining checkpoints, labelled"); (c) and (e) 4 only state their counts and wording.

**Blocks for Section 6** (same table format as A-64..A-69):


## 20. Direction (g): Residual Analytical-MARL and Safe Two-Timescale OOD Control (registered 2026-12-03, before any code, training or run of this direction)

**Approval (HUMAN, 2026-12-03):** the formulas E-23 to E-30 and the decisions O-27 to O-31 (20.7) are approved. Approved next: implementation (test-first), independent review, local smoke run, and the Colab command package for M3' training. Not approved: training itself, opening 9000-9099, any evaluation on it, any real LocalLLM run. Math and design: `docs/extension_design.md` Section 16 (E-23 to E-30; this design file and `plan.md` are local-only by the HUMAN's rule and are not in the repository; the formulas are binding as approved on 2026-12-03 and the interface and constants are repeated in 20.8 and in the tests). Result IDs reserved: F-31 (H-R1, M2 + M3'), F-32 (H-R2, M4' and the LocalLLM arm). Assumptions: A-72 to A-79 (table at the end of this section, to be copied into Section 6 at the first code commit).

**Status (2026-12-15, TE-196):** Phase 1 (20.6 (f)) is done: one opening of seeds 9000-9099 at tag `r1-frozen` (commit 74ee0fb), results in `results/r1_test_phase1_2026-12-14/`, analysis in `results/r1_analysis_2026-12-14/report.json`. H-R1 passes; H-R2 fails (pooled OOD-window Emergency +1.68 pp, threshold +4.0 pp); G-E4 safe. Results are in F-31 and F-32 of `docs/findings.md`. Phase 2 (20.6 (g), X2 with the LocalLLM) has not been started and needs its own approval; 9000-9099 is used for Phase 1.

**Status (2026-12-15, X2 dev slice; dev sanity check, not evidence):** A-83 registered. `scripts/r1_x2_slice.py` and `LocalGGUFClient` (`src/uavmec/control/local_gguf.py`) run X2 (M2 + M3' + M4'-LocalLLM) with the local GGUF model on validation seeds 2000-2009, modes O1-O3, next to arm 5, arm 6 and X1 on identical episodes. Output `results/x2_slice_dev_2026-12-15/`. Seeds 2000-2099 only (code guard); 5000-8099 and 9000-9099 are refused. Not Phase 2 (20.6 (g)) and not a result; no finding is written from it.

**Status (2026-12-15, TE-205):** Phase 2 (20.6 (g), A-86) is done: X2 was run once on 9000-9099 at tag `r1-x2-frozen` (commit d6db9ba). H-R4 is measured (infrastructure fraction 0.0): X2 minus M4'-Rule on OOD-window Emergency is -0.21 pp. Results are in F-33 of `docs/findings.md`. This replaces the "Phase 2 has not been started" sentence of the status above; 9000-9099 is now used for both phases.

**Why a new direction.** F-29: the GRU fast loop with the rule arbiter (A1) gains +0.56 pp Emergency in the OOD windows (threshold +3.0 pp) and is below the analytical heuristics in WS and Emergency; the LLM arm was not measured (P-063, HTTP 429). F-27: the optimisation gap UB-H-prio minus the best centralised heuristic is 8.3-19.5 pp, so coordination room exists. Direction (g) keeps the analytical heuristic as the base and lets learning act only as a bounded correction.

### 20.1 Seeds (HUMAN decision 2026-12-03)
| Use | Range |
|---|---|
| Calibration (smoke, debugging, descriptive) | 1000-1099 |
| Validation (training-time evaluation, M3' checkpoint choice, M4' constants, trigger thresholds) | 2000-2099 |
| Closed permanently (never read again for tuning, selection or claims) | 5000-5099, 6000-6099, 7000-7099, 8000-8099 (the whole range 5000-8099 is closed) |
| **Fresh test of direction (g)** | **9000-9099**, opened exactly once per phase (20.6), after the tag `r1-frozen` |
Training uses the training reset seeds of Section 8, never a validation or test seed. Scripts of this direction refuse 5000-8099, and refuse 9000-9099 unless an explicit final-test flag is given. Disclosure: the validation seeds 1000-1099 and 2000-2099 were used in earlier selections (19.7b); nothing in 20 is selected on them without that being stated.

### 20.2 Layers (each has a switch; zero residual and default directive reproduce the layer below bit for bit)
- **M1 (premise).** F-27: UB-H-prio minus the best centralised heuristic is 8.3-19.5 pp (information gap 1.8-16.1 pp) on env-v3.3 over N x eta. M1 is not an algorithm. It fixes where the room lies, and it is the reference arm UB-H-prio in 20.4.
- **M2 (base policy).** `DecOpportunisticPacedPrio(m = 2, k = 3, s = 2)` (F-30: selected configuration; WS 0.4600 validation, about 0.465 test). Per-slot analytical energy allowance `A = k / s^c * E / (H - t)` and the UAV score of A-49. Math: E-23.
- **M3' (PD-Res-MAPPO).** Decentralised actor with input exactly `obs_i` (23 features) that outputs a bounded residual `(Delta_m, Delta_k, Delta_b)` modifying M2's margin, class pacing factor and UAV-score load weight. Last layer initialised to exactly zero. Hard shield E-24, primal-dual shaping E-12(a). Math: E-25 to E-27.
- **M4' (Safe Two-Timescale OOD Arbiter).** Hybrid trigger (E-19, 19.6b; thresholds per checkpoint from nominal validation) on M2 + M3'. Output: Directive v2 `(gamma_Emg, reserved_subcarriers, ttl_slots, source)` with `gamma_Emg in [1.0, 2.0]`. Two branches: M4'-Rule (deterministic, primary) and M4'-LocalLLM (open-source model run locally, optional, descriptive). No external API. Math: E-28 to E-30.

### 20.3 Hypotheses (HUMAN decision 2026-12-03; guardrails added by the HUMAN's answer on H-R1)
Environment: env-v3.3 (`configs/lin2025_v3_3.yaml`, unchanged), modes nominal, O1 (surge), O2 (CPU drop), O3 (load concentration), seeds 9000-9099, 100 episodes per mode. Learned arms: per-episode mean over 3 training seeds (checkpoints), as 19.7. Statistics: paired percentile bootstrap 95% CI, 10 000 resamples, RNG seed 0; threshold tolerance 1e-9 (A-71 rule 1). Window metric: Emergency success in the OOD window pooled over O1-O3, episodes with no Emergency task in the window dropped (19.7, A-71 rule 2).

- **H-R1 (M2 + M3' vs M2, nominal).** PASS iff all hold: (i) WS(M2 + M3') - WS(M2) >= +2.5 pp on nominal; (ii) the CI lower bound of (i) is > 0; (iii) Emergency success (`success_E`, nominal) of M2 + M3' >= that of M2 - 1.0 pp (mean; CI reported only). Reason for (iii): DecOppPaced (s = 1, no priority) already beats M2 by about +4.2 pp WS on 8000-8099 and loses about 18 pp Emergency (F-29); (iii) stops M3' from passing (i) by dropping the priority.
- **H-R2 (M2 + M3' + M4'-Rule vs M2, OOD).** PASS iff all hold: (i) pooled OOD-window Emergency success of the full arm minus that of M2 >= +4.0 pp; (ii) the CI lower bound of (i) > 0; (iii) G-E4 safe: zero energy-cap violations and zero reserved-subcarrier violations in every slot of every run of the full arm and of M2 + M3'; (iv) guardrail: WS(full) >= WS(M2 + M3') - 1.0 pp on nominal and on pooled OOD (same dropped set). Condition (iv) is a registration choice of this preparation (not in the HUMAN's wording); it stops M4' from buying Emergency success with a large WS loss. Confirmed by the HUMAN (O-27, 2026-12-03).
- **Decomposition (descriptive, no threshold).** H-R2 compares with M2 and so mixes M3' and M4'. The paired difference full minus M2 + M3' (the M4' part) and M2 + M3' minus M2 (the M3' part) in the OOD window are reported with CIs, as is X1 (20.4).
- **H-R3 (descriptive).** M2 + M3' minus PD-ES-MAPPO and minus MAPPO, WS and Emergency, nominal and OOD, with CIs. **H-R4 (descriptive).** M4'-LocalLLM minus M4'-Rule in the same setting; "not measured" if the infrastructure fraction (20.6 (c)) > 0.5.
- No multiplicity correction: H-R1 and H-R2 are two separate pre-registered tests, each against its own threshold. "Inert" trigger components of a checkpoint are reported "untested" as in 19.7(d) and 19.7e (4).

### 20.4 Ablation ladder (all arms on the same 9000-9099 episodes and modes)
| # | Arm | Content | Source |
|---|---|---|---|
| 1 | UB-H-prio | per-cycle bound (reference, not deployable) | existing, `eval/upper_bound.py` |
| 2 | M2 = DecOppPacedPrio | (m, k, s) = (2, 3, 2) | existing |
| 3 | MAPPO | no shield, no slow loop | `results/e2_runs_2026-12-01/mappo_v3_3_seed{0,1,2}/final.pt` (20 000 episodes, MLP) |
| 4 | PD-ES-MAPPO | E-11 (alpha_max 2.5) + E-12, no slow loop | `results/e2_runs_2026-12-01/fast_loop_v3_3_seed{0,1,2}/final.pt` |
| 5 | M2 + M3' | residual, hard shield E-24 | new training (not approved yet) |
| 6 | M2 + M3' + M4'-Rule | arm 5 + hybrid trigger + Rule directive | arm 5 weights, no extra training |
| X1 (optional, proposed) | M2 + M4'-Rule | M4' without M3' (isolates M4') | no training |
| X2 (optional, proposed) | M2 + M3' + M4'-LocalLLM | arm 5 + LocalLLM branch | no training; own approval |
Arms 3 and 4 are the F-21/F-23 checkpoints (no retraining). X1 and X2 are descriptive and are not part of the HUMAN's mandatory ladder; the HUMAN decided (O-28) to run both on 9000-9099 as a separate descriptive block, apart from the six arms of the hypothesis tests; X2 is still subject to the 20.6 (g) approval before its run.

### 20.5 Guardrails and safety (G-E4 carried over)
G-E4 (E-24, E-30): in every slot of every run, for every sensor, the estimated energy of the executed action is <= `e_cap(E, R, alpha_S)` with `alpha_S = 6.0` (A-72) and <= `E`; no non-Emergency offload on a reserved subcarrier; `gamma_Emg` of an applied directive in [1.0, 2.0]. Any violation makes the arm "unsafe" and the result is reported as such, as in 19.7. G-E4 is a gate, not a statistic.

### 20.6 Order of work (the HUMAN approves each step)
(a) Registration (this section) and failing tests (`tests/test_residual_m2_m3_m4.py`): done by this preparation. (b) Implementation, test-first, no training; the 1 178 existing tests stay green. (c) Phase T: M3' training on Colab (3 training seeds), HUMAN approval and launch. (d) Validation 2000-2099: checkpoint choice, M4' constants, trigger thresholds per checkpoint (nominal only; no OOD, no S5, no test data). (e) Freeze: tag `r1-frozen`, record with sha256 of code, checkpoints, thresholds, constants, prompts. (f) Phase 1 on 9000-9099: arms 1-6 and X1 (no network). (g) Phase 2 (optional): X2 with the LocalLLM, own approval. Infrastructure rule for X2 (19.7c style): calls that time out, return invalid JSON or fail to run, divided by calls made; "not measured" if > 0.5, as 19.7c. A crash or manual stop voids the opening of 9000-9099. No LLM is on the path of H-R1 or H-R2.

### 20.7 Decisions (HUMAN, 2026-12-03; formerly open questions O-27 to O-31)
- **O-27 (accepted):** guardrail (iv) of H-R2: WS(M2 + M3' + M4') >= WS(M2 + M3') - 1.0 pp, nominal and pooled OOD.
- **O-28 (accepted):** X1 (M2 + M4'-Rule) and X2 (M2 + M3' + M4'-LocalLLM) are run on 9000-9099 as a descriptive block, reported apart from the six arms of H-R1 and H-R2.
- **O-29 (accepted):** X2 uses `timeout_slots = 2`. The model call is asynchronous: while a decision is pending, the directive in force (or the default) stays in force; a decision answered within L slots (`ceil(latency_s / 1 s)`) takes effect at `t + L`; an answer later than 2 slots is discarded and the M4'-Rule directive for the same summary takes effect at `t + 2` (source `fallback_rule`). Invalid JSON or an invalid schema also falls back to M4'-Rule at `t + L`. M4'-Rule itself has latency 0.
- **O-30 (accepted):** no second dual variable. E-12(a) unchanged: `eta_lambda = 0.003`, `delta = 0.1`.
- **O-31 (accepted):** M3' = GRU actor (A-56 form) with a 3-dimensional zero-initialised head, A-56 critic with 5 ensemble heads, 3 training seeds x 50 000 episodes on Colab (checkpoint every 500 episodes to Google Drive, `--resume`).

### 20.8 Assumptions (to be copied into Section 6)
| ID | Item | Value |
|---|---|---|
| A-72 | Hard shield multiple | `alpha_S = 6.0 = 2 k` (E-24). The E-11 value 2.5 is not used in this direction because M2's own Emergency allowance is `3 E / R > 2.5 E / R`: the shield would change M2 and break the identity. Edge case found at review: for `R <= 2` M2 can choose local computing with `e_loc > E` (its allowance `k_c E / R` exceeds `E`); the cap `min(E, alpha_S E / R) = E` then defers it. The task fails either way; the identity of the actions holds except in that case (0 of 6 400 slots in the smoke run). |
| A-73 | Residual bounds | `delta_m = 0.5`, `delta_k = ln 1.5`, `delta_b = 1.0`, `m_min = 1.0` (E-25). Fixed, not tuned. |
| A-74 | Actor head | raw output `a = tanh(mu)`, `mu` from a zero-initialised last layer; training exploration Gaussian with initial std 0.1 on `mu`; evaluation uses `mu` (E-26). |
| A-75 | Dual | E-12(a) unchanged: `eta_lambda = 0.003`, `delta = 0.1`, `beta_deplete = 0`, `lambda_0 = 0`, one shared `lambda` as in the D2-frozen code (`PDESMAPPO`: the dual step uses the mean overspend over sensors and slots, one step per cycle); a per-sensor `lambda_i` is not implemented (correction of the text of E-27, found at implementation). |
| A-76 | Directive v2 | fields `gamma_emg`, `reserved_subcarriers`, `ttl_slots`, `source`; no `alpha_cap`, no `class_first`; `gamma_max = 2.0` (E-28). |
| A-77 | Emergency on reserved subcarriers | when `r > 0` reserved indices exist, Emergency offloads use `reserved[n mod r]` (E-29, R6'). |
| A-78 | M4'-Rule | `gamma_Emg in {1.25, 1.5, 2.0}` x `r in {0, 1}` x `ttl in {3, 5}` (12 configurations), selected on validation 2000-2099 only: among configurations with mean WS >= WS(M2 + M3') - 1.0 pp, the highest Emergency success; if none, the highest WS (E-30). |
| A-79 | LocalLLM | Qwen2.5-3B-Instruct or Qwen2.5-7B-Instruct, 4-bit, temperature 0, `max_new_tokens = 64`, JSON only; model name, quantisation and file sha256 in the frozen record (E-30). |
| A-80 | M3' checkpoint (HUMAN, 2026-12-14) | `final.pt` (50 000 episodes) of each training seed 0-2, as A-59; no selection among checkpoints and none on validation; learned arms are the per-episode mean over the 3 checkpoints. Training ran on the laptop (CPU), not on Colab (O-31 location only; same config, seeds and command; TE-187). |
| A-81 | X1 trigger (HUMAN, 2026-12-14) | thresholds for X1 (M2 + M4'-Rule) computed under M2 with the default directive on nominal validation 2000-2099, same quantile and degenerate/inert procedure as A-60/A-63; X1 has no critic, so component `u_t` does not exist for X1 and is reported "untested"; X1 uses the (g, r, ttl) selected for arm 6 (A-82). |
| A-82 | A-78 selection scope (HUMAN, 2026-12-14) | one (g, r, ttl) for all three M3' checkpoints: WS and Emergency success are means over 3 checkpoints x 100 validation episodes (nominal); WS(M2 + M3') is arm 5 with the default directive on the same episodes. |
| A-83 | LocalLLM dev backend (HUMAN, 2026-12-15) | For the X2 dev sanity check on validation seeds 2000-2009 only (modes O1-O3), the LocalLLM runs as Qwen2.5-3B-Instruct GGUF Q4_K_M with llama.cpp (llama-cpp-python) on the laptop CPU, in place of bitsandbytes NF4 (A-79); this changes the quantisation scheme and the hardware, hence the latency. Decoding as A-79 (greedy, `max_new_tokens = 64`, JSON only), prompt `build_m4v2_prompt` unchanged, config 9, `timeout_slots = 2` (O-29), `ttl_hint` = ttl of the fallback rule (5), KV cache reset before every call. Its numbers are a dev sanity check, not evidence. The standardised X2 run uses the Colab T4 backend of A-79. Code: `src/uavmec/control/local_gguf.py`, `scripts/r1_x2_slice.py` (`# A-83`). Model file sha256 and source URL are in the run manifest. |
| A-84 | X2 Colab T4 dev run (HUMAN, 2026-12-15) | For the X2 dev sanity check re-run on a Colab T4 (validation seeds 2000-2009, modes O1-O3), the LocalLLM follows A-79 (Qwen2.5-3B-Instruct, 4-bit NF4, greedy, `max_new_tokens = 64`, JSON only) with `ttl_hint = 3` (the `LocalLLMArbiter` default); the A-83 value 5 applied only to the GGUF CPU slice, where 100% of calls timed out. `timeout_slots = 2` (O-29), prompt `build_m4v2_prompt` and config 9 unchanged. 3 untimed GPU warm-up generations precede the measured calls and are logged apart. Metrics: `fraction_answered_in_time` (= on_time_rate: any reply arriving within 2 slots, invalid JSON included) and `fraction_ok` (in time and valid JSON) are reported separately. Dev sanity check, not evidence. Code: `scripts/colab_x2_slice.py` (`# A-84`). |
| A-85 | X2 Colab T4 dev re-run backend (HUMAN, 2026-12-15) | For the X2 dev sanity check re-run on a Colab T4 (validation seeds 2000-2009, modes O1-O3), the LocalLLM runs as llama.cpp built with CUDA on the A-83 GGUF file (Qwen2.5-3B-Instruct Q4_K_M, sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`, source `https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf`), all layers on the GPU (`n_gpu_layers = -1`, `n_ctx` 2048, greedy, `max_new_tokens = 64`), instead of bitsandbytes NF4 (A-79), because NF4 gave a median 3.58 s per call (TE-200, 62 calls, all later than 2 slots) against the 2 s bound. `timeout_slots = 2` (O-29), the 3B size, prompt `build_m4v2_prompt`, config 9 and `ttl_hint = 3` (A-84) are unchanged; the quantisation scheme and the kernel change the latency and, slightly, the generated text. The run refuses to start if the GGUF sha256 differs or if llama-cpp-python has no GPU offload (a CPU fallback would void the point). Pre-run check, reported but not a gate that stops the run: `on_time_rate` (= `fraction_answered_in_time`) must be > 0.8 on the dev slice 2000-2009 before any extension to evidence seeds. Dev sanity check, not evidence. Code: `scripts/colab_x2_slice.py --backend gguf_cuda` (`# A-85`). |
| A-86 | X2 Phase 2 backend and reading (HUMAN, 2026-12-15) | Registered before any X2 run on test seeds. X2 (O-28) is run once on 9000-9099, modes nominal and O1-O3, three M3' checkpoints (A-80), config 9. The LocalLLM is the A-85 backend (Qwen2.5-3B-Instruct GGUF Q4_K_M, sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`, llama.cpp with CUDA on a Colab T4, greedy, `max_new_tokens = 64`) instead of the bitsandbytes NF4 of A-79, because NF4 answered every dev call later than the 2-slot limit (TE-200) and this backend answered all of them in time (TE-202). `ttl_hint = 5`, the ttl of config 9, so that X2 and M4'-Rule suggest the same directive length (the dev slice used 3, A-84); `timeout_slots = 2` (O-29) and the prompt `build_m4v2_prompt` are unchanged. Only X2 is run; the reference arms are the Phase 1 rows, paired by seed. Platform check made before this registration: the 270 dev rows of arm 5, arm 6 and X1 are identical on the laptop and on Colab. Seeds 9000-9099 were already opened for Phase 1, so the report must say that X2 was run on them afterwards; nothing may be changed after this run. Reported (H-R4, descriptive, no pass/fail): X2 minus M4'-Rule and X2 minus M2 + M3' for OOD-window Emergency (pooled O1-O3), WS and Emergency success (nominal, OOD), with the 95% bootstrap intervals of A-71; "not measured" if (late + invalid + failed calls) / calls > 0.5 or if no call was made. The opening is refused (and not used up) if the warm-up median after the first call exceeds 2 s; a crash after the opening marker voids the run. Code: `scripts/r1_x2_phase2.py`, `scripts/r1_x2_analyse.py` (`# A-86`); tag `r1-x2-frozen`. |

### 20.9 Method decision and supplementary measurements on validation seeds (HUMAN decision 2026-12-15; registered before any code or run)
**Method decision.** M2 + M3' is the main contribution. M4' (trigger, Directive v2, rule and LocalLLM arbiters) stays in the architecture; its results, including the negative result of the LocalLLM (F-33) and the failed H-R2 (F-32), are reported as they are. Nothing is tuned on 9000-9099 or on the measurements below.

**Status (2026-12-15, TE-207):** S-R1 to S-R3 were run once at commit b89d611; results in F-34, F-35 and F-36 of `docs/findings.md`.

**Common rules.** Seeds 2000-2099 only (100 episodes per mode); the script refuses any other seed, so 5000-9099 stay closed. Frozen Phase 1 artifacts: the three M3' checkpoints (A-80), config 9, `results/r1_thresholds_2026-12-14/thresholds.json`. Modes nominal, O1, O2, O3. All numbers are descriptive, labelled "validation seeds", with no pass/fail and no tuning. Validation seeds are not fresh: M2's (2, 3, 2) was selected on them (F-30), the M4'-Rule configuration and the trigger thresholds come from them (A-78, A-81), and M3' training was monitored on 20 of them without any selection (A-80). Code: `scripts/r1_supplement.py`; result: F-34 to F-36.

**S-R1 (comparison).** Arms DecOppPaced = `DecOpportunisticPaced(2, 2)` (no class priority, the F-29 reference arm) and M2 + M3' (arm 5 of 20.4), plus M2 for context, on the same seeds. Reported: M2 + M3' minus DecOppPaced and M2 + M3' minus M2, paired by seed, per-episode mean over the 3 checkpoints, 95% bootstrap interval of A-71: WS and Emergency success (nominal; pooled O1-O3) and OOD-window Emergency success (pooled O1-O3, empty windows dropped).

**S-R2 (trigger precision and recall).** The definitions are A-87 below. Trigger: the frozen hybrid trigger running inside arm 6 (M2 + M3' + M4'-Rule). Reported per mode, pooled over O1-O3, and pooled over all four modes, next to the prevalence (the precision a trigger firing at random would have). Intervals: percentile bootstrap over the 100 seeds (all modes and checkpoints of a seed are resampled together), 10 000 resamples, RNG seed 0. Reference target of `slide/research.pdf`: precision >= 85%, calls <= 5-8% of slots.

**S-R3 (fast-loop latency).** The definitions are A-88 below. Reported: median, p90, p99, max and n, per mode and pooled, with the CPU configuration. Reference target of `slide/research.pdf`: below 5 ms.

| ID | Item | Value |
|---|---|---|
| A-87 | OOD ground truth and trigger metrics | Ground truth is the environment's own label `info["ood"]` (E-16): in modes O1-O3 every episode has one window of 3 consecutive slots, `start <= t < start + 3`, with `start` drawn uniformly from {2, 3, 4, 5} per seed (0-based, 10 slots per episode); exactly these slots carry the modified classes, CPU or task sizes. A slot is positive iff it lies in the window; every nominal slot is negative. The label is read by the metric only, after the run, from a separate environment reset; it never reaches the trigger, an observation or a directive. As in Phase 1, each (mode, checkpoint) is one continuous run over the seeds: the statistics window (`v_t`, `k_t`) and an active directive carry over from one episode to the next. **Call precision** = calls (slots where the trigger fires, cool-down included) at positive slots / all calls. **Window recall** = windows with at least one call inside / all windows. **Slot recall** = calls at positive slots / positive slots (low by construction, because an active directive blocks further calls). **Covered recall** (secondary) = windows with a non-default directive in force in at least one slot / all windows. **Precision with one slot of delay** (secondary) = as call precision with the positive set `start <= t <= start + 3`, because `v_t` and `k_t` see only outcomes up to slot t - 1. **Components** (secondary): for u, v, k and their union without cool-down, slot precision, slot recall and AUROC over the slots of the same run (v and k: full-window slots only for the AUROC). |
| A-88 | Fast-loop latency | One sample = wall time (`time.perf_counter_ns`) of one `PDResMAPPO.act(obs, state, explore=False)` call with a directive in force (gamma 2.0): for all 8 sensors in sequence, the actor's forward pass, the M2 rule with the residual, and the hard shield, including the learner's own input preparation and bookkeeping inside `act`. Config 9 reserves no carrier, so the reserved-carrier branch is not exercised. Excluded: `env.step`, `env.reset`, the environment's observation building, the trigger, the arbiter and all logging. The ensemble uncertainty `u_t` (needed by the trigger in every slot) is timed separately and the per-slot sum of both is reported too. Per (mode, checkpoint): 20 untimed warm-up episodes, then 100 timed episodes of 10 slots (12 000 samples in total). One process, one torch thread, pinned to one logical CPU, garbage collector left on, no other heavy job of ours running; CPU model, governor, pinned CPU, thread count, niceness, load average, Python and torch versions are stored. It is a time on a laptop CPU in Python, not on UAV hardware; in a decentralised deployment each sensor would run only its own share. |


### 20.10 Supplementary experiments after the review of 2026-12-15 (registered 2026-12-15, approved by the HUMAN before any run)

**Approved (HUMAN, 2026-12-15):** this text with its thresholds, the V grid and the changed shield variant of S-G4; (1) an oracle trigger as a diagnostic on seeds 2000-2099 only; (2) one descriptive run of extra baselines on 9000-9099; (3) nine training runs at N = 8 on the laptop. The run on 9000-9099 needs one more approval after its script is written. **Not approved yet:** S-G5, postponed until these results are accepted. Nothing here changes the verdicts of H-R1 (pass, F-31) or H-R2 (fail, F-32).

**What was already known when this was written.** F-31 to F-36; the PD-ES-MAPPO GRU checkpoints exist since 2026-12-02 and were evaluated on 2000-2099 (WS 0.4546, F-28) and, as arm A0, on 8000-8099 (F-29); DecOppPaced against M2 + M3' is known on 2000-2099 (F-34). The outcomes of S-G1 and S-G3 for these two arms are therefore not blind. Seeds 9000-9099 were opened for Phase 1 and Phase 2, so S-G1 and S-G3 are **post hoc and descriptive**, not fresh tests.

**Common rules.** env-v3.3, N = 8 (S-G5 excepted), modes nominal and O1-O3, 100 episodes per mode. Learned arms: `final.pt` at 50 000 episodes, training seeds 0-2, per-episode mean over the three checkpoints; no checkpoint selection. Differences paired by seed, 95% percentile bootstrap, 10 000 resamples, RNG seed 0 (A-71). No multiplicity correction: the number of comparisons is stated with the results. All arms are reported, whatever the outcome. Failed or diverged training runs are reported and not replaced by another seed.

**S-G1 (same network, same training length).** Arms MAPPO-GRU (A-89, three new runs) and PD-ES-MAPPO-GRU (`results/f2_runs_2026-12-02/fast_loop_gru_seed{0,1,2}`, no new training) against the stored Phase 1 rows of M2 + M3'. Reported: M2 + M3' minus each arm in WS and Emergency success (nominal, pooled OOD) and OOD-window Emergency. *Registered reading:* "the advantage of M2 + M3' is not explained by the recurrent network or the longer training" is written only if, against both arms, the nominal WS difference and the nominal Emergency difference have a CI lower bound > 0. It does not say which part of M3' causes the advantage (S-G4).

**S-G2 (why M4' gained little; seeds 2000-2099 only).** Two factors on the three M3' checkpoints: trigger {frozen hybrid, oracle (A-90)} x action {config 9, S1, S2, S3 (A-91)}, plus M2 + M3' without a slow loop: 9 arms. Primary quantity: OOD-window Emergency success, pooled O1-O3, minus M2 + M3'. *Registered reading:* an arm has a "material" effect if the mean is >= +2.6 pp with CI lower bound > 0, and WS is not more than 1.0 pp below M2 + M3' (nominal and pooled OOD). 2.6 pp is what M4' would have had to add for H-R2 to pass (4.0 minus the 1.38 pp of M3', F-32).
  - Oracle with config 9 material: the trigger was a sufficient obstacle.
  - Hybrid with S1, S2 or S3 material: the weak action was a sufficient obstacle.
  - Only oracle with S1-S3 material: both had to change.
  - None material: neither explanation, within these actions, accounts for the failure.
  Trigger calls and directive slots per arm are reported, because S1 and S3 lower Normal success and may change when the hybrid trigger fires. With the hybrid trigger, an S arm minus config 9 is therefore the effect of action and timing together; only the oracle arms hold the timing fixed. The frozen method is not changed by any outcome: adopting an S action would need a new registration and fresh seeds.
  - *X2 with the oracle trigger* (LocalLLM of A-86, reply delay as measured) needs a Colab GPU started by the HUMAN. It is run only if at least one oracle arm is material; otherwise it is reported as not run.

**S-G3 (further non-learning baselines on 9000-9099).** DecOppPaced = `DecOpportunisticPaced(2, 2)`, as in 20.9, and the Lyapunov baseline (A-92) with the V selected below. Reported as in S-G1. *Selection of V:* nominal validation 2000-2099, the rule used for M2 in 19.7b: among V with WS >= 0.4445702 the highest Emergency success, otherwise the highest WS, ties to the first listed. The whole grid is reported.

**One run on 9000-9099.** S-G1 and S-G3 (four arms, four modes) are run together, once, by a new script with a frozen record, its own tag, a clean tree and a once-only marker, after all training, the selection of V and an independent code review are finished. The Phase 1 code (74ee0fb) differs from the present `residual_m2.py` only in `LocalQwenClient` (optional timing hook, not used by these arms). A check on seeds 2000-2009 must first reproduce stored M2 and M2 + M3' rows exactly. A crash after the marker voids the run.

**S-G4 (ablation of M3', seeds 2000-2099 only).** Variants of A-93. *Trained* (three seeds each, configuration of M3'): (a) unbounded residual with the shield; (b) unbounded residual without the shield. A bounded variant without the shield is not trained, because in practice it equals M3': the largest allowance factor of M3' without a directive is 3 x 1.5 = 4.5, below alpha_S = 6, and the shield changed 0 of 8 000 sensor actions for each of the three stored checkpoints (seeds 1000-1099, default directive; the count for seed 0 was repeated independently, also with exploration noise and with residuals at their bounds: 0). One edge case remains possible by reasoning and was not observed: in the last slots the local-computing test allows `e_loc > E`, and the shield then turns the action into a skip; the task fails either way (A-72). So M3' minus (a) measures the bound, and (a) minus (b) measures the shield when the bound is absent; the shield as such explains none of the gain of M3'. *Not trained:* (c) `fix_m`, `fix_k`, `fix_b`, `only_m`, `only_k`, `only_b` mask components of the stored M3' checkpoints at evaluation. Reported: M2 + M3' minus variant and variant minus M2, WS and Emergency success, nominal and pooled OOD; sensor actions over the energy cap for (b), and actions changed by the shield for (a), counted in evaluation only. *Registered reading:* a part "contributes" to nominal WS if M2 + M3' minus the variant is >= +1.0 pp with CI lower bound > 0; otherwise "no contribution shown". Limits: (c) shows what the trained policy relies on, not what training without that component would reach, and the effects need not add up. The reference is +4.20 pp on these seeds (F-34), not the +4.58 pp of the test seeds.

**S-G5 (N = 16 and 24): replaced by 20.12 (2026-12-16); the proposal below was never run.** Proposal: retrain M3' at each N (3 seeds x 50 000 episodes x 2 sizes = 6 runs) and compare with M2(2, 3, 2), DecOppPaced and UB-H-prio on 2000-2099, nominal, with the scaling of F1 (A-94). Reading: the sign and CI of M2 + M3' minus M2 at each N; no threshold.

**Cost.** Laptop, one thread and about 0.9 GB per process, at most 6 in parallel, niced. Nine runs at N = 8: two batches, about 1.5 hours (extrapolated from 43 minutes for three parallel runs). S-G5: about 1.6 hours if its six runs go in parallel (extrapolated from 200-episode timings).

**Order.** (i) code review and full test suite; (ii) approval of this text, commit; (iii) training; (iv) S-G2, S-G4 and the choice of V on 2000-2099; (v) freeze, then the single run on 9000-9099; (vi) independent recomputation, then findings.

| ID | Item | Value |
|---|---|---|
| A-89 | MAPPO-GRU | The MAPPO of arm 3 (same observation and action heads; no shield, no dual variable, no value ensemble) with the recurrent actor and critic of A-56 and whole-episode PPO of A-57; PPO constants of `mappo`, equal to those of `res_gru`; 50 000 episodes. `src/uavmec/agents/mappo_gru.py`, `configs/train_mappo_gru.yaml`. It shares with M3' the network sizes, observation, PPO constants and episodes; it lacks the M2 start, the bounded residual, the shield and the dual. Further differences that follow from its action space and are stated with the result: initial exploration std 1 on power and bandwidth (M3': 0.1 on the residual), random initial policy, and the entropy bonus over four action heads instead of three Gaussian components. |
| A-90 | Oracle trigger (exception to CLAUDE.md Rule 4, HUMAN 2026-12-15) | Fires exactly once per O1-O3 episode, at the first slot of the window given by `info["ood"]`, and never in nominal mode; the rule directive acts in the same slot. ttl 5 covers the 3-slot window and ends within the episode. Diagnostic only: seeds 2000-2099 (code guard), in a separate module, never shown to an actor, a prompt or the frozen trigger, and never reported as a method. |
| A-91 | Stronger actions | While a non-default directive is in force (gamma_Emg 2.0, ttl 5 as config 9): S1 multiplies the pacing factor of class Normal by 0.25 (0.75 to 0.1875); S2 reserves one subcarrier (the highest index) for Emergency; S3 does both. Action counts made at code review (calibration seeds 1000-1009, one checkpoint, directive always in force, no success rates looked at): S1 turns 117 of 119 Normal offloads into skips, so it nearly shuts Normal offloading off and is described that way; S2 moves every Emergency offload to one shared carrier. `src/uavmec/control/m4_strong.py`. |
| A-92 | Lyapunov baseline | Per sensor `Z(0) = 0`, `Z(t+1) = max(Z(t) + e(t)/E0 - 1/H, 0)`, with e(t) the energy really spent, E0 the episode budget, H = 10. Each slot takes the feasible action among skip, local and offload that maximises `V w_c 1[deadline met] - Z e/E0` (ties: lower energy). UAV choice, feasibility arithmetic, margin 2.0 and information as M2. Z(0) = 0 makes the first slot greedy; kept as in the textbook form (R-29, R-30). V grid: {0.001, 0.003, 0.01, 0.03, 0.1, 0.3}, fixed from the energy scale only, without looking at any success rate: on seeds 1000-1099 the value at which serving and skipping tie, `Z e / (E0 w_c)`, has 1%, 50% and 99% quantiles 0.00035, 0.015 and 0.079 and maximum 0.147, and since `Z e / E0 <= 1/4` every V > 0.25 is the same greedy policy. Known weakness, stated before the run: because Z returns to 0 after about one skipped slot, V changes the behaviour little (share of sensor-slots served 0.47 to 0.57 from V = 1e-6 to greedy), and the rule neither adapts to the remaining battery nor knows that energy left at the end is worthless. It is the textbook form, not a tuned competitor; no fix is added. One instance per environment. `src/uavmec/baselines/lyapunov.py`. |
| A-93 | M3' ablation variants | (a) `a = u` instead of `tanh(u)`, with numerical guards only (non-finite to 0, abs(a) <= 1e6, pacing exponent within +-30) and the margin floor of A-73; (b) as (a), and the final projection E-24 is skipped while M2's own allowance and battery tests stay; (c) the named components of `(Delta_m, Delta_k, Delta_b)` are set to 0. All other constants as A-73 to A-75. In training under a mask only the active components enter the log-probability and the entropy (not used here: (c) is evaluated without training). `src/uavmec/agents/res_ablation.py`. |
| A-94 | Scaling with N (S-G5, not approved) | As F1 (19.2): `uav_compute_hz` = 3037877644.5754967 N / 8, per-sensor energy budget unchanged (eta = 0.05), K = 2, M = 4. |

### 20.11 Confirmation of the unbounded residual on unused seeds (registered 2026-12-16, approved by the HUMAN before any run)

**Why.** F-40 (validation 2000-2099): the variant of M3' trained without the bound on the residual exceeds M3' by 2.28 pp nominal WS [1.83, 2.75]. It was trained as an ablation and noticed on the validation seeds, so it needs one confirmation on seeds that no training, selection or analysis has used. The run on 9000-9099 registered in 20.10 (S-G1 and S-G3) is postponed by the HUMAN (2026-12-16); its arms are included here, on unused seeds.

**Main method: M2 + M3'-U (A-95).** M2, the residual actor without the bound, and the hard shield E-24 as the last step. No slow loop.
- *Weights.* The three stored checkpoints `results/r1_ext_train_2026-12-15/unbounded_seed{0,1,2}/final.pt` are used as they are: no further training, no fine-tuning, no checkpoint selection.
- *Only difference to M3'.* `a = u` in place of `a = tanh(u)` clipped to [-1, 1] (A-93 (a)); numerical guards only. Network, observation, reward, dual variable, PPO constants, 50 000 episodes and training seeds 0-2 are those of M3'.
- *The bound was absent in training as well.* M3'-U and M3' therefore have different weights. Removing the bound from the stored M3' weights at evaluation would be another policy: it has never been evaluated, F-40 says nothing about it, and it is not an arm of this registration.
- *Shield.* Kept as the final safety layer, alpha_S = 6 (A-72). Expected number of actions changed: 0 in the nominal mode, as on validation (0 of 96 000 over four modes). The count is reported per mode and checkpoint. A count above 0 is reported and is not by itself a failure; an energy violation is (gate below). The paper describes the shield as a guard and not as a source of the gain.

**Seeds (A-96): 9100-9199, 100 episodes per mode, opened once.** The range 10000-10099 proposed first cannot be used: training resets the environment with seed `10000 + 1 000 000 x training_seed + episode`, so 10000-10099 are the first 100 training episodes of every learned checkpoint with training seed 0 (M3', M3'-U, MAPPO-GRU and PD-ES-MAPPO-GRU). The training ranges are 10000-59999, 1010000-1059999 and 2010000-2059999. 9100-9199 lies outside them, outside calibration (1000-1099), validation (2000-2099) and the opened or closed ranges (5000-8099, 9000-9099). It does not occur in any seed column or seed field of the stored csv and json results, and the number 9100 occurs in the code only in tests, as a seed that must be refused or as synthetic data. Checked again on 2026-12-16 at the HUMAN's request, including seed ranges in manifests (198 csv and 864 json files, 0 hits; `results/r1u_seedcheck_2026-12-16/`): no validation, tuning, calibration or test step used it.

**Main comparison table: seven arms, the same 100 episodes in each mode (nominal, O1, O2, O3).**
| # | Arm | Checkpoints |
|---|---|---|
| 1 | M2 = `DecOppPacedPrio(2, 3, 2)` | none |
| 2 | M2 + M3' (bounded, former main method) | `results/r1_m3_train_2026-12-14/seed{0,1,2}` |
| 3 | **M2 + M3'-U (unbounded, main method)** | `results/r1_ext_train_2026-12-15/unbounded_seed{0,1,2}` |
| 4 | DecOppPaced = `DecOpportunisticPaced(2, 2)` | none |
| 5 | Lyapunov, V = 0.01 (F-38) | none |
| 6 | MAPPO-GRU (A-89) | `results/r1_ext_train_2026-12-15/mappo_gru_seed{0,1,2}` |
| 7 | PD-ES-MAPPO-GRU | `results/f2_runs_2026-12-02/fast_loop_gru_seed{0,1,2}` |
All rows are reported whatever the outcome. MAPPO-GRU has not been evaluated on any validation or test seed by the analysis scripts; its training-time validation log exists.

**Hypotheses (A-97), nominal mode, tested in this fixed order; a hypothesis is claimed only if all before it pass, so no further multiplicity correction is used.**
*Emergency condition of H-U1 and H-U2 (HUMAN, 2026-12-16):* it uses the mean paired difference only, `mean_diff >= -1.0 pp` (tolerance 1e-9, A-71); its confidence interval is reported and is not a pass condition.
- **H-U1 (against M2).** PASS iff WS(3) - WS(1) >= +2.5 pp with CI lower bound > 0, and Emergency(3) - Emergency(1) >= -1.0 pp (mean). Same rule as H-R1. Validation: +6.48 and +2.65 pp.
- **H-U2 (against the bounded M3').** PASS iff WS(3) - WS(2) >= +1.0 pp with CI lower bound > 0, and Emergency(3) - Emergency(2) >= -1.0 pp (mean). Validation: +2.28 and +1.51 pp.
- **H-U3 (against the class-blind rule).** PASS iff WS(3) - WS(4) has CI lower bound > 0, and Emergency(3) - Emergency(4) has CI lower bound > 0. Validation: +1.56 [+0.83, +2.30] and +20.1 [+18.3, +22.0] pp.
- **Safety gate.** Zero energy-cap, battery and reserved-subcarrier violations in every slot of arms 2 and 3 in all modes; otherwise the arm is reported as unsafe and no hypothesis is claimed.

*Consequences fixed now.* H-U1 and H-U2 pass: M2 + M3'-U is the main method of the paper and M3' is reported as its bounded version. H-U1 or H-U2 fails: M3' stays the main method and F-40 is reported as not confirmed. H-U3 fails: no claim of a higher WS than DecOppPaced is made. No second run, no other variant and no change of threshold after the opening.

**Descriptive, no threshold.** Arm 3 minus each other arm in nominal WS, nominal Emergency, pooled OOD WS, pooled OOD Emergency and OOD-window Emergency (30 differences, the number stated with the results); per-checkpoint means; shield counts. The statement "the advantage is not explained by a recurrent network or a longer training" is made only if the CI lower bounds of nominal WS and nominal Emergency are > 0 against both arms 6 and 7 (rule of S-G1).

**Statistics.** Mean over the three checkpoints per episode, paired by seed, percentile bootstrap 95%, 10 000 resamples, RNG seed 0, tolerance 1e-9 (A-71). Pooled OOD = 300 (mode, seed) pairs, as 19.7; intervals that resample whole seeds are reported beside them. The bootstrap covers episodes, not training seeds (n = 3): a stated limitation.

**Execution lock (A-98).** Every process runs on the efficiency cores only (`taskset -c 12-19`), niced, one thread each, 4 worker processes. The guard reads the package temperature every second, pauses all workers at 75 C and resumes them at 65 C; it also pauses at 10% battery without mains and stops the run below 300 MB of free RAM. Mains power is required at the start, and the HUMAN closes Chrome. A full dry run on validation 2000-2099 with the same launcher must first stay at or below 85 C; if not, the number of workers is reduced to 2 and the dry run repeated, before the freeze. The target is below 90 C. It cannot be guaranteed by this setup, because other programs also heat the CPU: on 2026-12-15 the package reached 95 C while all our workers were paused. The maximum is logged and reported. Pausing and the number of workers do not change any result; a stop for low RAM voids the run like a crash.

**Amendment of A-98 (HUMAN, 2026-12-16, before the opening of 9100-9199).** Mains power is no longer required at the start, for the dry run and for the final run (`--allow-battery`); the pause at 10% battery without mains stays. The turbo clock is switched off by the HUMAN for both (dry runs with turbo on: 2 workers 89 C, 1 worker 87 C; with turbo off and 2 workers: 53 C on battery). 2 workers are used. Because the launcher changes, the dry run and the freeze are repeated. Arms, seeds, hypotheses, thresholds and consequences are unchanged.

**Order.** (i) HUMAN approval of this text (given 2026-12-16 for steps (i) to (iv)), commit; (ii) new script from `r1_ext_test.py` (which is not used on 9000-9099) with tests first and an independent review; (iii) dry run on 2000-2099, which must reproduce the stored rows of arms 1 to 5 exactly, and those of arm 7 in the stored fields; the rows of arm 6 are written to a file that is not inspected before the opening; (iv) freeze: record with sha256 of code, configuration and all 12 checkpoints, tag `r1u-frozen`, clean tree; (v) HUMAN approval of the opening; (vi) one run on 9100-9199 with a once-only marker, where any crash voids the run; (vii) analysis by the registered script and recomputation by a checker written before the opening; (viii) findings and report. No LLM and no training.

| ID | Item | Value |
|---|---|---|
| A-95 | Main method M3'-U | A-93 (a) trained without the bound, with the shield; stored checkpoints, no further training. |
| A-96 | Seeds of the confirmation | 9100-9199, opened once; 10000-10099 refused because they are training episodes. |
| A-97 | Hypotheses and thresholds | H-U1 to H-U3 in fixed order, safety gate, consequences as above. |
| A-98 | Execution lock | Cores 12-19, 4 workers of one thread, pause at 75 C, resume at 65 C. No effect on results. |

### 20.12 S-G5: M3'-U at N = 16 and N = 24 (registered 2026-12-16, approved by the HUMAN before any training)

**Approved (HUMAN, 2026-12-16):** this text, its commit, the code with tests and an independent review, and a timing measurement of about 5 minutes. **Not approved yet:** the twelve trainings (after the timing report) and the opening of 9200-9299. It replaces the S-G5 proposal of 20.10, which was written for the bounded M3'. Precondition (HUMAN): the main experiment at N = 8 (20.11) is finished first; it is (F-41).

**Question.** Does the gain of M2 + M3'-U over M2, and over the class-blind rule, hold at 16 and 24 sensors when the learned part is retrained at that size?

**1. Environment (A-99)**
env-v3.3 with two overrides, as in F1 (19.2): `n_sensors = N`, `uav_compute_hz = 3037877644.5754967 N / 8` (6075755289.150993 at N = 16; 9113632933.72649 at N = 24), so the expected load stays rho = 1.6. Unchanged: energy budget per sensor, K = 2 UAVs, M = 4 subcarriers each, H = 10, classes, weights, deadlines, windows O1-O3. Carriers do not grow with N: 1, 2 and 3 sensors per carrier on average if all offload, so interference grows. The result is about this scaling rule only.

**2. Arms (A-100): five, at each N**
| # | Arm | Training at this N |
|---|---|---|
| 1 | M2 = `DecOppPacedPrio(2, 3, 2)` | none |
| 2 | M2 + M3' (bounded) | 3 seeds |
| 3 | **M2 + M3'-U** (main) | 3 seeds |
| 4 | DecOppPaced(2, 2) | none |
| 5 | Lyapunov, V = 0.01 | none |

Not included: MAPPO-GRU, PD-ES-MAPPO-GRU, UB-H-prio, slow loop, language model. Consequence: no statement about learned baselines without the rule, or about the distance to the upper bound, at N = 16 or 24.
All rule parameters were chosen at N = 8 and are kept. The rules are therefore not tuned at the new sizes; this is stated with the results.

**Scale check of the three rules (2026-12-16, non-learning, nominal, 2000-2099; `results/s_g5_draft_2026-12-16/baseline_scaling_check.csv`).** No parameter is tied to N = 8 or to a fixed compute rate: the processing time is read from `uav_compute_hz`, the UAV load term is arrivals / N, and the Lyapunov queue is divided by the energy budget of one sensor, so V has no unit. Computing demand per UAV and slot is 0.0258, 0.0258 and 0.0259 s at N = 8, 16, 24. M2 and DecOppPaced reproduce the stored F-27 rows with difference 0 at all three sizes.

| Share of sensor-slots offloaded | N = 8 | N = 16 | N = 24 |
|---|---|---|---|
| M2 | 0.483 | 0.482 | 0.478 |
| DecOppPaced | 0.620 | 0.604 | 0.600 |
| Lyapunov | 0.571 | 0.543 | 0.528 |

This shows that the parameters are not mis-scaled. It does not show that they are the best ones at N = 16 or 24. Two effects are real properties of the environment, not errors: one task is processed faster (mean 6.4, 3.2, 2.2 ms), and interference, which no rule models, grows. No success value of the Lyapunov rule was computed.

**3. Network and training budget (A-101)**
| | N = 8 (done) | N = 16 | N = 24 |
|---|---|---|---|
| Actor input (local observation) | 23 | 23 | 23 |
| Actor: Linear 128, GRU 128, Linear 3 | 102 534 parameters | same | same |
| Number of actors (one per sensor, no sharing) | 8 | 16 | 24 |
| Critic input, 9N + 14 | 86 | 158 | 230 |
| Critic: Linear 64, GRU 32, Linear 1 | 15 009 | 19 617 | 24 225 |
| Value heads (same form as the critic) | 5 | 5 | 5 |
| All trained parameters | 910 326 | 1 758 246 | 2 606 166 |
| Episodes per run | 50 000 | 50 000 | 50 000 |
| Slots per run (H = 10) | 500 000 | 500 000 | 500 000 |
| Sensor decisions per run | 4.0 M | 8.0 M | 12.0 M |
| Decisions per actor | 500 000 | 500 000 | 500 000 |

Only the width of the first critic layer and the number of actors change. Hidden sizes, learning rates, PPO constants, rollout (32 episodes, 10 epochs), initial std, dual constants and the final-checkpoint rule are those of N = 8. N = 8 checkpoints are not reused. Training seeds 0, 1, 2.
Known risk: the critic is trained on the mean reward of all sensors, so the share of one sensor in it falls from 1/8 to 1/16 and 1/24. With the same number of episodes learning can be weaker at larger N. No extra episodes are added after seeing results. A weaker result is reported as "with this budget".

**4. Seeds (A-102)**
Training resets 10000 + 1 000 000 seed + episode, nominal only. Monitoring in training and equality checks of code: 2000-2099. Dry run: **9300-9319**, used for nothing else. Test: **9200-9299**, opened once, the same seeds at both sizes; the code refuses them in every other command. A scan of all stored result files (507 csv, 994 json) finds no use of 9200-9299 or 9300-9319 as a seed. The dry run prints and reports technical facts only (completeness, finite values, counters, time, temperature), no success value, and nothing is tuned on it. Known before: M2 and DecOppPaced at both sizes on 1000-1099 and 2000-2099 (F-27; WS at N = 16: 0.510 and 0.532, at N = 24: 0.524 and 0.536). No learned method and no Lyapunov rule has been run at these sizes, apart from a 200-episode timing run of the bounded version whose success values were not reported.

**5. Hypotheses (A-103), nominal mode, 100 episodes**
Tested in this fixed order; one is claimed only if all before it pass.
1. **H-S1 (N = 16), M3'-U against M2:** WS mean difference >= +2.5 pp and the lower bound of its 95% CI > 0, and Emergency mean difference >= -1.0 pp (mean only, as 20.11).
2. **H-S2 (N = 24), M3'-U against M2:** same rule.
3. **H-S3 (N = 16), M3'-U against DecOppPaced:** the lower bound of the 95% CI of the paired difference is > 0 for nominal WS **and** for nominal Emergency. Both are needed; there is no minimum size.
4. **H-S4 (N = 24), M3'-U against DecOppPaced:** same rule as H-S3.

**Safety gate (mandatory, as 20.11).** Zero violations in every slot, mode and checkpoint of **both** M3' (arm 2) and M3'-U (arm 3): energy (the estimated-energy cap after the shield, counters `violations` and `cap_violations`) and reserved subcarriers. Judged separately at each N. If it fails at a size, the arm is reported as unsafe and the hypotheses of that size count as not passed. There is no separate battery counter; the energy cap covers it (P-077).

**Shield (reported, as 20.11).** For arms 2 and 3: number of actions, actions changed by the shield and actions above the cap, per N, mode and checkpoint. At N = 8 the number changed was 0. A count above 0 is reported and is not by itself a failure.

*Consequences fixed now.* H-S1 and H-S2 pass: the paper may say that the gain over M2 holds at 8, 16 and 24 sensors under this scaling rule. Only H-S1 passes: the claim stops at 16. Any hypothesis after the first failed one is descriptive. H-S1 fails: the claim stays at N = 8 and the negative result is reported. The main method of the paper does not change in any case. No second run, no new threshold, no tuning after the opening.

*Descriptive:* at each N, arm 3 minus each other arm in nominal WS, nominal Emergency, pooled O1-O3 WS and Emergency, and window Emergency (2 x 4 x 5 = 40 differences); results per checkpoint; success of Important and Normal tasks, which was not recorded in 20.11.
*Statistics:* as 20.11 (mean over three checkpoints per episode, paired by seed, percentile bootstrap, 10 000 resamples, RNG seed 0; whole-seed intervals beside the pooled ones). Training variation is not covered (n = 3). A failed or diverged run is reported and not replaced.

**6. Execution (A-104)**
Cores 12-19 (8 efficiency cores), one thread per process, niced, turbo clock off, guard of 20.11 (pause at 75 C, resume at 65 C, stop below 300 MB RAM). Training: 6 processes in parallel, about 0.9 GB each (5.4 GB). Evaluation: 2 processes. The dry run must stay at or below 85 C before the freeze; it is shorter than the test run (20 episodes against 100), so the guard also runs during the test. In training the guard is the limit; the maximum is reported. Mains power for training.
Training can be paused and resumed from checkpoints (every 500 episodes). Whether a resumed run equals an unbroken one exactly must be tested before the runs.

**7. Time (estimates, nothing was run for them)**
Basis: (a) 200-episode timings of 2026-12-15 on unrestricted cores, extrapolated to one run of 50 000 episodes alone: 54 min (N = 16), 74 min (N = 24); evaluation of 20 episodes 0.55-0.57 s and 0.72-0.87 s against 0.33-0.43 s at N = 8. (b) The run of 20.11 on the efficiency cores with turbo off: 8.0 s per learned job of 100 episodes. Efficiency cores without turbo are slower by an assumed factor of 2.8 (clock ratio 5.4 / 1.9 GHz) to 4.8 (evaluation times of (a) against (b); not the same code). Six processes side by side: factor 1.0 to 1.3. Training speed on these cores was never measured; this is the weakest part.

| | N = 16 | N = 24 | Both |
|---|---|---|---|
| Training, 6 runs in parallel | 2.5 to 5.6 h (middle 3.9 h) | 3.5 to 7.7 h (middle 5.4 h) | 6.0 to 13.3 h (middle 9.3 h) |
| Dry run on 9300-9319 | 1 to 2 min | 1 to 2 min | 2 to 4 min |
| Single test run on 9200-9299 | 3 to 5 min | 4 to 7 min | 7 to 12 min |

Middle = factor 3.8 and 1.15. With 3 processes in parallel the training time is about 1.7 to 2 times as long.
Timing step: short throwaway trainings on these cores with 6 processes side by side at each size, timing, temperature and number of guard pauses only, no success value read. If the guard pauses often, the same with 4 processes; the setting with the higher throughput is proposed. Then a corrected schedule is reported before the long runs. If the corrected total is above 14 h, stop and ask.

**8. Order and gates**
(i) HUMAN approval of this text (given), commit. (ii) Code, tests first: two config files for N = 16 and 24, the test script for variable N, records of per-class success, a resume-equality test, a checker written before results; independent review; M2 and DecOppPaced must reproduce F-27 on 2000-2099 through the new script. (iii) Timing step, report, stop. (iv) HUMAN approves the training; training N = 16, then N = 24. (v) Dry run, freeze, tag `r1s-frozen`. (vi) HUMAN approves the opening. (vii) One run, analysis, recomputation, finding. Reported at (iii), (v) and (vii).

| ID | Item | Value |
|---|---|---|
| A-99 | Scaling with N | As A-94 and F1: `uav_compute_hz` proportional to N, budget per sensor, K and M unchanged. |
| A-100 | Arms | Five; rule parameters of N = 8 kept. |
| A-101 | Network and budget | Form of N = 8, one actor per sensor, critic input 9N + 14; 50 000 episodes, seeds 0-2, no extension. |
| A-102 | Seeds | Test 9200-9299 (once), dry run 9300-9319. |
| A-103 | Hypotheses | H-S1 to H-S4 in fixed order, safety gate per N, consequences as above. |
| A-104 | Execution | Cores 12-19, turbo off, guard of 20.11; number of parallel trainings set after the timing step. No effect on results. |

**Amendment of A-104 (HUMAN, 2026-12-16, before the opening of 9200-9299).** Training used all cores and ran the twelve trainings side by side instead of six at a time on cores 12-19, and mains power was not required after the start. Guard (pause at 75 C) and turbo setting unchanged. Placement does not change results: one 64-episode case was bit-identical on performance and efficiency cores. The dry run and the test run may start on battery, as in the amendment of A-98; they stay on cores 12-19 with 2 workers. Arms, seeds, hypotheses, thresholds and consequences are unchanged.
