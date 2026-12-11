# E5 + E5a summary, and overview of all experiments (status 2026-12-10)

Sources:
- `results/eval_e5/` and `results/eval_td3gait/` (E5a): `report_max180min.md`, `final_max180min.csv`.
- E2–E4: `SUMMARY_E2.md`, `SUMMARY_E3_E4.md` (same evaluation protocol).

Queues (no errors; every run logged the pose scale it used):
- `scripts/queue_e5.sh`: 2026-12-07 19:35 → 12-08 14:56, scale −1.0.
- `scripts/queue_td3_gait.sh` (E5a): 2026-12-09 10:01 → 16:22, scale −2.5.

Conventions:
- Values are mean [min–max] over seeds.
- Final policy = last checkpoint ≤ 180 min; 100 deterministic episodes per condition.
- Pose cost = raw Σ wᵢ(qᵢ − q_defaultᵢ)² per step, from the training logs:
  - RL-X: training episodes, 160–180 min;
  - Brax: eval episodes at the final checkpoint.
  - The two frameworks are comparable only within themselves.

## All experiments

| Exp | Question | Change vs baseline | Algorithms | Seeds | Status |
|---|---|---|---|---|---|
| E1 | baseline | ppo03 (incl. effort terms action_rate/dof_acc/energy), frozen defaults | PPO, FastSAC, FastTD3 | PPO 2, off-policy 1 | done |
| D2 | why does PPO stall? | PPO: 100M without effort terms, then ppo03 | PPO | 1 | done |
| E2 | strong PPO vs off-policy, 3 h | PPO + effort-term curriculum (switch 100M) | all | 3 | done |
| E3 | do the effort terms change the picture? | reward without effort terms, no curriculum | all | 3 | done |
| E4a | FastSAC speed from its noise level? | target entropy 0 → −29 | FastSAC | 2 | done |
| E4b | FastTD3 jerk from its noise? | noise_std_max 0.4 → 0.1 | FastTD3 | 1 | done |
| E4c | FastSAC from its replay reuse? | policy updates per step 2 → 1 (critic updates/env step 8 → 4) | FastSAC | 2 | done |
| E5 | stronger pose term: gait, cost, PPO stall? | pose −0.2 → −1.0; PPO curriculum switch at 200M | all | 3 | done (seed key 2 added 2026-12-11) |
| E5a | can a TD3-specific reward fix FastTD3's gait? (reward side, as Seo et al.) | pose −0.2 → −2.5 (`h2_ppo03_pose12.json`) | FastTD3 | 2 | done |
| E4d | is FastTD3's arm swing from its unsmoothed critic? (algorithm side) | smoothing_epsilon 0.001 → 0.2, E2 reward | FastTD3 | 2 | done 2026-12-10 (`results/eval_td3gait/`) |

## All results at 3 h

Columns:
- Push fall = fall rate with the training pushes; push 1.0 = fixed push of 1.0 m/s.
- Jerk = rms joint-target change per step (no pushes). Power is without pushes.
- Threshold = first checkpoint with ≤ 5 % falls and vx error ≤ 0.35 m/s (no pushes).
- Pose cost: from the training logs (see above). RL-X and Brax are not comparable with each other. E3: seed 0 only.

| Exp | Policy | Seeds | Threshold [min] | Push fall | Push 1.0 | Power [W] | Jerk [rad] | Pose cost | Note |
|---|---|---|---|---|---|---|---|---|---|
| E1 | PPO (no curriculum) | 2 | 171 | 0.75 | 0.82 | 144 | 0.027 | – | stalls at ~200M (σ collapse) |
| E2 | PPO + curriculum (100M) | 3 | 61 | 0.62 | 0.58 | 197 | 0.033 | 0.17 | |
| E2 | FastSAC | 3 | 23 | 0.45 | 0.33 | 211 | 0.033 | 0.22 | |
| E2 | FastTD3 | 3 | 90 | 0.53 | 0.42 | 315 | 0.053 | 0.91 | |
| E3 | PPO | 3 | 59 | 0.44 | 0.27 | 317 | 0.045 | 0.20 | no stall |
| E3 | FastSAC | 3 | **10** | **0.16** | 0.05 | 355 | 0.045 | 0.28 | |
| E3 | FastTD3 | 3 | 30 | 0.17 | **0.03** | 644 | 0.095 | 1.00 | |
| E4a | FastSAC, entropy target −29 | 2 | 20 | 0.53 | 0.42 | 301 | 0.048 | – | +43 % power |
| E4b | FastTD3, noise max 0.1 | 1 | not reached | 0.80 | 0.79 | 263 | 0.045 | – | stops learning |
| E4c | FastSAC, half update ratio | 2 | 25 | 0.46 | 0.27 | 204 | 0.033 | – | same as E2 |
| E5 | PPO + curriculum (200M), pose ×5 | 3 | 52 | 0.60 | 0.53 | 192 | 0.033 | 0.11 | pose cost −37 % (seeds 0–1) |
| E5 | FastSAC, pose ×5 | 3 | 17 | 0.47 | 0.34 | 197 | 0.032 | 0.15 | pose cost −34 % |
| E5 | FastTD3, pose ×5 | 3 | 105 (2/3 seeds) | 0.51 | 0.33 | 242 | 0.045 | 0.31 | pose cost −66 % |
| E5a | FastTD3, pose ×12.5 | 2 | 95 | 0.56 | 0.41 | 210 | 0.044 | 0.13 | pose cost −86 %, foot tilt 20° |
| E4d | FastTD3, target smoothing 0.2 (E2 reward) | 2 | 80 (1/2 seeds) | 0.70 | 0.68 | 235 | 0.041 | 0.88 | smoother, much less robust |

## E5 results at 3 h (vs E2, same reward except the pose scale)

| Exp | Policy | n | Threshold [min] | Falls no push | Falls push | push 1.0 | push 1.5 | vx err | yaw err | Power [W] | CoT | Jerk | Foot tilt p95 [°] | Pose cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 | FastSAC | 3 | 23 | 0.00 | 0.45 [0.44–0.46] | 0.33 | 0.79 | 0.234 | 0.293 | 211 | 0.48 | 0.033 | 11.9 | 0.22 |
| E5 | FastSAC | 3 | 17 ± 5 | 0.00 | 0.47 [0.45–0.50] | 0.34 | 0.81 | 0.245 | 0.337 | 197 [192–201] | 0.46 | 0.032 | 13.3 | 0.15 (−34 %) |
| E2 | FastTD3 | 3 | 90 | 0.01 | 0.53 [0.49–0.56] | 0.42 | 0.86 | 0.350 | 0.212 | 315 | 0.88 | 0.053 | 10.0 | 0.91 |
| E5 | FastTD3 | 3 | 105 ± 35 (2/3 seeds; s2 misses on vx error 0.45) | 0.00 | 0.51 [0.49–0.53] | 0.33 | 0.83 | 0.434 | 0.222 | 242 [241–242] | 0.74 | 0.045 | 15.5 | 0.31 (−66 %) |
| E5a | FastTD3, pose ×12.5 | 2 | 95 ± 5 (90 / 100) | 0.01 | 0.56 [0.54–0.58] | 0.41 | 0.87 | 0.383 | 0.224 | 210 [202–219] | 0.60 | 0.044 | 19.7 [18–21] | 0.13 (−86 %) |
| E2 | PPO + curriculum (100M) | 3 | 61 | 0.02 | 0.62 [0.61–0.63] | 0.58 | 0.95 | 0.246 | 0.212 | 197 | 0.47 | 0.033 | 10.3 | 0.17 |
| E5 | PPO + curriculum (200M) | 3 | 52 ± 3 | 0.00 | 0.60 [0.55–0.64] | 0.53 | 0.92 | 0.243 | 0.254 | 192 [186–197] | 0.46 | 0.033 | 12.9 | 0.11 (−37 %, seeds 0–1) |

PPO stage 1 (E3 reward + pose ×5) vs E3 PPO on the same training seeds (--seed 1, 2):
- threshold 53 min (both seeds, ~91M) vs 48/59 min;
- pose cost at 200M 0.15 vs 0.20.

## E5 findings

1. **The pose term does not stall PPO.**
   - Stage 1 reaches the threshold at the same time as E3 PPO on the same seeds (53 vs 48–59 min), while already
     lowering the pose cost by 25 %.
   - This fits the mechanism: a state penalty has no 2σ² exploration part, unlike action_rate/dof_acc/energy.
2. **The pose term works for every algorithm, most for FastTD3.**
   - Pose cost: −34 % (FastSAC), −37 % (PPO), −67 % (FastTD3).
   - FastTD3 also gets −23 % power (315 → 242 W) and −17 % jerk (0.053 → 0.044) without breaking learning.
     Reducing its exploration noise (E4b) could not do that.
   - FastTD3 remains the least natural: 2× FastSAC's pose cost, 1.3× its jerk and 1.2× its power. Its
     forward-speed tracking also got worse (vx error 0.35 → 0.43).
3. **The robustness cost is small.**
   - Push fall: FastSAC +0.03 (0.49, just above E2's range), FastTD3 −0.03 (inside E2's range), PPO −0.05 (the
     curriculum switch also moved, see caveats).
   - Push 1.5 is unchanged for all.
4. **Foot tilt p95 rises for all** (10–12° → 13–15°), but the feet look the same in the videos (walk course).
   This is a tail effect (turns, pushes), not a visible gait change, and not a headline result.
5. **The ranking is unchanged, and the gap to PPO is smaller.**
   - FastSAC: 15 min / 0.49 / 197 W. PPO: 53 min / 0.58 / 191 W.
   - At about equal power, FastSAC falls 0.12 less often with 3 seeds (2 seeds: 0.09; E2: 0.17 less).
   - The narrower gap comes mostly from PPO's later switch, or from the pose term helping PPO. E5 cannot separate
     the two.

## E5a findings (FastTD3 only, pose −2.5 = 12.5× E2, 2.5× E5)

E5a is the reward-side fix: FastTD3 gets its own reward, as in Seo et al.'s algorithm-specific tuning. It is
therefore outside the shared-reward comparison.

1. **A stronger pose term brings FastTD3's posture and power to FastSAC's level.**
   - Pose cost 0.91 (E2) → 0.30 (E5) → 0.13 (FastSAC E2: 0.22, E5: 0.14).
   - Power 315 → 242 → 210 W (FastSAC E2: 211 W).
2. **The jerk does not improve further.**
   - Joint-target change: 0.053 (E2) → 0.044 (E5) → 0.044 (E5a), still 1.3× FastSAC's 0.033.
   - The part of FastTD3's jerk that the pose term can reach is gone at ×5. What remains looks algorithm-side.
     E4d tests this.
3. **Learning and robustness are only slightly affected.**
   - Threshold 95 min (90 / 100), within E2/E5's range (60–140).
   - Push fall 0.56 [0.54–0.58]: the top of E2's range (0.49–0.56), slightly above E5's 0.50.
   - Push 1.0: 0.41 (E2: 0.42).
   - vx error 0.38 (E2: 0.35, E5: 0.43).
4. **Foot tilt p95 rises further** (10° → 15° → 20°), and heel height p95 to 0.15 m (E2 0.13). It still needs to
   be checked in a video. This is the trend that might become visible.
5. **The arm swing has not been checked in videos yet.** The metrics suggest less posture deviation but the
   same jerk. Video:
   `scripts/videos_e2_e5.sh` does not include E5a yet. Use the E2 vs E5 FastTD3 command with
   `runs/h2/fasttd3_e5a_pose12_s0/*/snapshots/t0180min_0113M.model`.

## E4d findings (FastTD3, target-policy smoothing σ 0.001 → 0.2, E2 reward, 2 seeds)

Confirmed in the queue log: `running with: --algorithm.smoothing_epsilon=0.2`. Seed 1 exit code 143 = the
queue's stop at 186 min (as in E5a). Same eval set as above (`results/eval_td3gait/report_max180min.md`).

| Metric (100 ep., mean [range]) | E2 FastTD3 (3) | E4d (2) | E5a (2) | E2 FastSAC (3) |
|---|---|---|---|---|
| threshold [min] | 90 (3/3) | 80 (**1/2** seeds) | 95 | 23 |
| falls no push / noisy | 0.01 / 0.03 | 0.005 / 0.03 | 0.005 / 0.02 | 0.00 / 0.00 |
| vx error no push | 0.350 | 0.433 [0.40–0.47] | 0.383 | 0.234 |
| push fall (training pushes) | 0.53 | **0.70** [0.68–0.72] | 0.56 | 0.45 |
| push 0.5 / 1.0 / 1.5 | 0.07 / 0.42 / 0.86 | 0.12 / **0.68** / 0.985 | 0.03 / 0.41 / 0.87 | 0.02 / 0.33 / 0.79 |
| power [W] / CoT | 315 / 0.88 | 235 / 0.83 | 210 / 0.60 | 211 / 0.48 |
| jerk [rad] | 0.053 | **0.041** | 0.044 | 0.033 |
| heel p95 [m] / foot tilt p95 [°] | 0.134 / 10.0 | 0.118 / 10.1 | 0.146 / 19.7 | 0.111 / 11.9 |
| pose cost (training logs) | 0.91 | 0.88 [0.87–0.89] | 0.13 | 0.22 |

1. **Smoothing the critic target makes FastTD3 smoother.** Jerk −22 % (0.053 → 0.041, lower than any
   reward-side fix: E5/E5a 0.044), power −25 %, heel height lower, foot tilt unchanged. This supports the
   critic-side part of the hypothesis: an unsmoothed target lets the actor exploit sharp, noisy Q peaks.
2. **But it does not fix posture.** Pose cost 0.88 ≈ E2 0.91 (FastSAC 0.22). The arms are held away from the
   default as before; only the step-to-step target changes are smaller. Posture is a reward-side issue
   (E5a), jerk partly a critic-side one (E4d); the two fixes are complementary, not alternatives.
3. **It costs robustness and tracking heavily.** Push fall 0.53 → 0.70, push 1.0 0.42 → 0.68 (the worst
   value of any off-policy run except E4b), vx error 0.35 → 0.43; only 1 of 2 seeds meets the threshold
   (the other fails on vx error). CoT barely improves (0.83) because the robot also covers less distance.
   Likely reason: σ = 0.2 in the target averages Q over ±0.2 action units (up to ~0.09 rad on legs), so
   precise, sharp recovery steps are undervalued and the policy becomes conservative.
4. **Decision (as planned):** E2 FastTD3 (authors' humanoid default 0.001) stays in the main table. E4d is
   reported as a mechanism finding: the small smoothing in the official FastTD3 humanoid configs trades
   smoothness for robustness, the same smoothness–robustness trade-off seen in E3 and E4a.
5. **Prediction check** (written before the run): jerk towards 0.033–0.044 ✓ (0.041); pose cost and power
   towards FastSAC: power partly ✓ (235 vs 211), pose ✗; "tracking and threshold slightly worse": worse than
   predicted (push robustness not predicted).
6. Caveats: 2 seeds, one value of σ (0.2, the classic TD3 value for actions in [−1, 1]); an intermediate value
   (e.g. 0.05) might keep the robustness. Not planned unless asked.

Report bug found and fixed 2026-12-10:
- The first `eval_td3gait` report mixed the copied E5 evaluations into "FastTD3" (E2) seeds 0/1. They kept the
  runs-file name of their source.
- Effects: E2 threshold 80 instead of 90 min; E5 rows missing.
- Fixed by renaming the alg in the copies and regenerating the report. The old report is in
  `results/eval_td3gait/before_relabel/`. The queue now renames the copies itself.

## Video observations (user, 2026-12-09) vs metrics

- Videos are in `results/videos/`, made with `scripts/videos_e2_e5.sh`: seed 0; the PPO reward comparisons use
  --seed 2.
- They are single episodes on scripted courses, so they illustrate the metrics; they do not replace them.

| Video | Observation | Metric agreement |
|---|---|---|
| E2 vs E3, FastSAC / FastTD3 | without effort terms the arms look worse for FastSAC too; FastTD3 swings even more | ✓ jerk 0.033 → 0.045 (FastSAC), 0.053 → 0.095 (FastTD3); pose cost +26 % / +10 %; power 1.7× / 2× |
| E2 vs E5, all | feet look very similar; FastSAC smooth; FastTD3 improves but its arms still swing much more than the others | ✓ FastTD3 pose cost −67 % but still 2× FastSAC; jerk 0.044 vs 0.033; foot tilt change not visible (finding 4) |
| E2 vs E5, PPO | E5 a bit smoother, does not fall at the final stop of the walk course | partly: pose cost −37 %, power −3 %, jerk unchanged (0.033); no-push falls 0.02 → 0.01, push fall 0.62 → 0.58 (two changes: pose, switch at 200M) |
| E4, FastSAC | half update ratio looks like the default; entropy −29 walks but the arms flare a lot, like FastTD3 | ✓ E4c identical metrics; E4a jerk 0.048 and power 301 W, close to FastTD3 (0.053, 315 W) |
| E4, FastTD3 | noise max 0.1 falls immediately | ✓ 11 % falls without pushes, vx error 0.50, threshold not reached |
| walk_push E2 / E3 / E5 | E2: PPO falls, the others not; E3: all stable; E5: PPO falls again | ✓ ranking of push fall in every reward (E2 0.62 vs 0.45/0.53; E3 0.44 vs 0.16/0.17; E5 0.58 vs 0.49/0.50); one course, so luck matters when rates are ~0.5 |
| ppo01 vs ppo03 (feet terms), Brax PPO | ppo03: no heel kicking, more natural walking | ✓ purpose of the ppo03 feet terms; note the ppo03 policy is E1 PPO (600M, low σ, feet barely lift, heel p95 0.05 m) |
| PPO vs FastSAC, same reward | almost the same gait | ✓ E2: 197 vs 211 W, jerk 0.033 vs 0.033; E5: 191 vs 197 W, 0.033 vs 0.033 |

## Cross-experiment reading (hypothesis)

Arm flailing appears exactly in the low-entropy actors:
- FastTD3 (deterministic actor);
- FastSAC with entropy target −29 (E4a).

It does not appear in PPO or in FastSAC with target 0, which reach almost the same gait.

What it is not:
- It is not the exploration-noise amplitude: E4b used less noise and changed little.
- The reward alone does not remove it:
  - E5 (pose ×5) still leaves FastTD3 at 2× the pose cost.
  - E5a (pose ×12.5) brings pose cost and power to FastSAC's level, but the jerk stays at 0.044.

Likely mechanism:
- The arms matter little for the return, so the critic's Q is nearly flat and noisy along the arm dimensions.
- A deterministic or low-entropy actor follows those noisy gradients.
- A high-entropy policy, and its critic (trained on widely spread actions), averages them out.

Supporting detail: RL-X FastTD3's target-policy smoothing noise is `smoothing_epsilon` 0.001 (clip 0.5), which
is practically off (original TD3: 0.2). Nothing smooths its critic along these dimensions.

Tests:
- done, reward side: E5a;
- done, critic side: E4d (smoothing 0.2): jerk −22 %, posture unchanged, much less push-robust;
- optional: an arm-specific term (arm pose/action_rate) applied to all algorithms.

## Predictions written before the runs vs outcome

E5 (RESEARCH_TODO, 2026-12-07):

| Prediction | Outcome |
|---|---|
| (1) PPO stage 1 threshold ~50–70 min, no stall | ✓ 53 min |
| (2) pose cost drops for all, most for FastTD3 | ✓ −34 / −37 / −67 % |
| (3) push fall rises somewhat for all | mostly ✗: FastSAC +0.03, FastTD3 −0.03, PPO −0.05 |
| (4) PPO + curriculum (200M) more robust than E2's 0.62 | ✓ 0.58 (two changes, see caveats) |
| (5) FastSAC below PPO in the trade-off figure | ✓ (gap 0.09 at equal power, was 0.17) |

E5a (2026-12-09):

| Prediction | Outcome |
|---|---|
| pose cost and jerk move towards FastSAC's | pose cost ✓ (0.13, FastSAC level); jerk ✗ (0.044, as E5) |
| push fall rises (hip roll / ankles held tighter) | slightly ✓: 0.56 vs E5 0.50, top of E2's range |
| threshold may exceed 3 h | ✗: 95 min |

## Caveats

- 2 seeds. FastTD3's threshold varies a lot (70–140 min).
- E5's PPO differs from E2's PPO in two things: the pose term and the switch step (100M → 200M). The robustness
  gain cannot be attributed to either. A PPO-only run with the 200M switch on the E2 reward (2 seeds, ~6.5 h)
  would separate them.
- The pose cost comes from training logs (RL-X: stochastic training episodes; Brax: eval episodes), not from
  h2_play. A pose-deviation metric in h2_play is still missing.
- E5a is a different reward for FastTD3 only. Report it as "algorithm-specific reward tuning", not as part of
  the same-reward comparison.
- Same general caveats as E2–E4: one robot, flat terrain, no DR, Brax vs RL-X frameworks.
