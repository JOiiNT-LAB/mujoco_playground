# E5 summary + overview of all experiments (status 2026-12-09, with video observations)

Sources: `eval_e5/` (`report_max180min.md`, `final_max180min.csv`), E2/E3/E4 from `eval_e2/SUMMARY_E2.md` and
`SUMMARY_E3_E4.md` (same evaluation protocol). Queue `scripts/queue_e5.sh`, 2026-12-07 19:35 → 12-08 14:56, no errors,
every run logged pose scale −1.0. Values: mean [min–max] over seeds; final policy = last checkpoint ≤ 180 min;
100 deterministic episodes per condition. Pose cost = raw Σ wᵢ(qᵢ − q_defaultᵢ)² per step from the training logs
(RL-X: training episodes, 160–180 min; Brax: eval episodes at the final checkpoint), comparable within a framework only.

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
| E5 | stronger pose term: gait, cost, PPO stall? | pose −0.2 → −1.0; PPO curriculum switch at 200M | all | 2 | done |

## All results at 3 h

Final policy = last checkpoint ≤ 180 min; mean over seeds. Push fall = fall rate with the training pushes; push 1.0 =
fixed push of 1.0 m/s; jerk = rms joint-target change per step (no pushes); power without pushes. Threshold = first
checkpoint with ≤ 5 % falls and vx error ≤ 0.35 m/s (no pushes). Pose cost (training logs, see above; RL-X and Brax
not comparable with each other; E3 seed 0 only).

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
| E5 | PPO + curriculum (200M), pose ×5 | 2 | 53 | 0.58 | 0.50 | 191 | 0.033 | 0.11 | pose cost −37 % |
| E5 | FastSAC, pose ×5 | 2 | 15 | 0.49 | 0.34 | 197 | 0.033 | 0.14 | pose cost −34 % |
| E5 | FastTD3, pose ×5 | 2 | 105 | 0.50 | 0.32 | 242 | 0.044 | 0.30 | pose cost −67 % |

## E5 results at 3 h (vs E2, same reward except the pose scale)

| Exp | Policy | n | Threshold [min] | Falls no push | Falls push | push 1.0 | push 1.5 | vx err | yaw err | Power [W] | CoT | Joint-target change | Foot tilt p95 [°] | Pose cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 | FastSAC | 3 | 23 | 0.00 | 0.45 [0.44–0.46] | 0.33 | 0.79 | 0.234 | 0.293 | 211 | 0.48 | 0.033 | 11.9 | 0.22 |
| E5 | FastSAC | 2 | 15 ± 5 | 0.00 | 0.49 [0.47–0.50] | 0.34 | 0.79 | 0.242 | 0.347 | 197 [192–201] | 0.46 | 0.033 | 13.3 | 0.14 (−34 %) |
| E2 | FastTD3 | 3 | 90 | 0.01 | 0.53 [0.49–0.56] | 0.42 | 0.86 | 0.350 | 0.212 | 315 | 0.88 | 0.053 | 10.0 | 0.91 |
| E5 | FastTD3 | 2 | 105 ± 35 | 0.01 | 0.50 [0.49–0.50] | 0.32 | 0.82 | 0.427 | 0.222 | 242 [242–242] | 0.74 | 0.044 | 15.4 | 0.30 (−67 %) |
| E2 | PPO + curriculum (100M) | 3 | 61 | 0.02 | 0.62 [0.61–0.63] | 0.58 | 0.95 | 0.246 | 0.212 | 197 | 0.47 | 0.033 | 10.3 | 0.17 |
| E5 | PPO + curriculum (200M) | 2 | 53 | 0.01 | 0.58 [0.55–0.60] | 0.50 | 0.90 | 0.243 | 0.252 | 191 [186–197] | 0.46 | 0.033 | 13.2 | 0.11 (−37 %) |

PPO stage 1 (E3 reward + pose ×5) vs E3 PPO, same training seeds (--seed 1, 2): threshold 53 min (both seeds, ~91M)
vs 48/59 min; pose cost at 200M 0.15 vs 0.20.

## E5 findings

1. **The pose term does not stall PPO.** Stage 1 reaches the threshold at the same time as E3 PPO on the same seeds
   (53 vs 48–59 min), while already lowering the pose cost by 25 %. Consistent with the mechanism: a state penalty has
   no 2σ² exploration part, unlike action_rate/dof_acc/energy.
2. **The pose term works for every algorithm, most for FastTD3.** Pose cost −34 % (FastSAC), −37 % (PPO), −67 %
   (FastTD3). FastTD3 also gets −23 % power (315 → 242 W) and −17 % joint-target change (0.053 → 0.044) without
   breaking learning, which reducing its exploration noise (E4b) could not do. It stays the least natural:
   2× FastSAC's pose cost, 1.3× its joint-target change, 1.2× its power, and its forward-speed tracking got worse
   (vx error 0.35 → 0.43).
3. **The robustness cost is small.** FastSAC push fall +0.03 (0.49, just above E2's range), FastTD3 −0.03 (inside
   E2's range), PPO −0.05 (curriculum switch also moved, see caveats). Push 1.5 unchanged for all.
4. **Foot tilt p95 rises for all** (10–12° → 13–15°), but the feet look the same in the videos (walk course): a tail
   effect (turns, pushes), not a visible gait change. Not a headline result.
5. **Ranking unchanged, gap to PPO smaller.** FastSAC: 15 min / 0.49 / 197 W; PPO: 53 min / 0.58 / 191 W. At ~equal
   power FastSAC falls 0.09 less often (E2: 0.17 less). The narrower gap comes mostly from PPO's later switch (or
   the pose term helping PPO); E5 cannot separate the two.

## Video observations (user, 2026-12-09) vs metrics

Videos: `results/videos/`, made with `scripts/videos_e2_e5.sh` (seed 0; PPO reward comparisons with --seed 2).
Single episodes on scripted courses, so they illustrate the metrics, they do not replace them.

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

**Cross-experiment reading (hypothesis):** arm flailing appears exactly in the low-entropy actors: FastTD3
(deterministic actor) and FastSAC with entropy target −29 (E4a), and not in PPO or FastSAC with target 0, which reach
almost the same gait. It is not the exploration-noise amplitude (E4b: less noise, little change) and the reward
alone does not remove it (E5: pose ×5 still leaves FastTD3 at 2× the pose cost). Likely mechanism: the arms matter
little for the return, so the critic's Q is nearly flat and noisy along the arm dimensions; a deterministic or
low-entropy actor follows those noisy gradients, while a high-entropy policy (and its critic, trained on widely
spread actions) averages them out. Supporting detail: RL-X FastTD3's target-policy smoothing noise is
`smoothing_epsilon` 0.001 (clip 0.5), i.e. practically off (original TD3: 0.2), so nothing smooths its critic along
these dimensions. Tests: FastTD3 with `--algorithm.smoothing_epsilon=0.2` (critic side, one flag, E2 reward), or an
arm-specific term (arm pose/action_rate) applied to all algorithms (reward side).

## Pre-registered predictions (RESEARCH_TODO, 2026-12-07) vs outcome

| Prediction | Outcome |
|---|---|
| (1) PPO stage 1 threshold ~50–70 min, no stall | ✓ 53 min |
| (2) pose cost drops for all, most for FastTD3 | ✓ −34 / −37 / −67 % |
| (3) push fall rises somewhat for all | ✗ mostly: FastSAC +0.03, FastTD3 −0.03, PPO −0.05 |
| (4) PPO + curriculum (200M) more robust than E2's 0.62 | ✓ 0.58 (two changes, see caveats) |
| (5) FastSAC below PPO in the trade-off figure | ✓ (gap 0.09 at equal power, was 0.17) |

## Caveats

- 2 seeds. FastTD3's threshold varies a lot (70–140 min).
- PPO differs from E2's PPO in two things (pose term and switch step 100M → 200M); the robustness gain cannot be
  attributed to either. A PPO-only run with the 200M switch on the E2 reward (2 seeds, ~6.5 h) separates them.
- The pose cost comes from training logs (RL-X: stochastic training episodes; Brax: eval episodes), not from h2_play;
  a pose-deviation metric in h2_play is still missing.
- Same general caveats as E2–E4 (one robot, flat terrain, no DR, Brax vs RL-X frameworks).
