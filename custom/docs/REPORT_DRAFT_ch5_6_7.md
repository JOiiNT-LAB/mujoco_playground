<!--
MAPPING report section <-> internal experiments (decided 2026-12-11). Internal IDs, run folders, figure files and
videos keep their names; only report labels and captions change.

| Report | Internal | Seeds | Results folder (report_freeze_2026-12-11_final/) |
|---|---|---|---|
| 5.1 Experiment 1: task reward (no effort terms) | E3 | 3 per alg. | eval_e3/ |
| 5.2 Experiment 2: full reward (with effort terms), default PPO | E1 (PPO only) | 2 | eval_e2/ (key "Brax PPO") |
| 5.2 Experiment 2: why PPO stalls | D2, E2 probes, E6 (action rate −0.02, PPO only, planned 2026-12-11) | 1, 1, 2 | eval_d2/, eval_e2_probes/, results/eval_e6/ (not frozen yet) |
| 5.2 Experiment 2: PPO + penalty curriculum vs off-policy | E2 | 3 per alg. | eval_e2/ |
| 5.3 FastSAC axis | E4a (entropy -29), E4c (half update ratio), E5 (pose x5) | 2, 2, 3 | eval_e4/, eval_e5/ |
| 5.3 FastTD3 axis | E4b (noise 0.1), E4d (smoothing 0.2), E5 (pose x5), E5a (pose x12.5, TD3-only reward) | 1, 2, 3, 2 | eval_e4/, eval_td3gait/, eval_e5/ |
| 5.3 PPO axis | E1 vs E2 (curriculum), E2 probes, E5 (pose x5 + switch 200M, confounded) | | eval_e2/, eval_e2_probes/, eval_e5/ |

Left out of the report (or presentation only):
- E1 off-policy runs (1 seed): same config as E2 off-policy (defaults on ppo03), superseded by E2's 3 seeds.
- ppo01 -> ppo02 -> ppo03 reward development: appendix table only; ppo01 vs ppo03 feet video for the presentation
  (Figure F2 dropped 2026-12-11).
- RL-X PPO (failed, sigma collapse): Appendix A.5 only.
- Pending / optional: RSL-RL PPO as a second PPO line (debate open); Brax PPO switch 200M on the E2 reward
  (deconfounds E5's PPO change).

Figures to (re)generate for the report: one color per algorithm in ALL figures (now PPO is blue in the learning
curves but green in the trade-off plots); trade-off arrows Exp 1 -> Exp 2 (now E2 -> E3), labels "Exp 1/Exp 2"
instead of E-ids, default PPO labelled "PPO, no curriculum" (now "PPO (E2)"); E4 trade-off plus E4d/E5a.
-->

## 5. Experiments and Results

We first compare the three algorithms on the task reward without effort terms (Experiment 1, Section 5.1), where all
algorithms run with their default settings and no intervention. We then add the effort terms of the full reward
(Experiment 2, Section 5.2), which interact with PPO's exploration, and finally vary one setting at a time for each
algorithm to explain the differences in each algorithm (Section 5.3). All results follow the comparison protocol of Section 4: deterministic policy evaluations, identical seeded episodes, 3 seeds per configuration unless stated, mean and range over seeds.

### 5.1 Experiment 1: task reward without effort terms

Setup: ppo03 without the three effort terms (action rate, joint acceleration, energy); everything else identical.
Defaults for all algorithms, no curriculum.

**[Figure F3 here]** Learning curves, Experiment 1: fall rate with training pushes vs wall-clock (left) and vs env
steps (right), 3 seeds, mean and range.
Source: `eval_e3/plots_max180min/survival_push.png` (top row only; the survival-time row is redundant).
Optional second row: vx tracking error (`tracking_nopush.png`).

**[Table T3 here]** Final policies at 3 h, Experiment 1 and Experiment 2 in one table (two blocks). Columns: time to
threshold [min] (env steps [M]), falls no push / with pushes, push 1.0 m/s, vx and yaw tracking error, power [W], jerk; best per metric in bold.

| Exp 1 | Threshold [min] (steps) | Falls no push | Falls push | Push 1.0 | vx err [m/s] | yaw err [rad/s] | Power [W] | Jerk [rad] |
|---|---|---|---|---|---|---|---|---|
| PPO | 59 (102M) | **0.00** | 0.44 [0.39–0.48] | 0.27 | **0.206** | 0.320 | **317** | **0.045** |
| FastSAC | **10 (6M)** | **0.00** | **0.16** [0.15–0.16] | 0.05 | 0.207 | **0.318** | 355 | **0.045** |
| FastTD3 | 30 (18M) | **0.00** | 0.17 [0.15–0.18] | **0.03** | 0.234 | 0.419 | 644 | 0.095 |

Bold: best value of each metric within the block (lowest for every column); ties all bold. Yaw err = rms yaw-rate
tracking error, no pushes.

Points to make (short):
- All three learn to walk without any intervention; no stall.
- Off-policy is faster in wall-clock (FastSAC 6×, FastTD3 2× faster than PPO) and per env step (by construction).
- Off-policy is much more robust to pushes (0.16–0.17 vs 0.44 fall rate).
- FastTD3 pays with about 2× power and jerk; FastSAC and PPO have the same jerk.

Optional: push sweep (`eval_e3/plots_max180min/push_sweep.png`), or merge Exp 1 and Exp 2 sweeps into one figure;
probably appendix for space.

### 5.2 Experiment 2: adding the effort terms

Setup: full ppo03 reward = Experiment 1 + action rate, joint acceleration and energy penalties (smooth, low-power
motion for hardware).

**PPO stalls.** With defaults, PPO's learning stalls at ~200M steps and reaches the threshold only at 171 min (E1).
- Mechanism (Section 3.4): the action-rate penalty charges 2σ² for the policy's own exploration; PPO shrinks σ
  (0.6 → 0.21 at the stall).
- Evidence: without effort terms σ stays ~0.53 and PPO walks by ~60M (D2); a larger entropy bonus (0.01) and an
  adaptive learning rate do not fix it (E2 probes, one line); a state penalty (pose term, E5) does not stall PPO.
- Response: a two-stage penalty curriculum (Experiment 1 reward for 100M steps, then the full reward), used for PPO
  only and listed as a mismatch in Table 7. This follows Seo et al. [seo2025learningsimtorealhumanoidlocomotion],
  who ramp up all penalty weights over training ("All penalties above are subject to a curriculum that ramp up their
  weights over the course of training"), for every algorithm including PPO; here the off-policy methods do not need
  it, so it is applied to PPO only.
- Weight: our action-rate weight (−0.1) is 5× the Playground G1 default (−0.02) and 20× Sabatini et al.'s humanoid
  value (−0.005). Its noise part, ≈ 0.1 · 29 · 2σ² ≈ 2 per step at σ = 0.6 (before tanh), exceeds the maximum
  tracking reward (1.75). [E6, running: PPO without curriculum at −0.02; result decides whether the text says "the
  stall appears at large action-rate weights".]

**[Figure F4 here]** PPO stall: fall rate (or vx error) vs wall-clock for PPO default vs PPO + curriculum, with the
off-policy curves for reference. Source: `eval_e2/plots_max180min/survival_nopush.png` or `tracking_nopush.png`
(contains both PPO lines). Optional inset or text: σ over training (D2).

**[Table T3, block 2]**

| Exp 2 | Threshold [min] (steps) | Falls no push | Falls push | Push 1.0 | vx err [m/s] | yaw err [rad/s] | Power [W] | Jerk [rad] |
|---|---|---|---|---|---|---|---|---|
| PPO, no curriculum (n = 2) | 171 (315M) | 0.03 | 0.75 | 0.82 | 0.308 | 0.229 | **144** | **0.027** |
| PPO + curriculum | 61 (103M) | 0.02 | 0.62 [0.61–0.63] | 0.58 | 0.246 | **0.212** | 197 | 0.033 |
| FastSAC | **23 (17M)** | **0.00** | **0.45** [0.44–0.46] | **0.33** | **0.234** | 0.293 | 211 | 0.033 |
| FastTD3 | 90 (57M) | 0.01 | 0.53 [0.49–0.56] | 0.42 | 0.350 | **0.212** | 315 | 0.053 |

Bold as in block 1, over all rows. Default PPO's lowest power and jerk come with the highest fall rates (it stalls);
among the three main rows, PPO + curriculum and FastSAC tie on jerk (0.033) and PPO + curriculum has the lowest power
(197 W). Decide for the report whether the bolding should skip the default-PPO row.

**Robustness vs efficiency trade-off.**

**[Figure F5 here, central figure]** Trade-off plot: fall rate with pushes vs power (left) and vs jerk (right), one
arrow per algorithm from Experiment 1 to Experiment 2. Source: `tradeoff/tradeoff.png`, to regenerate (arrow
direction, labels, colors; see header comment).

Points to make (short):
- The effort terms move every algorithm the same way: power −38 to −51 %, jerk −27 to −44 %, but push falls ×1.4–3.1
  (PPO + curriculum 0.44 → 0.62, FastSAC 0.16 → 0.45, FastTD3 0.17 → 0.53).
- The ranking is unchanged: FastSAC fastest and most robust, PPO most efficient; FastTD3 in between on robustness,
  the most costly on power and jerk.
- At similar power (PPO + curriculum 197 W, FastSAC 211 W), FastSAC falls 0.17 less often: its trade-off curve lies
  below PPO's.
- Compute: robustness vs compute is read from F3/F4 (wall-clock axis) and the threshold column; no separate figure.

### 5.3 Ablations: one algorithm at a time

Purpose: which algorithm component explains the differences of 5.1–5.2. Same reward as Experiment 2 unless noted;
one setting changed per run.

**[Table T4 here]** Compact ablation table grouped by algorithm axis (threshold, falls push, power, jerk, pose cost
where available). **[Figure F6 here]** Trade-off plot of the ablations (`tradeoff/tradeoff_e4.png`, add E4d, E5a).

FastSAC axis:
- Entropy target 0 → −29 (E4a, n = 2): push fall 0.45 → 0.53, +43 % power, +45 % jerk, arm swing like FastTD3 → the entropy
  target buys FastSAC its smoothness and efficiency.
- Half the update ratio (E4c, n = 2): same 3 h result, needs more env steps (27M vs 17M) → replay reuse buys only
  sample efficiency.
- Pose ×5 (E5): pose cost −34 %, small robustness cost.

FastTD3 axis:
- Exploration noise max 0.4 → 0.1 (E4b, n = 1): jerk −15 %, power −17 %, but it does not reach the threshold in 3 h
  (push fall 0.80) → FastTD3 needs its noise to learn.
- Target-policy smoothing 0.001 → 0.2 (E4d, n = 2): jerk −22 %, power 235 W, posture unchanged, push fall 0.53 → 0.70.
- Pose ×5 (E5): pose cost −66 %, power −23 %, jerk 0.053 → 0.045, vx error worse (0.35 → 0.43).
- TD3-specific reward, pose ×12.5 (E5a, n = 2): pose cost and power at FastSAC's level, jerk still 0.044.
- **[Figure F7 here, optional]** Photo strip FastTD3 original vs E4d vs E5a (arm swing), or video in the
  presentation only: `videos/walk_fasttd3_e2_e4d_e5a_strip.png`.

PPO axis:
- Curriculum (E1 → E2): see 5.2.
- Entropy 0.01 / adaptive KL (E2 probes, n = 1): do not fix the stall.
- Pose ×5 with switch at 200M (E5): pose cost −37 %, no stall; the switch also moved, so the smaller gap to FastSAC
  cannot be attributed (caveat).

## 6. Discussion

(minimal, to be written along the way)
- Robustness vs efficiency: no single winner; the reward chooses the operating point.
- Reward-algorithm coupling: action penalties tax on-policy exploration (2σ²), state penalties do not; reward design
  is not algorithm-neutral.
- Gait quality: low-entropy actors (FastTD3, FastSAC with entropy −29) swing the arms; link to Seo et al.'s
  algorithm-specific reward.
- Practical recommendation: [after the PPO decision].
- Limitations: seeds (3, ablations 1–2), one robot, flat terrain, no DR, sim only, defaults not tuned on H2, one PPO
  implementation working (Brax; RL-X PPO failed), single GPU (wall-clock rankings are hardware-dependent).

## 7. Conclusion and next steps

(minimal)
- Three-sentence answer to the question.
- Next: domain randomization with a model-mismatch evaluation; Isaac sim-to-sim; sim-to-real requirements (no base
  linear velocity in the observation, action delay); longer budgets.

<!--
User notes before the reordering (2026-12-11), kept verbatim for reference:

In 5.1 would word E2 as Experiment 1, just to show the learning curves, why we added a curriculum to PPO (with the stall and the comments from the action rate collapse), and reached strong PPO. Then report the results comparing the metrics we set in chapter 4.5

Then 5.2 would talk about training without effort terms, although I was thinking I could also revert with repsect to my experiments E3 and E2, adding then in E2 the strong PPO curriculum but this would mean changing this thoruhgout the figures videos and tex

5.3 on the stronger posture term is not a huge new experiment, especially because it mostly was an ablation to test for td3. So maybe I could instead of follow the actual timeline, talk about stronger posture only as an E4 ablation and comparision along a sinlge alg axis. So somewhat merging with 5.4, and talking about the FastSAC axis, the FastTD3 axis, and potentially the PPO axis (curriculum and other nuances). This could be split in subchapters ecc, but maybe the main comparisons could just be 5.1 and 5.2 (in a decided order). Also in terms of space ecc. As 5.3 ablations, for FastSAC its just the entropy one, for TD3 could be the posture vs smoothing vs original comparison

Also this would bring the tradeoff to a clean 5.1 vs 5.2 tradeoff (original E2 vs E3), and tradeoff along the single algorithms ablations (E4 tradeoffs). To remember and match to the experiments, we could save a commented connection to each chapter and the experiments, and what we kept out.
-->
