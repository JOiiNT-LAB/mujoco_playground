# E3 + E4 summary (status 2026-12-07: E3 3 seeds, E4a/E4c 2 seeds, E4b 1 seed)

Sources: `results/eval_e3/` and `results/eval_e4/` (`report_max180min.md`, `final_max180min.csv`, `snapshots_max180min.csv`),
E2 numbers from `results/eval_e2/` (setup and evaluation protocol in `SUMMARY_E2.md`, identical here).
Later experiments (E5, E5a, planned E4d) and the overview of all results: `SUMMARY_E5.md`.
Values: mean [min–max] over seeds; final policy = last checkpoint ≤ 180 min; 100 deterministic episodes per condition.
Queues: `scripts/queue_e3.sh` (2026-12-04 17:58 → 12-05 13:12; seed key 2: 12-06 20:14 → 12-07 05:57), `scripts/queue_e4.sh`
(12-05 13:13 → 19:36; E4c s0/s1 + E4a s1: 12-07 05:58 → 15:29), no errors.

## Experiments

| Exp | What changes vs E2 | Algorithms | Seeds | Status |
|---|---|---|---|---|
| E2 | – (ppo03 incl. effort terms action_rate/dof_acc/energy; PPO with and without 100M penalty curriculum) | PPO, FastSAC, FastTD3 | 3 (E1 PPO: 2) | done |
| E3 | reward without the three effort terms (`h2_ppo03_d2_nopenalty.json`), no curriculum | PPO, FastSAC, FastTD3 | 3 | done |
| E4a | FastSAC `target_entropy` −29 (E2: 0), ppo03 | FastSAC | 2 | done |
| E4b | FastTD3 `noise_std_max` 0.1 (E2: 0.4), ppo03 | FastTD3 | 1 | done |
| E4c | FastSAC `nr_policy_updates_per_step` 1 (E2: 2): critic updates per env step 8 → 4, ppo03, stopped at 186 min | FastSAC | 2 | done |

## Results at 3 h

Threshold = first checkpoint with fall rate ≤ 5 % and rms vx error ≤ 0.35 m/s (no pushes); snapshot spacing 10 min
(RL-X) / ~5.5 min (Brax). Power, joint-target change, heel: no-push condition.

| Exp | Policy | n | Threshold [min] | Steps [M] | Falls no push | Falls push | push 1.0 | push 1.5 | vx err | yaw err | Power [W] | Joint-target change | Heel p95 [m] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 | FastSAC | 3 | 23 | 17 | 0.00 | 0.45 [0.44–0.46] | 0.33 [0.30–0.36] | 0.79 | 0.234 | 0.293 | 211 [207–213] | 0.033 [0.033–0.034] | 0.11 |
| E2 | FastTD3 | 3 | 90 | 57 | 0.01 | 0.53 [0.49–0.56] | 0.42 [0.40–0.43] | 0.86 | 0.350 | 0.212 | 315 [299–325] | 0.053 [0.052–0.053] | 0.13 |
| E2 | PPO + curriculum | 3 | 61 | 103 | 0.02 | 0.62 [0.61–0.63] | 0.58 | 0.95 | 0.246 | 0.212 | 197 | 0.033 | 0.11 |
| E2 | PPO (E1) | 2 | 171 | 315 | 0.03 | 0.75 | 0.82 | 0.99 | 0.308 | 0.229 | 144 | 0.027 | 0.05 |
| E3 | FastSAC | 3 | **10** | **6** | 0.00 | **0.16** [0.15–0.16] | 0.05 | **0.19** | 0.207 | 0.318 | 355 [340–366] | 0.045 | 0.13 |
| E3 | FastTD3 | 3 | 30 | 18 | 0.00 | 0.17 [0.15–0.18] | **0.03** | 0.25 | 0.234 | 0.419 | 644 [594–684] | 0.095 | 0.15 |
| E3 | PPO | 3 | 59 ± 9 | 102 | 0.00 | 0.44 [0.39–0.48] | 0.27 | 0.75 | **0.206** | 0.320 | 317 [311–322] | 0.045 | 0.14 |
| E4a | FastSAC, target entropy −29 | 2 | 20 | 14 | 0.03 | 0.53 [0.49–0.57] | 0.42 | 0.85 | 0.241 | 0.217 | **301** [297–304] | **0.048** | 0.11 |
| E4b | FastTD3, noise max 0.1 | 1 | not reached | – | 0.11 | 0.80 | 0.79 | 1.00 | 0.504 | 0.198 | 263 | 0.045 | 0.11 |
| E4c | FastSAC, half update ratio | 2 | 25 ± 5 | 27 | 0.00 | 0.46 [0.44–0.47] | 0.27 | 0.80 | 0.240 | 0.275 | 204 [200–208] | 0.033 | 0.11 |

ppo01 (Playground default reward, 170M, for reference): push 0.51, push 1.0 0.32, 349 W, joint-target change 0.054.

## Findings

1. **The effort terms cost robustness for every algorithm, not only PPO.** Removing them lowers push fall by
   0.18–0.36 (PPO 0.62/0.75 → 0.44, FastSAC 0.45 → 0.16, FastTD3 0.53 → 0.17) and raises power 1.6–2.2× (FastTD3 to 644 W).
   The reward sets the robustness–efficiency operating point; the algorithm sets how good the trade-off is.
2. **The algorithm ranking holds under both rewards.** FastSAC is fastest (10 vs 30 vs 59 min without effort terms;
   23 vs 61–171 min with them) and the off-policy methods are much more robust than PPO in both (E3: 0.16/0.17 vs 0.44).
   FastSAC's trade-off line lies below PPO's (`results/tradeoff/tradeoff.png`): at equal power it falls 0.2–0.3 less
   often, at equal push fall it needs ~100 W less. Not strict point-wise Pareto dominance: FastSAC's points use 7–12 %
   more power than PPO's under the same reward (E3: 355 vs 317 W for 2.8× fewer push falls; E2: 211 vs 197 W, 0.45 vs 0.62).
   Two points per algorithm; the shape between them is assumed linear.
   Without effort terms FastTD3 matches FastSAC's robustness but at 1.8× the power and 2.1× the joint-target change.
3. **PPO's stall is caused by the effort terms** (confirmed with 3 new seeds): without them PPO reaches the threshold
   in 59 ± 9 min with no stall (E1 with them: 171 min).
4. **The curriculum switch at 100M came too early for robustness.** Without effort terms PPO's push fall keeps falling
   after 100M (0.60/0.58 at ~100M → 0.42 at 325M); after the switch to the effort terms it only went 0.67 → 0.62.
   E3 PPO at ~100M matches E2 curriculum stage 1 at 100M (push 0.58–0.60 vs 0.64–0.70, same seeds): reproducible.
5. **E4a: FastSAC's speed does not come from its noise level; its efficiency and smoothness do, and some robustness.**
   With ~2.7× less exploration noise (σ ≈ 0.24 → 0.09), 2 seeds: threshold 20 min (E2 20–30), push fall 0.53
   [0.49–0.57] (E2 0.44–0.46; both seeds above E2's range), power 301 W (E2 207–213, +43 %) and joint-target change
   0.048 (E2 0.033, +45 %), far outside E2's seed range. Consistent with replay + critic explaining the speed, and with
   the maximum-entropy objective (Seo et al.'s target 0) acting as a smoothness/efficiency (and mild robustness) regularizer.
6. **E4b: FastTD3's jerk is mostly not its exploration noise, and FastTD3 needs that noise to learn.** With 4× less
   noise the joint-target change drops only 0.053 → 0.045 (still 35 % above FastSAC) and power 315 → 263 W, but the
   policy does not reach the threshold in 3 h (vx err 0.50, push fall 0.80). The remaining jerk points to the
   deterministic-actor setup / network and buffer differences. One seed.
7. **E4c: halving FastSAC's update ratio changes nothing at a fixed 3 h budget, but costs sample efficiency.**
   With half the policy and critic updates per env step, FastSAC collects 1.4× more env steps per second (19.2k vs
   13.4k; ~207M vs ~144M at 180 min) and needs 1.6× more env steps to reach the threshold (27M vs 17M), but the
   wall-clock time is the same (25 vs 23 min) and the final policy is indistinguishable from E2 (push 0.46, 204 W,
   joint-target change 0.033, all within E2's range). So per env step the high replay reuse matters, per wall-clock
   on one GPU it is a wash: gradient steps and env steps trade 1:1. The update ratio does not explain FastSAC's
   robustness advantage over PPO at equal wall-clock (E4c still reuses each sample ~32×, PPO a few times).

## Pre-registered predictions (RESEARCH_TODO, 2026-12-04) vs outcome

| Prediction | Outcome |
|---|---|
| E3 PPO no stall, threshold ~40–60 min | ✓ 59 ± 9 min (3 seeds) |
| E3 PPO push fall ≤ ~0.55 | ✓ 0.44 (better than ppo01's 0.51) |
| E3 PPO power ≥ 250 W, joint-target change ~0.05 | ✓ 317 W, 0.045 |
| E3 off-policy: similar speed, more power/jerk, push similar | speed: faster (✗ in a good way); power/jerk ✓; push ✗ — much better (0.16 vs 0.45–0.53) |
| E4a: within E2 range if replay/critic explain FastSAC | speed ✓, push slightly worse (0.53 vs 0.44–0.46, 2 seeds); unexpected: much worse efficiency |
| E4b: jerk/power towards FastSAC if noise explains FastTD3 | partly: jerk −15 %, power −17 %, still far from FastSAC; learning breaks |
| E4c: per env step slower (> ~17M) and push fall above E2's range if reuse drives FastSAC | per env step slower ✓ (27M); push fall within range ✗ (0.46) → reuse buys sample efficiency, not the 3 h result |

## Caveats

- E3 has 3 seeds, E4a/E4c 2, E4b 1. Seed spreads are small for most metrics (see ranges), effects above are large
  relative to them; E4a's push-fall effect is small (+0.08) but both seeds lie outside E2's range.
- Same caveats as E2 (one robot, flat terrain, no DR, Brax vs RL-X, off-policy without n-step/action bounds,
  FastTD3 buffer 2048 per env).
- Follow-ups: E5 (pose ×5, all algorithms) and E5a (FastTD3, pose ×12.5) are done, see `SUMMARY_E5.md`; E4d (FastTD3
  target smoothing 0.2) is planned.
