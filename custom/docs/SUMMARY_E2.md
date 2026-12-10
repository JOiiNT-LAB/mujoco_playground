# E2 summary: FastSAC vs FastTD3 vs Brax PPO on H2 (ppo03 reward, 3 h budget)

Status 2026-12-04: E2 complete (claim status in section 5 updated 2026-12-10 with E3-E5). Source of all numbers:
`results/eval_e2/report_max180min.md` / `final_max180min.csv` / `snapshots_max180min.csv`, unless marked otherwise.
Regenerate the report and figures with `python eval_compare.py report --runs configs/eval_e2.json --max_minutes 180`.
Queue: `scripts/queue_night_e2.sh` (PPO curriculum seeds 2-3; seed key 0 = D2, `scripts/d2_brax_curriculum.sh`).
Copy of this file (2026-12-10) also in `results/eval_e2/SUMMARY_E2.md`; this one in `docs/` is kept up to date.

## 1. Setup (same for all algorithms)

- Env `H2JoystickFlatTerrain` (MuJoCo Playground, MJX), 29 actuated joints, 50 Hz, episodes ≤ 20 s.
- Reward ppo03 (`configs/h2_ppo03_fast.json`): Playground defaults + feet_orientation −1, feet_distance −10,
  stance_ratio 0.55, max_foot_height 0.15, noise/effort penalties action_rate −0.1, dof_acc −1e-6, energy −5e-4.
- Training perturbations: pushes 0.1–2.0 m/s every 5–10 s, observation noise, random start. No domain randomization.
- Asymmetric actor-critic for all (actor: `state`, critic: `privileged_state`), observation normalization, γ 0.97,
  same action interface (gain 1). Actor 512-256-128 for all.
- Budget: 3 h wall-clock on the same GPU, one job at a time; final policy = last checkpoint ≤ 180 min.
- Evaluation: deterministic h2_play (mean action), the same seeded episodes for every policy, 50 episodes per
  snapshot, 100 per final condition.

| | FastSAC (RL-X) | FastTD3 (RL-X) | Brax PPO (Playground) |
|---|---|---|---|
| Envs | 1024 | 1024 | 8192 × 20-step rollouts |
| Updates | 2 policy × 4 critic per step, batch 8192 | 2 critic per step, batch 32768 | 32 minibatches × 4 epochs |
| Reuse per transition | ~64× | ~64× | ~4× |
| Critic | 2 × 768-384-192 LayerNorm+SiLU, 101 atoms, no clipped double Q | 2 × 1024-512-256 ReLU, 101 atoms, clipped double Q | V 512-256-128 swish |
| Exploration | learned σ, auto-α, target entropy 0 | fixed per-env σ ~ U[0.001, 0.4] | learned σ, entropy bonus 0.005 |
| Throughput | 13.5k steps/s | 10.7k steps/s | 30k steps/s |
| Seeds | 3 | 3 | curriculum 3, no curriculum 2 |

PPO variants:
- **Brax PPO (E1, no curriculum):** ppo03 from step 0.
- **Brax PPO + curriculum:** 100M steps without action_rate/dof_acc/energy, then full ppo03 resumed. This is
  PPO-only help, so it favors PPO.

## 2. Learning speed

Threshold: fall rate ≤ 5% and rms vx error ≤ 0.35 m/s (no pushes), first snapshot that meets it.

| | Minutes (per seed) | Env steps |
|---|---|---|
| FastSAC | **23 ± 5** (20 / 20 / 30) | **17M** |
| Brax PPO + curriculum | 61 ± 14 (57 / 46 / 79) | 103M |
| FastTD3 | 90 ± 22 (60 / 100 / 110); survival only: 30–40 | 57M |
| Brax PPO (E1) | 171 ± 2 | 315M |

- FastTD3's spread comes from its vx error hovering around the 0.35 limit (0.33–0.40); its survival-only times are
  tight.
- FastSAC's "20 / 20 / 30" is mostly the 10-min snapshot resolution.

## 3. Final policies at 3 h (mean over seeds)

| | Falls, no push | Falls, training pushes | Falls, noisy obs | vx err | yaw err | Power | Joint-target change per step | Heel p95 | Foot tilt p95 |
|---|---|---|---|---|---|---|---|---|---|
| FastSAC | **0.00** | **0.45** | **0.00** | **0.234** | 0.293 | 211 W | 0.033 | 0.11 m | 12° |
| FastTD3 | 0.01 | 0.53 | 0.03 | 0.350 | **0.212** | 315 W | 0.053 | 0.13 m | 10° |
| Brax PPO + curriculum | 0.02 | 0.62 | 0.06 | 0.246 | **0.212** | 197 W | 0.033 | 0.11 m | 10° |
| Brax PPO (E1) | 0.03 | 0.75 | 0.13 | 0.308 | 0.229 | **144 W** | **0.027** | 0.05 m | 7° |

Push sweep (fall rate, fixed push speed every 5–10 s, 100 episodes):

| | 0.5 m/s | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| FastSAC | **0.02** | **0.33** | **0.79** | **0.96** |
| FastTD3 | 0.07 | 0.42 | 0.86 | 0.98 |
| Brax PPO + curriculum | 0.10 | 0.58 | 0.95 | 1.00 |
| Brax PPO (E1) | 0.28 | 0.82 | 0.99 | 1.00 |

The robustness ranking FastSAC > FastTD3 > PPO + curriculum > PPO (E1) holds in every condition.

## 4. Additional checks (2026-12-04; ad-hoc h2_play runs, files not kept, reproducible with h2_play)

**E1 PPO uncut (600M, 5.5 h; `results/eval_ppo03`).** No pushes: vx err 0.233, 201 W, heel 0.113 m. Push fall
0.69, at 1.0 m/s 0.65.
- It converges to the curriculum gait, but the push gap stays: **the curriculum buys speed only.**

**ppo01 reference.** Brax PPO, Playground default reward (no effort terms, no feet_orientation/feet_distance,
stance_ratio 0, forward commands ≤ 1.0 m/s), 170M; same evaluation and same training pushes.

| | Push | 0.5 | 1.0 | 1.5 | Power | Joint-target change | Heel p95 | Tilt p95 |
|---|---|---|---|---|---|---|---|---|
| ppo01 | 0.51 | 0.12 | 0.32 | 0.72 | 349 W | 0.054 | 0.17 m | 21° |

- Robust (close to FastSAC), but jerky, high power and tilted feet: FastTD3-like.
- It differs from ppo03 in several reward and command settings, so it is an observation, not an ablation.

**Exploration noise during training** (TensorBoard):
- PPO, ppo03: σ 0.6 at start, 0.21 at the stall, 0.28–0.29 at the end. ppo01: 0.56 at the end.
- FastSAC: entropy at its target (0) from 0.6M steps until the end, α 0.001–0.0014. Equivalent σ ≈ 0.25–0.3,
  a rough tanh-Gaussian estimate.
- FastTD3: σ fixed per env, ~U[0.001, 0.4].
- So at convergence FastSAC does not explore more than PPO. The difference is early on: no collapse.

**Curriculum stage 1 (no effort terms) at 100M:** push fall 0.64–0.74, 258 W, heel 0.075 m. Not yet robust when
the switch happens.

**Walk course (`configs/courses/walk.json`), stop after walking backwards (command change at 29 s):**

| Start state | ppo01 | PPO (E1, 600M) | PPO + curriculum | FastSAC | FastTD3 |
|---|---|---|---|---|---|
| 1 | — | falls 31.0 s | falls 30.3 s | — | — |
| 3 | — | — | falls 30.2 s | — | — |
| 4 | — | falls 30.6 s | falls 30.4 s | — | — |
| 5 | — | falls 30.5 s | falls 30.2 s | — | — |

(— = no fall.) A qualitative failure case of both ppo03 PPO policies. A possible factor: ppo03 freezes the gait
clock at zero command, which the off-policy methods (same setting) handle.

## 5. Interpretation: status of each claim

| Claim | Status (2026-12-04) | Evidence / test | Update after E3-E5 |
|---|---|---|---|
| PPO's E1 stall is σ collapse under the noise penalties (E[(Δa)²] gains 2σ² per joint) | supported | D2 (no penalties: σ ~0.53, walks by ~60M); probes entropy 0.01 / adaptive KL do not fix it | confirmed: E3 PPO no stall, 3 seeds; pose term (state penalty) no stall (E5) |
| The curriculum only changes PPO's speed, not its final gait | supported | E1 at 600M ≈ curriculum at 3 h | – |
| FastSAC gets PPO's smoothness and efficiency plus robustness: the only method not on the robustness–efficiency trade-off | supported (same reward) | Section 3 | reworded: FastSAC's trade-off line lies below PPO's, not point-wise Pareto (+7-12 % power; SUMMARY_E3_E4 finding 2) |
| The reward trades PPO's robustness for efficiency | suggestive (confounded) | ppo01; to test in E3 (same reward without effort terms, all algorithms) | broadened: the effort terms cost robustness for every algorithm (E3) |
| FastSAC is robust because it keeps more noise | **not supported at convergence** (final entropy ≈ PPO's) | to test: FastSAC with target entropy −29 | E4a: speed unchanged, push slightly worse (0.53), power/jerk much worse: entropy buys smoothness/efficiency |
| FastSAC is robust because replay reuses rare push-recovery transitions ~64× | hypothesis | consistent with equal final noise; indirect test via the above | E4c: half reuse, same 3 h result → reuse buys sample efficiency only |
| FastTD3 is jerky because of its fixed, wide exploration noise | hypothesis | to test: FastTD3 noise_std_max 0.1; implementation factors (small buffer, unclipped stored actions) also possible | mostly not (E4b: jerk −15 %, learning breaks); pose ×5/×12.5 leave jerk at 0.044; E4d (target smoothing) pending |
| PPO + curriculum is less robust because stage 1 ended before push robustness emerged | hypothesis | stage 1 at 100M: push 0.67 vs ppo01 at 170M: 0.51; test: ppo01 snapshots over training (CPU only) | supported by E3 (push keeps improving after 100M); E5 (switch 200M) 0.58, confounded with pose |

## 6. Caveats for the write-up

- One robot, one reward, flat terrain, no domain randomization, 2–3 seeds.
- PPO is from a different codebase (Brax) and gets a PPO-only curriculum.
- The off-policy runs lack paper features: n-step returns, timeout bootstrapping (RL-X bootstraps from the reset
  observation), action bounds, curriculum. Their lead is therefore conservative.
- FastTD3: buffer 2048 per env (default 10240), RL-X default noise range.
- Training-curve sources differ: Brax stochastic eval episodes vs RL-X training episodes with noise. Headline
  claims use deterministic h2_play evaluations.

## 7. Figures and videos

- `plots_max180min/training_curves.{png,pdf}`: tracking reward per step + episode length (main training figure).
- `plots_max180min/training_return.{png,pdf}`: return; curriculum shown from the switch only (appendix).
- `plots_max180min/{survival,tracking}_{nopush,push}.{png,pdf}`: deterministic snapshot evaluations.
- `plots_max180min/push_sweep.{png,pdf}`.
- Videos (`results/videos/`, h2_video.py): median seed by push fall rate, checkpoint = last ≤ 180 min:
  FastSAC s0 `t0180min_0146M`, FastTD3 s0 `t0180min_0116M`, PPO + curriculum s2 `stage2_step000220200960`;
  reward comparison ppo01 vs E1 final (`--names` with `;`).
