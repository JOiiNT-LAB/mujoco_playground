# H2 locomotion: PPO vs FastTD3 vs FastSAC — research TODO

Goal: a fair comparison of on-policy (PPO) and off-policy (FastTD3, FastSAC) training for the
Unitree H2 in MuJoCo Playground (MJX), as a research result and as a sim-to-real baseline.
Reference: Seo et al., "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes" (arXiv 2512.01996),
code in Holosoma (github.com/amazon-far/holosoma). Standard SAC and TD3 are out of scope.

Rules for every experiment
- Reward is frozen at **ppo03** (`configs/h2_ppo03_fast.json`). A reward change means a new config
  file (ppo04, ...) and retraining **all** algorithms on it; never compare across reward versions.
- Change one thing at a time. Everything that is not the variable under test stays identical
  (env config, action interface, observation normalization, nr of steps or wall-clock budget, seeds).
- Compare with deterministic `h2_play.py` evaluation (same `--seed`, 100 episodes), not with training
  returns (those include exploration noise and differ per algorithm).
- Copy every checkpoint you evaluate (RL-X overwrites `latest.model`) together with `config.json`.

---

## 0. Status (update as you go)

| Run | Algorithm | Reward | Steps | State | Notes |
|---|---|---|---|---|---|
| ppo01 | Brax PPO | ppo01 (defaults) | ~200M | done | |
| ppo02_gait | Brax PPO | ppo02 | ~400M | done | reference gait, calm arms |
| rlx ppo (old) | RL-X PPO | ppo01 | 400M | done | no obs normalization |
| fasttd3_ppo02 | RL-X FastTD3 | ppo02 | | done | |
| fasttd3_ppo03 | RL-X FastTD3 | ppo03 | 400M | done 2026-12-01 22:13 (10.2 h) | RL-X defaults: noise 0.001-0.4, wd 0.1, batch 32768; ep length >=580 at 74M / 112 min |
| ppo_ppo03_s0 | RL-X PPO + obs norm | ppo03 | 400M | done 2026-12-02 01:11 (2.9 h) | **failed**: 80% falls without pushes; sigma collapsed to 0.13, approx KL 1-20, clip fraction 0.7-0.8, ep length 125 |
| fastsac_ppo03_s0 | RL-X FastSAC, gain 1 | ppo03 | 400M | done 2026-12-02 (8.1 h, 13.7k steps/s) | threshold (falls <=5%, vx err <=0.35, no push) at 14M / **20 min** |
| ppo03_fast (H2JoystickFlatTerrain-20261202-105525) | Brax PPO, train-jax-ppo --seed 1 (default) | ppo03 | 609M | done 2026-12-02 (5.5 h, 31k steps/s) | threshold at 310M / 169 min; final: best yaw tracking, lowest power/CoT, most falls under pushes (71% vs 46%) |
| fasttd3_ppo03_s0 | RL-X FastTD3 rerun with snapshots | ppo03 | 400M | done 2026-12-03 04:11 (10.2 h, 10.9k steps/s) | threshold at 37M / 60 min; replaces fasttd3_ppo03 in E1 |
| ppo03_fast_s2 (H2JoystickFlatTerrain-20261203-042307) | Brax PPO, --seed 2 | ppo03 | 609M | done 2026-12-03 09:49 (5.4 h) | threshold at ~320M / ~173 min; Brax seeds agree closely (171 ± 2 min) |

FastTD3 ppo03 @100M (20 ep): no pushes 0% falls, 314 W, tilt 11.7 deg; pushes up to 1.5 m/s 45% falls,
up to 2.0 m/s 60% (same as ppo02). @150M: arms swing 36/32 deg peak-to-peak at stride frequency
(ppo02: 9/7 deg), arm joint speed 1.80 vs 0.41 rad/s, arms fidget 4x more when standing.


RL-X PPO ppo03 failure (2026-12-02), likely causes, not yet separated:
- New noise penalties in ppo03 (action_rate -0.1, dof_acc, energy; all 0 in the env defaults the old
  RL-X PPO run used) charge PPO for its own Gaussian exploration noise (action_rate -0.99/step at 10M vs
  FastTD3 -0.35). With entropy_coef 0 PPO shrinks sigma (1.0 -> 0.13 by 50M; old run kept 0.42).
- Small sigma + constant lr 3e-4, 4 epochs x 32 minibatches, no KL control -> approx KL 1-20 (old run ~0.1),
  most samples clipped, collapses (dips at ~147M and ~320M).
- Observation normalization is NOT the main cause: the no-norm ablation (ppo_ppo03_nonorm_s0) collapses the
  same way (sigma 0.87 -> 0.14 by 75M, ep length ~56); normalization only adds larger KL spikes (up to 47).
- Main suspect: RL-X PPO's action distribution (state-independent sigma, init 1.0, unbounded Gaussian clipped by
  the env, entropy 0) vs Brax (tanh-squashed, state-dependent sigma = softplus + 0.001, entropy 0.005), which
  learned fine on ppo02 with the same noise penalties. Test: RL-X PPO with entropy_coef 0.005, then a tanh-normal
  option; compare with Brax PPO on ppo03 (queued).
Next: ablation without normalization (100M), Brax PPO on ppo03 as tuned-PPO reference, then PPO fixes
(KL-adaptive lr as in rsl_rl desired_kl 0.01, entropy 0.005 or sigma floor, lower initial std).
---

## 1. Fairness between algorithms (do before the next PPO/FastSAC runs)

### 1.1 Action interface (same for all)
Env: `target_j = default_j + s_j * clip(a_j, -1, 1)`, `s_j = 0.25 * effort_j / kp_j` (0.12-0.45 rad).

| Algorithm | Action it sends | Inside [-1, 1]? |
|---|---|---|
| Brax PPO | tanh-squashed Gaussian | yes |
| RL-X PPO | unbounded Gaussian, adapter clips | samples clipped; log-prob uses unclipped |
| RL-X FastTD3 | tanh + Gaussian noise (sigma up to 0.4), adapter clips | stored action unclipped (up to ~±2) |
| RL-X FastSAC (now) | tanh * gain_j, gain_j = max\|limit - default\| / 0.25 = 1.4-12.1 | clip cuts at \|tanh\| > ~0.12: broken |

Cause: the H2 adapter declares `BoxSpace(joint limits, center=default, scale=0.25)` (copied from RL-X's
G1 adapter, which has the same clip), while the env uses per-joint `s_j`. Only SAC/FastSAC read it.

- [x] **Option A (main comparison):** adapter declares low = -1, high = 1, center 0, scale 1 → FastSAC gain = 1 (2026-12-01).
      PPO/FastTD3 unaffected (they ignore the declaration). File:
      `RL-X/rl_x/environments/mujoco_playground/h2_joystick_flat_terrain/mjx/wrappers.py`.
- [ ] Verify: FastSAC deterministic action saturation (fraction of \|a\| > 0.99) is low after a short run.
- [ ] FastTD3: clip `action + noise` to [-1, 1] **before** storing it in the replay buffer
      (`fasttd3/flax_full_jit/fasttd3.py` ~line 201), so the critic never sees actions the env ignores.
      Changes FastTD3 behaviour → only for new runs, note it in the run name.
- [ ] (Later, section 3.2) Option B = paper's joint-limit bounds, as an ablation for all algorithms.

### 1.2 Observation normalization
Brax PPO, FastTD3, FastSAC normalize observations (running mean/std); RL-X PPO does not.
- [x] Add `enable_observation_normalization` to RL-X PPO (`ppo/flax_full_jit/ppo.py`, `default_config.py`),
      same running mean/std as FastTD3, saved in the model, default off so old models load (2026-12-01).
      `train_h2_ppo.sh` turns it on (`OBS_NORM=True`).
- [x] h2_play: apply the saved PPO normalizer stats.

### 1.3 Exploration settings (per algorithm, cannot be "matched", only set sensibly)
- PPO: learned state-independent std; entropy 0 (RL-X) vs 0.005 (Brax). Keep RL-X at 0, note it.
- FastTD3: fixed per-env sigma ~ U[min, max]. RL-X default 0.001-0.4; paper 0.01-0.05.
  Units matter: the paper's sigma is on the tanh output, which their joint-limit gain (H2: 1.8-8.8, median 6.3,
  with the per-joint scale) stretches. In our [-1, 1] interface the paper's 0.01-0.05 corresponds to roughly
  0.02-0.44 (median 0.06-0.32), i.e. close to the RL-X default, not to 0.01-0.05.
- FastSAC: the entropy (and target entropy 0) is measured after the gain, so target 0 gives about the same
  exploration in joint radians (sigma ~0.24 in env action units) with gain 1 or with the paper's gain.
- FastSAC: learned std (max 1 pre-tanh), alpha auto-tuned, alpha_init 0.001, target entropy 0 (= paper).
- [ ] Decide FastTD3 recipe for the main table: RL-X default (current run) or paper (section 3.1).
      Paper recipe (wd 0.001, beta2 0.95, batch 8192) is the fairer counterpart to FastSAC; for the noise use
      the [-1, 1]-equivalent of the paper's values (see above), not 0.01-0.05 literally.

### 1.4 Seeds, snapshots, evaluation
- [x] `SEED` variable in the PPO and FastSAC scripts (`--environment.seed`, run name suffix `_s<seed>`);
      RL-X seeds network init, env resets and sampling from it. [x] FastTD3 script (2026-12-02).
- [x] `TOTAL_TIMESTEPS` overridable in `train_h2_ppo.sh` (default still 200M).
- [x] Snapshot loop `scripts/snapshot_models.sh`: every SNAPSHOT_MIN min → `<run>/snapshots/t<min>min_<steps>M.model`
      (name carries both wall-clock and env steps). [x] FastTD3 script (2026-12-02).
- [x] h2_play: FastSAC branch (tanh(mean), gain 1, observation normalizer).
- [x] Eval script `eval_compare.py` (2026-12-02): snapshots / final / report modes, per algorithm and seed,
      mean ± std over seeds, CSV + plots + report.md (commands.md section 8).
- [ ] Gait metrics in h2_play (arm swing, torso yaw/roll, step length/cadence, symmetry, start-up time);
      eval_compare.py picks them up once added to h2_play's summary and its METRICS list.

---

## 2. Main experiment E1 (ppo03, flat, no DR)

- [ ] PPO, FastTD3, FastSAC × 3 seeds (5 if time), same GPU, nothing else running.
- [ ] Budget: same wall-clock (e.g. 3 h) **and** report env steps; snapshots at 5/10/15/30/60/120/180 min.
- [ ] Two plots: metric vs wall-clock, metric vs env steps (sample efficiency). Mean ± std over seeds.
- [ ] Main metric as in the paper: linear-velocity tracking (deterministic eval), plus falls under pushes,
      power/CoT, smoothness, gait qualitative (videos).
- [ ] Report steps/s and update-to-data ratio for each algorithm.

Current evidence (single seed, mixed rewards, noisy training curves; not conclusive):
FastTD3 reached 90% of its return gain at ~75M steps / 1.9 h; RL-X PPO at ~324M / 2.4 h.
→ ~4x more sample-efficient, but PPO runs ~3.5x more steps/s in MJX, so wall-clock is close.

---

## 2a. E1 training conditions (reference for the report; update if anything changes)

Same for all three algorithms:
- Env `H2JoystickFlatTerrain` (MuJoCo Playground, MJX), built from the same config (`configs/h2_ppo03_fast.json` over the
  env defaults) and wrapped by the same Brax `wrap_for_brax_training` (episode limit + auto-reset) for Brax and RL-X.
- Control 50 Hz (dt 0.02 s), episodes up to 1000 steps (20 s); termination on torso past horizontal, feet touching,
  foot hitting the other shin.
- Reward ppo03 = env defaults + feet_orientation -1.0, feet_distance -10 (min 0.16 m), stance_ratio 0.55,
  max_foot_height 0.15, and the noise penalties action_rate -0.1, dof_acc -1e-6, energy -0.0005 (0 in the defaults).
  Reward per step = sum of terms x dt. No curriculum (all terms active from step 0).
- Commands: vx [-1.0, 1.5], vy [-0.5, 0.5], yaw [-1, 1], resampled every 10 s (some zero commands);
  gait clock 1.0-1.5 Hz, frozen at zero command.
- Perturbations: pushes 0.1-2.0 m/s every 5-10 s, observation noise (env default scales), random start state.
  No domain randomization.
- Observations (asymmetric actor-critic for all three):
  - actor `state` (103): noisy pelvis linear velocity (3), noisy gyro (3), noisy gravity (3), command (3),
    joint positions - default (29), joint velocities (29), last action (29), gait phase cos/sin (4).
  - critic `privileged_state`: `state` + noise-free gyro, accelerometer, gravity, pelvis linear velocity, global angular
    velocity, joint positions and velocities, root height, actuator forces (29), foot contacts (2), foot velocities (6),
    feet air time (2).
- Actions: 29 joints, a in [-1, 1] -> PD target default + a * s_j (s_j = 0.25 effort/kp, 0.12-0.45 rad).
- Discount 0.97. Actor network 512-256-128 for all.
- Hardware: one RTX 5070, one training at a time; wall-clock from launch, including compilation.

| | Brax PPO | FastSAC (RL-X) | FastTD3 (RL-X) |
|---|---|---|---|
| Config source | Playground H2 config (`locomotion_params`), only steps/evals changed | RL-X defaults (Seo et al.) + script | RL-X defaults (Seo et al.) + script |
| Parallel envs | 8192 | 1024 | 1024 |
| Data per update | 8192 x 20 rollout, 32 minibatches x 4 epochs | replay 2.1M (2048/env), batch 8192 | replay 2.1M (2048/env; default 10240 did not fit), batch 32768 |
| Gradient steps per 1024 new transitions | ~0.8 | 8 critic, 2 actor | 2 critic, 1 actor |
| Reuse per transition | ~4 | ~64 | ~64 |
| Critic | MLP 512-256-128 | C51 (101 atoms, [-20, 20]) 768-384-192, LayerNorm, no clipped double-Q | C51 (101 atoms, [-10, 10]) 1024-512-256, clipped double-Q |
| Optimizer | Adam lr 3e-4 fixed, grad clip 1.0, clip 0.2, GAE lambda 0.95, entropy 0.005 | lr 3e-4, wd 0.001, beta2 0.95, tau 0.125, alpha_0 0.001 (auto), target entropy 0 | lr 3e-4, wd 0.1, tau 0.1 |
| Exploration | tanh-normal, sigma = softplus(.) + 0.001 (state-dependent) | tanh-normal, log sigma in [-5, 0] | Gaussian noise, sigma ~ U(0.001, 0.4) per env, redrawn at episode end |
| Obs normalization | yes | yes | yes |
| Training seed (run) | --seed 1 (ppo03_fast), --seed 2 (ppo03_fast_s2) | 0 | 0 |
| Budget / speed | 609M, 31k steps/s | 400M, 13.7k steps/s | 400M, 10.9k steps/s |
| Snapshots | Brax checkpoints every ~10M steps | every 10 min | every 10 min |

Evaluation: h2_play/eval_compare.py, deterministic actions, identical seeded episodes (eval seed 0), 50 episodes per
snapshot (nopush, push), 100 per final condition (nopush, push, noisy, noisy_push, push sweep 0.5-2.5 m/s).

---

## 2b. E1 interpretation: diagnostics before claiming anything (added 2026-12-03)
Known asymmetries (state in the write-up):
- Tuning provenance: Brax PPO = Playground H2 config (fixed lr 3e-4, 32 minibatches x 4 epochs, entropy 0.005, no KL-adaptive lr);
  FastSAC/FastTD3 = RL-X defaults from Seo et al. (tuned on G1/T1). Nobody tuned on ppo03 or H2+ppo03.
- ppo03 noise penalties (action_rate, dof_acc, energy) are active from step 0 (the paper ramps penalties with a curriculum).
  PPO's objective includes the expected cost of its own sampling noise (E[(a_t - a_t-1)^2] grows with sigma^2), TD3's actor does not.
- Timeouts: RL-X off-policy bootstraps truncated transitions from the post-reset observation (wrapper stores env_state.obs,
  already reset by Brax's auto-reset); Brax PPO masks truncated steps. ~0.1% of transitions; Sabatini/Li/Hutter 2026 (Sec 3.4)
  report it matters for SAC -> if anything it handicaps the off-policy methods.
- FastTD3: buffer 2048/env (default 10240, GPU memory); noisy actions stored unclipped while the env clips them.
- Sample reuse per new transition: off-policy ~64 (8 x 8192 or 2 x 32768 per 1024 transitions) vs PPO 4 (4 epochs).
Diagnostics (cheap first):
- [ ] D1 Deterministic per-term ppo03 reward of the final policies on identical episodes (MJX rollout): does FastTD3's
      arm-swinging gait score >= PPO (reward underspecification) or < PPO (worse optimum)?
- [ ] D2 Brax PPO with a penalty curriculum or without the noise penalties for the first ~100M steps: does the 200M-step
      plateau disappear? (Is the speed gap reward-design-dependent?)
      RUNNING 2026-12-03 (scripts/d2_brax_curriculum.sh, seed 1 = E1 Brax s0): stage 1 = ppo03 without action_rate,
      dof_acc, energy for 100M; stage 2 = full ppo03 resumed from it for 500M (logs/ppo03_d2_stage{1,2}_*).
      Interim (Brax eval, stochastic): stage 1 len 260 @ 56M, 486 @ 100M / 55 min, vs E1 len 74 @ 103M, 139 @ 206M,
      413 @ 310M -> the stall disappears without the noise penalties. Stage 2 @ +31M: len ~500, rew 3.7 (E1: 3.98 @ 310M).
      The three terms were removed together: the stall cannot yet be attributed to one term. Raw per-term sums at the
      switch: action_rate -563, energy -138, dof_acc -133 (action_rate dominates).
      TODO: final verdict when stage 2 ends; eval_compare snapshots/final with step+time offsets.
- [ ] D3 Small PPO sweep with equal budget (rsl_rl-like: lr 1e-3 KL-adaptive / fewer minibatches, entropy 0.01): gap after tuning.
- [ ] D4 FastTD3 with the paper noise (sigma 0.06-0.3 in our units) and clipped stored actions: arm swing / power vs robustness.
- [ ] Seeds: >= 3 per algorithm, report IQM / bootstrap CIs (rliable).

---

## 3. Paper alignment and ablations (ppo03 reward unless stated)

### 3.1 Hyperparameter recipe
- [ ] FastTD3 "15-min paper" recipe: weight decay 0.001, beta2 0.95, batch 8192, gamma 0.97, noise equivalent to
      the paper's 0.01-0.05 on joint-limit bounds (see 1.3) (current RL-X defaults follow the original FastTD3 paper).
- [ ] Check whether lower FastTD3 noise also removes the arm swing.
- FastSAC RL-X defaults already = paper (alpha_init 0.001, target entropy 0, log_std_max 0,
  no clipped double-Q, C51 101 atoms, LayerNorm, wd 0.001, beta2 0.95, batch 8192, obs norm).

### 3.2 Action bounds (Option B, the paper's setup)
Paper/Holosoma: FastSAC/FastTD3 tanh bound per joint = max|limit - default| / s_j (Holosoma
`fast_sac_agent.py`), bias 0, so tanh = ±1 reaches the joint limits; PPO uses its standard Gaussian
(paper does not describe PPO's bounds). Footnote: off-policy also trains with unbounded actions.
- [ ] Adapter: per-joint `s_j` as scale, clip at the joint-limit bound instead of ±1 (or none).
- [ ] Run FastSAC (and FastTD3 with the same gain) with Option B vs Option A.
- [ ] Note `last_act` in the observation then reaches ~±9 → obs normalization mandatory for PPO.

### 3.3 Robustness / harder settings (the paper's PPO-fails cases)
- [ ] E2 Push-Strong: `"push_config.interval_range": [1.0, 3.0]` (new config `h2_ppo03_pushstrong.json`).
- [ ] E3 Domain randomization on (`--environment.use_domain_randomization=True`): friction, mass, CoM, PD gains.
- [ ] Action delay (needs env support).
- [ ] Rough terrain (H2 rough-terrain env needed).
- [ ] 20% zero commands (paper); check current standing-command fraction.
- [ ] Other robot: G1 (RL-X G1 adapter has the same action-space clip → apply Option A there too).

### 3.4 Remaining differences vs the paper (state them in the write-up)
- Simulator: MJX (cheap samples, PPO 38k steps/s) vs IsaacLab/MJWarp.
- GPU: RTX 5070 vs RTX 4090; fewer envs, smaller buffer.
- Reward: ~25 terms, no penalty curriculum, no symmetry augmentation vs < 10 terms + curriculum + symmetry.
- Metric: paper reports training curves of tracking reward; seeds and env counts not stated.

---

## 4. Reward follow-up (only after E1; retrain all algorithms)
- [ ] ppo04: stronger arm pose / arm action-rate term (arms currently weight 1.0 in pose cost, scale -0.2).
- [ ] Same config file for PPO, FastTD3, FastSAC; compare gaits, not just returns.
- [ ] Research note: same reward gives different gaits per algorithm (FastTD3 exploits cheap DoFs).

---

## 5. Sim-to-sim and sim-to-real
- [ ] Sim-to-sim MuJoCo (CPU, h2_play) ✔ already the evaluation path.
- [ ] Isaac (Lab/Sim) sim-to-sim: USD + actuator model, joint order, exact 103-dim observation
      (phase freeze, normalizer stats), 50 Hz control/decimation, ONNX export. Estimate 3-5 days + ~1 week debug.
- [ ] Sim-to-real prerequisites: remove/estimate base linear velocity from the observation, DR + action delay,
      real PD gains, safety limits.

---

## 6. Decisions log
- 2026-12-01: ppo03 frozen as reward for the comparison. Standard SAC/TD3 dropped.
- 2026-12-01: main comparison uses one action interface for all algorithms (Option A);
  paper-style joint-limit bounds become an ablation (3.2).
- 2026-12-01: implemented Option A, PPO obs normalization, FastSAC script, seeds, snapshots, h2_play FastSAC
  (before/after table in commands.md section 7). RL-X PPO runs from now on use obs normalization;
  older RL-X PPO runs (none on ppo03) did not.
- 2026-12-02: RL-X PPO dropped from E1 (collapsed on ppo03, diagnosis in section 0); Brax PPO is the PPO baseline.
  Removed from configs/eval_ppo03.json; its runs stay on disk.
- 2026-12-02: FastTD3 ppo03 is rerun with snapshots (fasttd3_ppo03_s0) so all E1 algorithms have
  efficiency curves; the old run is kept but no longer used in E1.
- 2026-12-02: seed keys in eval runs files are indices, not training seeds (Brax PPO s0 = train-jax-ppo --seed 1).
- 2026-12-03: night queue done. E1 seed 0 complete for FastSAC, FastTD3, Brax PPO (+ Brax seed 2). train-jax-ppo exits
  with code 1 after training only because ffmpeg is missing for its rollout video; checkpoints are complete.
- 2026-12-03: D2 stage 1 shows the Brax PPO ~200M-step stall is caused by the ppo03 noise penalties (as a group).
  E1 stays frozen (defaults vs defaults, penalties from step 0); D2 goes into the E1 report as the explanation.
- 2026-12-03: mechanism of the E1 Brax PPO stall: the noise penalties cost ~58*sigma^2 per step in expectation (action_rate),
  ~18x the tracking reward at the start, so PPO shrinks its learned sigma (0.6 -> 0.21 by 72M) and cannot find walking;
  D2 stage 1 keeps sigma ~0.53 and walks by ~60M. FastTD3 noise is fixed, FastSAC's auto-alpha keeps an entropy floor.
- 2026-12-03: E1 = ppo03 with default Brax PPO (frozen, plus D2 as diagnostic). E2 = strong PPO vs the off-policy runs.
  Off-policy plateaus (snapshot evals): FastSAC ~40-70 min / 30-55M, FastTD3 ~2-3 h / 65-120M -> E2 budget planned as a
  common wall-clock cap (~3 h), env steps as second axis. Probe first (scripts/e2_ppo_probe.sh): Brax PPO entropy 0.01,
  ppo03 from step 0, 100M, seed 1. If PPO-only hyperparameters fix it, E2 reuses the reward and the existing off-policy
  runs (cut at the cap); if a curriculum is needed, it must be performance-triggered and applied to all algorithms (retrain).
- 2026-12-03 17:30: E2 probes (Brax PPO, ppo03 from step 0, seed 1, 100M) both FAIL (deterministic threshold not reached):
  entropy 0.01: sigma 0.285 (E1 0.21; sigma* ~ sqrt(c) predicts 0.30), len 84 @ 100M; + adaptive KL (lr 1e-3 start,
  KL 0.01): lr driven to ~4e-5 (KL held at 0.012 with 128 SGD steps/batch), sigma 0.24, len 68. Settings verified in
  the logged config and in TB (entropy_loss x2, lr/kl curves). D2 curriculum: threshold at 57 min / 100M (stage 1),
  final @296M / ~165 min = E1 final quality (push fall 0.63 vs 0.67-0.71, power 197 W, same smoothness); push gap to
  off-policy (0.46-0.49) persists -> genuine. ppo03 penalty scales are within Playground's own humanoid range
  (action_rate: G1 -0.02, ppo03 -0.1, H1 -0.2; H2/T1 defaults 0). RL-X PPO on ppo03 also collapsed sigma (0.13).
  Decision pending: E2 = PPO + penalty curriculum (scripts/queue_night_e2.sh) vs the off-policy methods.

- 2026-12-04: E2 complete (results/eval_e2/report_max180min.md, 3 h cap, n=3 per method; E1 Brax PPO n=2). Time to
  threshold: FastSAC 23 ± 5 min / 17M (20/20/30), PPO+curriculum 61 ± 14 / 103M, FastTD3 90 ± 22 / 57M (falls-only
  30-40 min; vx<=0.35 is borderline for TD3), E1 PPO 171 / 315M. Final @3 h, push fall: FastSAC 0.45, FastTD3 0.53,
  PPO+curr 0.62, E1 PPO 0.75; power 211 / 315 / 197 / 144 W. E1 PPO uncut (600M) converges to the curriculum gait
  (vx 0.233, 201 W) but push fall stays 0.69 -> curriculum = speed only; the push-robustness gap is algorithmic.
  All three share the same actor size (512-256-128) and asymmetric critic input (privileged_state).
- 2026-12-04 (later): consolidated E2 summary in results/eval_e2/SUMMARY_E2.md (tables, extra checks, claim status).
  New facts: ppo01 (PPO, default reward, no effort terms) push fall 0.51 / 349 W / jerky -> PPO robustness depends
  on the reward; FastSAC entropy sits at its target (0) from 0.6M steps, final noise ~ PPO's (sigma ~0.29), so
  "more noise at convergence" does not explain its robustness; both ppo03 PPO policies fall at the stop after
  walking backwards (walk course, 4/4 and 3/4 start states). Report figures: tracking reward per step replaces
  the return (Seo et al. style); return kept as appendix with curriculum stage 1 left out.

- 2026-12-04 (E3 queued): `scripts/queue_e3.sh` = all three algorithms, frozen defaults, no curriculum, reward ppo03
  without action_rate/dof_acc/energy (`configs/h2_ppo03_d2_nopenalty.json`), 3 h cap, one seed key per call
  (SEEDS=0, then 1, 2); runs file `configs/eval_e3.json`, results `results/eval_e3/`. With E2: 2 rewards x 3 algorithms.
  Predictions written before the runs: PPO no stall (threshold ~40-60 min), push fall at 3 h <= ~0.55 (towards ppo01),
  power and joint-target change up (>= 250 W, ~0.05); FastSAC/FastTD3 similar speed, power/jerk up, push similar.
  If PPO's push fall stays >= ~0.6, "the effort terms cost PPO its robustness" is weakened.
  Next: E4 mechanism tests on ppo03, 1 seed, 3 h (FastSAC target_entropy -29; FastTD3 noise_std_max 0.1; needs flag
  pass-through in the RL-X launch scripts); E5 CPU-only (ppo01 checkpoints over training on push; seed CIs).
- 2026-12-04 (E4 queued): `scripts/queue_e4.sh` waits for queue_e3, then E4a FastSAC target_entropy -29 and E4b FastTD3
  noise_std_max 0.1, ppo03, seed 0, 3 h; references = E2 seeds 0-2 (cached evals copied); `configs/eval_e4.json`,
  `results/eval_e4/`. `train_h2_{fastsac,fasttd3}.sh` now pass extra arguments to experiment.py (none = unchanged).
  Predictions: E4a: speed and push fall within E2's seed range if replay/critic explain FastSAC (noise-level story
  rejected), clearly worse if noise explains it. E4b: joint-target change and power fall towards FastSAC's
  (0.033 / ~210 W) if the wide noise explains FastTD3's gait; unchanged -> implementation factors.
- 2026-12-06 (E3 seeds 0-1 and E4a/b done): consolidated in `results/SUMMARY_E3_E4.md`. Effort terms cost robustness
  for all algorithms (push fall without them: FastSAC 0.16, FastTD3 0.17, PPO 0.42), power 1.6-2.2x up; ranking
  unchanged (FastSAC 10 min, FastTD3 30, PPO 53, no PPO stall). E4a (FastSAC entropy -29): same speed, push 0.49,
  but power +44 % / joint-target change +48 % -> entropy target 0 buys smoothness/efficiency, not speed/robustness.
  E4b (FastTD3 noise max 0.1): jerk only -15 %, threshold not reached -> FastTD3 jerk mostly not the noise.
  Optional: E3 seed key 2.
- 2026-12-06 (queued for the 24 h window): E3 seed key 2 (`SEEDS=2 queue_e3.sh`), then `queue_e4.sh` default
  "c:0 a:1 c:1": E4c = FastSAC nr_policy_updates_per_step 1 (critic updates/env step 8 -> 4, reuse ~64x -> ~32x),
  seeds 0/1, plus E4a seed 1; every E4 run stopped at 186 min (E4c collects steps faster). New `tradeoff_plot.py`
  -> `results/tradeoff/tradeoff{,_e4}.{png,pdf}` (push fall vs power / joint-target change; E2->E3 arrows).
  E4c predictions: if replay reuse drives FastSAC, per env step it learns slower (threshold > ~17M steps) and its
  push fall at 3 h rises above E2's range (> 0.46) despite ~1.5-2x more env steps; if within range, reuse is not the
  key and the critic/actor design is (replay explanation weakened).
- 2026-12-07 (E3 seed key 2, E4c s0/s1, E4a s1 done): `results/SUMMARY_E3_E4.md` updated (E3 n = 3, E4a/c n = 2).
  E3 unchanged with 3 seeds (PPO threshold 59 ± 9 min, push 0.44; FastSAC 0.16; FastTD3 0.17). E4a s1 replicates
  (301 W, joint-target change 0.048; push 0.53, both seeds above E2's range). E4c: at 3 h identical to E2 (push 0.46,
  204 W), 1.6x more env steps to threshold at the same wall-clock -> update ratio = sample efficiency, not the 3 h result.
  "Dominance" wording corrected: FastSAC's trade-off line lies below PPO's, not point-wise Pareto (+7-12 % power).
- 2026-12-07 (E5 queued): `scripts/queue_e5.sh`, reward ppo03 + pose -0.2 -> -1.0 (`configs/h2_ppo03_pose5.json`),
  all algorithms, seeds 0/1, 3 h. PPO curriculum: stage 1 = E3 reward + pose x5 (`h2_ppo03_pose5_nopenalty.json`)
  to 200M, stage 2 = full E5 reward to 340M (label "PPO + curriculum (200M)"; two changes vs E2's PPO: pose and
  switch step). Runs file `configs/eval_e5.json`, results `results/eval_e5/`, figure `results/tradeoff/tradeoff_e5.*`.
  Predictions written before the runs: (1) PPO stage 1 reaches the threshold in ~50-70 min like E3 PPO (pose is a
  state penalty, no 2 sigma^2 part -> no stall); a stall would broaden the mechanism. (2) Pose cost per step drops
  for all, most for FastTD3 (E2: -0.18 vs -0.04 at scale -0.2). (3) Push fall rises somewhat for all (hip roll/yaw and
  ankles pulled to default, fewer recovery steps). (4) PPO + curriculum (200M) push fall better than E2's 0.62
  (later switch). (5) FastSAC's point stays below PPO's in the trade-off figure.
  Missing: a pose-deviation metric in h2_play (videos only until then).
- 2026-12-09 (E5 done): `results/SUMMARY_E5.md` (also holds the all-experiments overview). Pose x5: no PPO stall
  (stage 1 threshold 53 min = E3 PPO same seeds); pose cost -34 % FastSAC, -37 % PPO, -67 % FastTD3 (FastTD3 also
  -23 % power, -17 % jerk); push fall nearly unchanged (0.49 / 0.50 / 0.58); foot tilt up for all (13-15 deg).
  Ranking unchanged, FastSAC-PPO gap at equal power 0.17 -> 0.09 (PPO change confounded: pose + switch 200M).
  Figure `results/tradeoff/tradeoff_e5.*`. Next candidates: PPO 200M switch on the E2 reward (deconfound, ~6.5 h),
  pose-deviation metric in h2_play (CPU), effort sweep x0.3, DR (needs mismatch eval), long budget on E3 reward.
- 2026-12-09 (videos reviewed): observations cross-checked in `results/SUMMARY_E5.md` (section "Video observations");
  all video commands in `scripts/videos_e2_e5.sh` (skips existing files). Arm flailing appears in the low-entropy
  actors (FastTD3, FastSAC entropy -29), not in PPO / FastSAC target 0, and survives pose x5. RL-X FastTD3 target
  smoothing noise is 0.001 (practically off). Candidate test: FastTD3 --algorithm.smoothing_epsilon=0.2 on the E2
  reward, 2 seeds (~6.5 h), prediction: jerk/pose cost/power towards FastSAC if a noisy, unsmoothed critic drives it.
