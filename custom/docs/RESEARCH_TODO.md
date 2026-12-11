# H2 locomotion: PPO vs FastTD3 vs FastSAC: plan, status, TODO

Goal: a fair comparison of on-policy (PPO) and off-policy (FastTD3, FastSAC) training for the Unitree H2 in
MuJoCo Playground (MJX), as a research result (project report, possibly a paper) and as a sim-to-real baseline.

Reference: Seo et al., "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes" (arXiv 2512.01996); code in
Holosoma (github.com/amazon-far/holosoma).

Out of scope:
- standard SAC/TD3 (decided 2026-12-01; see section 4 for an optional sanity run);
- RL-X PPO (collapsed on ppo03, section 5). Brax PPO is the PPO baseline.

Docs (`docs/`, cleaned 2026-12-10; the previous versions are in `docs/backup_2026-12-10/`):
- results: `SUMMARY_E2.md`, `SUMMARY_E3_E4.md`, `SUMMARY_E5.md` (overview of all experiments);
- how-to: `commands.md`;
- report plan: `REPORT_OUTLINE.md`;
- professor summary: `outline_project.md`.

Rules for every experiment:
- **Reward.** The comparison reward is **ppo03** (`configs/h2_ppo03_fast.json`). A reward change means a new
  config file and retraining **all** algorithms on it; never compare across reward versions. Exception: E5a, a
  deliberately algorithm-specific reward, reported as such.
- **One change at a time.** Everything that is not the variable under test stays identical: env config, action
  interface, observation normalization, wall-clock budget, seeds. Algorithm defaults are frozen for the backbone
  comparison.
- **Evaluation.** Compare with deterministic `h2_play.py` evaluations (same `--seed`, 100 episodes), not with
  training returns, which include exploration noise and differ per algorithm.
- **Predictions.** Write them down before each queue, and compare them in the summary afterwards.
- **No overwriting.** Never overwrite runs or results: new names, backups (`.before_<change>`).

---

## 0. Status at a glance (2026-12-10)

Budget: 3 h wall-clock (including compilation) on one RTX 5070, one job at a time. The final policy is the last
checkpoint ≤ 180 min.

| Exp | Question | Seeds | Runs (RL-X `runs/h2/`, Brax `custom/logs/`) | Queue | Results | Status |
|---|---|---|---|---|---|---|
| E1 | defaults vs defaults on ppo03 | PPO 2, off-policy 1 | `ppo03_fast`, `ppo03_fast_s2`; `fastsac_ppo03_s0`, `fasttd3_ppo03_s0` | `queue_night_ppo03.sh` | `results/eval_ppo03/` | done |
| D2 | is the PPO stall from the effort terms? | 1 | `ppo03_d2_stage{1_nopenalty,2_ppo03}` | `d2_brax_curriculum.sh` | `results/eval_d2/` | done |
| E2 probes | do PPO hyperparameters fix the stall? | 1 | `e2_probe_ent0.01_s1`, `e2_probe_ent0.01_akl_s1` | `e2_ppo_probe.sh` | `results/eval_e2_probes/` | done (both fail) |
| E2 | strong PPO (penalty curriculum, switch 100M) vs off-policy | 3 | D2 + `e2_ppo_curr_s{2,3}_stage{1,2}`; `{fastsac,fasttd3}_ppo03_s{0,1,2}` | `queue_night_e2.sh` | `results/eval_e2/`, `SUMMARY_E2.md` | done |
| E3 | reward without effort terms | 3 | `e3_ppo_nopen_s{1,2,3}`; `{fastsac,fasttd3}_nopen_s{0,1,2}` | `queue_e3.sh` | `results/eval_e3/`, `SUMMARY_E3_E4.md` | done |
| E4a | FastSAC target entropy −29 | 2 | `fastsac_e4a_tent-29_s{0,1}` | `queue_e4.sh` | `results/eval_e4/` | done |
| E4b | FastTD3 noise max 0.1 | 1 | `fasttd3_e4b_nmax0.1_s0` | `queue_e4.sh` | `results/eval_e4/` | done |
| E4c | FastSAC half update ratio | 2 | `fastsac_e4c_utd0.5_s{0,1}` | `queue_e4.sh` | `results/eval_e4/` | done |
| E5 | pose ×5, all algorithms (PPO switch 200M) | 3 | `e5_ppo_curr_s{1,2,3}_stage{1,2}`; `{fastsac,fasttd3}_pose5_s{0,1,2}` | `queue_e5.sh` | `results/eval_e5/`, `SUMMARY_E5.md` | done |
| E5a | FastTD3-only reward, pose ×12.5 | 2 | `fasttd3_e5a_pose12_s{0,1}` | `queue_td3_gait.sh` | `results/eval_td3gait/`, `SUMMARY_E5.md` | done 2026-12-09 |
| E4d | FastTD3 target smoothing 0.2 (E2 reward) | 2 | `fasttd3_e4d_smooth0.2_s{0,1}` | `VARIANTS="smooth:0 smooth:1" queue_td3_gait.sh` | `results/eval_td3gait/`, `SUMMARY_E5.md` | done 2026-12-10 |
| E6 | is the E1 PPO stall from the too-strong action rate? (PPO only) + is 3 h enough for PPO? (seed 3 to 1.0B) | 3 | `e6_ppo_ar002_s{1,2,3}` (action_rate −0.1 → −0.02, `configs/h2_ppo03_ar0.02.json`, no curriculum, Brax seeds 1-3, seeds 1-2 as E1; s3 runs 1.0B, cut at 180 min for the 3 h result) | `scripts/queue_e6_ar002.sh` (~16.5 h) | `results/eval_e6/` (`report_max180min.md`, `report.md`) | queued 2026-12-11 (predictions in the script header) |

Headline results (details in the summaries):
- **Speed.** FastSAC reaches reliable walking first (23 min in E2). PPO + curriculum takes 61 min, FastTD3 90 min,
  and default PPO 171 min (σ-collapse stall).
- **Robustness and efficiency.** FastSAC is the most robust; PPO is the most efficient. FastSAC's trade-off line
  lies below PPO's.
- **Reward sensitivity.**
  - The effort terms cost robustness for every algorithm (E3).
  - The pose term improves posture for all, with no PPO stall (E5).
  - E5a brings FastTD3's posture and power to FastSAC's level, but not its jerk.
- **FastTD3 critic smoothing (E4d).** Target smoothing 0.2 lowers jerk (−22 %) and power but not posture, and
  costs a lot of push robustness (push fall 0.53 → 0.70). E2 FastTD3 stays the main-table entry.
- **Mechanisms (E4).**
  - Entropy target 0 buys FastSAC smoothness and efficiency (E4a).
  - Replay reuse buys only sample efficiency (E4c).
  - FastTD3 needs its noise (E4b).

### What is left (priority order)
1. ~~E4d~~ done 2026-12-10 (`SUMMARY_E5.md`, E4d findings).
2. **Videos:** E5a vs E5 vs E2 FastTD3 (done), E4d still to add. Add them to `scripts/videos_e2_e5.sh`.
3. **Optional runs:**
   - Deconfound E5's PPO change: PPO with the 200M switch on the E2 reward, 2 seeds (~6.5 h).
   - Vanilla SAC sanity run (1 seed, 3 h), only if asked.
4. **Report-only extras:** add E5a/E4d groups to `tradeoff_plot.py`.
5. **Metrics (CPU):** pose deviation in h2_play (now only from training logs); gait metrics (arm swing, step
   length/cadence, symmetry).
6. Longer-term items: section 4.

---

## 1. Training conditions (reference for the report)

Same for all algorithms:
- **Environment.** `H2JoystickFlatTerrain` (MuJoCo Playground, MJX), built from the same config (ppo03 over the
  env defaults). Brax and RL-X both use the same Brax `wrap_for_brax_training` (episode limit + auto-reset).
- **Control and episodes.** Control at 50 Hz (dt 0.02 s), episodes up to 1000 steps (20 s).
- **Termination.** Torso past horizontal, feet touching, or a foot hitting the other shin.
- **Reward ppo03.**
  - Env defaults plus feet_orientation −1.0, feet_distance −10 (min 0.16 m), stance_ratio 0.55,
    max_foot_height 0.15.
  - Effort ("noise") penalties: action_rate −0.1, dof_acc −1e-6, energy −0.0005 (0 in the defaults).
  - Pose −0.2: Σ wᵢ(qᵢ − q_defaultᵢ)², weight 1 on waist, arms, hip roll/yaw and ankles; 0.01 on hip pitch and knee.
  - Reward per step = sum of terms × dt.
- **Commands.** vx [−1.0, 1.5], vy [−0.5, 0.5], yaw [−1, 1], resampled every 10 s (some zero commands). Gait clock
  1.0–1.5 Hz, frozen at zero command.
- **Perturbations.** Pushes 0.1–2.0 m/s every 5–10 s, observation noise (env default scales), random start
  state. No domain randomization.
- **Observations (asymmetric actor-critic for all).**
  - Actor `state` (103): noisy pelvis linear velocity (3), noisy gyro (3), noisy gravity (3), command (3), joint
    positions − default (29), joint velocities (29), last action (29), gait phase cos/sin (4).
  - Critic `privileged_state`: `state` plus noise-free gyro, accelerometer, gravity, pelvis linear velocity,
    global angular velocity, joint positions and velocities, root height, actuator forces (29), foot contacts
    (2), foot velocities (6), feet air time (2).
- **Actions.** 29 joints, a ∈ [−1, 1] → PD target default + a·s_j, with s_j = 0.25·effort_j/kp_j (0.12–0.45 rad).
- **Networks and hardware.** Discount 0.97. Actor 512-256-128 for all. One RTX 5070, one training at a time;
  wall-clock from launch, including compilation.

| | Brax PPO | FastSAC (RL-X) | FastTD3 (RL-X) |
|---|---|---|---|
| Config source | Playground H2 config (`locomotion_params`), only steps/evals changed | RL-X defaults (Seo et al.) + script | RL-X defaults (Seo et al.) + script |
| Parallel envs | 8192 | 1024 | 1024 |
| Data per update | 8192 x 20 rollout, 32 minibatches x 4 epochs | replay 2.1M (2048/env), batch 8192 | replay 2.1M (2048/env; default 10240 did not fit), batch 32768 |
| Gradient steps per 1024 new transitions | ~0.8 | 8 critic, 2 actor | 2 critic, 1 actor |
| Reuse per transition | ~4 | ~64 | ~64 |
| Critic | MLP 512-256-128 | C51 (101 atoms, [-20, 20]) 768-384-192, LayerNorm, no clipped double-Q | C51 (101 atoms, [-10, 10]) 1024-512-256, clipped double-Q |
| Optimizer | Adam lr 3e-4 fixed, grad clip 1.0, clip 0.2, GAE lambda 0.95, entropy 0.005 | lr 3e-4, wd 0.001, beta2 0.95, tau 0.125, alpha_0 0.001 (auto), target entropy 0 | lr 3e-4, wd 0.1, tau 0.1; target smoothing ε 0.001 (clip 0.5) |
| Exploration | tanh-normal, sigma = softplus(.) + 0.001 (state-dependent) | tanh-normal, log sigma in [-5, 0] | Gaussian noise, sigma ~ U(0.001, 0.4) per env, redrawn at episode end |
| Obs normalization | yes | yes | yes |
| Throughput | ~30k steps/s | ~13.5k steps/s | ~10.7k steps/s |
| Steps in 3 h | ~330M | ~145M | ~115M |
| Snapshots | Brax checkpoints every ~10M steps (~5.5 min) | every 10 min | every 10 min |

Evaluation (`eval_compare.py` → `h2_play.py`):
- Deterministic actions, identical seeded episodes (eval seed 0).
- 50 episodes per snapshot (nopush, push).
- 100 per final condition: nopush, push, noisy, noisy_push, push sweep 0.5–2.5 m/s.
- Threshold "reliable walking" = fall rate ≤ 5 % and rms vx error ≤ 0.35 m/s without pushes, at the first
  checkpoint that meets it.
- Metrics:
  - fall rate, survival;
  - rms vx/vy/yaw error;
  - mean power, cost of transport;
  - rms joint-target change per step ("jerk");
  - heel/toe height p95, foot tilt p95.
  - Pose cost comes from the training logs.

---

## 2. Fairness: what was matched (done) and what is still open

**Action interface (done 2026-12-01).**
- The env computes `target_j = default_j + s_j * clip(a_j, -1, 1)`.

| Algorithm | Action it sends | Inside [−1, 1]? |
|---|---|---|
| Brax PPO | tanh-squashed Gaussian | yes |
| RL-X PPO | unbounded Gaussian, adapter clips | samples clipped; log-prob uses unclipped |
| RL-X FastTD3 | tanh + Gaussian noise (sigma up to 0.4), adapter clips | stored action unclipped (up to ~±2) |
| RL-X FastSAC (before the fix) | tanh * gain_j, gain_j = max\|limit − default\| / 0.25 = 1.4–12.1 | clip cut at \|tanh\| > ~0.12: broken |

- **Cause.** The H2 adapter declared `BoxSpace(joint limits, center=default, scale=0.25)`, copied from RL-X's G1
  adapter, which has the same clip. Only SAC/FastSAC read it.
- **Fix (Option A).** The adapter declares [−1, 1], center 0, scale 1, so FastSAC's gain is 1. PPO and FastTD3
  are unaffected.
- **Details.** File and before/after table: `commands.md` section 9.
- **Open:**
  - [ ] Verify that FastSAC's deterministic action saturation (fraction of |a| > 0.99) is low.
  - [ ] FastTD3: clip `action + noise` to [−1, 1] before storing it in the replay buffer
    (`fasttd3/flax_full_jit/fasttd3.py` ~line 201). This would change FastTD3, so new runs only, with a note in
    the run name.

**Observation normalization (done).**
- Brax PPO, FastTD3 and FastSAC normalize observations (running mean/std).
- RL-X PPO got an `enable_observation_normalization` option (default off), and h2_play applies the saved stats.

**Exploration (cannot be matched, only set sensibly; defaults kept).**
- **PPO.** Learned std, entropy 0.005 (Brax).
- **FastTD3.** Fixed per-env σ ~ U[0.001, 0.4] (RL-X default; the paper uses 0.01–0.05).
  - Units: the paper's σ is on the tanh output, which their joint-limit gain stretches (H2: 1.8–8.8, median 6.3,
    with the per-joint scale).
  - In our [−1, 1] interface, the paper's 0.01–0.05 is roughly 0.02–0.44 (median 0.06–0.32), close to the RL-X
    default.
- **FastSAC.** Learned std (max 1 pre-tanh), α auto-tuned, α_init 0.001, target entropy 0 (= paper). The
  entropy is measured after the gain, so target 0 gives about the same exploration in radians with gain 1 or
  with the paper's gain.
- **Decision.** The FastTD3 recipe for the main table is the RL-X default (= original FastTD3 paper). The
  15-minute paper recipe is in section 4.

**Seeds, snapshots, evaluation tools (done).**
- `SEED` in all training scripts; snapshots every 10 min; `eval_compare.py` (snapshots / final / report, stages,
  `--max_minutes`); `h2_video.py`; `tradeoff_plot.py`.
- **Open:**
  - [ ] Gait metrics in h2_play: arm swing, torso yaw/roll, step length/cadence, symmetry, start-up time,
    pose deviation. eval_compare picks them up once they are added to h2_play's summary and `METRICS`.

---

## 3. Known asymmetries (state them in the write-up)

**Between the algorithms:**
- **Tuning provenance.**
  - Brax PPO = Playground H2 config: fixed lr 3e-4, 32 minibatches × 4 epochs, entropy 0.005, no KL-adaptive lr.
  - FastSAC/FastTD3 = RL-X defaults from Seo et al., tuned on G1/T1.
  - Nobody tuned on H2 + ppo03.
- **Penalty curriculum.** ppo03's effort penalties are active from step 0, whereas the paper ramps penalties
  with a curriculum. PPO's objective includes the expected cost of its own sampling noise (E[(a_t − a_{t−1})²]
  grows with 2σ²); TD3's actor does not. The PPO-only curriculum (E2, E5) is a PPO-only help.
- **Timeouts.**
  - RL-X off-policy bootstraps truncated transitions from the post-reset observation (the wrapper stores
    env_state.obs, already reset by Brax's auto-reset).
  - Brax PPO masks truncated steps.
  - This affects ~0.1 % of transitions. Sabatini/Li/Hutter 2026 (Sec 3.4) report that it matters for SAC, so if
    anything it handicaps the off-policy methods.
- **FastTD3 replay buffer.** Buffer 2048/env (default 10240, limited by GPU memory). Noisy actions are stored
  unclipped while the env clips them.
- **Sample reuse per new transition.** Off-policy ~64 (8 × 8192 or 2 × 32768 per 1024 transitions) vs PPO ~4.
- **Frameworks.** Brax vs RL-X. The training curves differ in source: Brax stochastic eval episodes vs RL-X
  training episodes.

**Versus the paper:**
- **Simulator.** MJX (cheap samples, PPO ~30–38k steps/s) vs IsaacLab/MJWarp.
- **GPU.** RTX 5070 vs RTX 4090; fewer envs, smaller buffer.
- **Reward.** ~25 terms, no penalty curriculum, no symmetry augmentation, vs < 10 terms + curriculum + symmetry.
- **Off-policy features.** No n-step returns, no joint-limit action bounds (Option B, section 4).
- **Metric.** The paper reports training curves of the tracking reward; its seeds and env counts are not stated.
  We use deterministic evaluations plus tracking-reward curves (Seo et al. style).

---

## 4. Open TODO (beyond section 0)

Diagnostics and statistics:
- [ ] **D1.** Deterministic per-term ppo03 reward of the final policies on identical episodes (MJX rollout). Does
  FastTD3's arm-swinging gait score ≥ PPO (reward underspecification) or < PPO (worse optimum)?
- [ ] **D3.** Small PPO sweep with equal budget (rsl_rl-like: lr 1e-3 KL-adaptive, fewer minibatches).
  Partly done: the E2 probes (entropy 0.01, adaptive KL) did not fix the stall.
- [ ] **D4.** FastTD3 with the paper noise (σ 0.06–0.3 in our units) and clipped stored actions. Partly covered
  by E4b: noise max 0.1 stops learning.
- [ ] **Seeds.** ≥ 3 per condition (5 for a paper); report IQM / bootstrap CIs (rliable).
- [ ] **ppo01 over training on push** (CPU only): when does PPO's push robustness emerge?

Paper alignment (ppo03 unless stated):
- [ ] **FastTD3 "15-min paper" recipe.** Weight decay 0.001, beta2 0.95, batch 8192, gamma 0.97, noise equivalent
  to the paper's 0.01–0.05 on joint-limit bounds. The current RL-X defaults follow the original FastTD3 paper.
- [ ] **Option B action bounds (the paper's setup).**
  - Setup: FastSAC/FastTD3 tanh bound per joint = max|limit − default| / s_j (Holosoma `fast_sac_agent.py`),
    bias 0, so tanh = ±1 reaches the joint limits. PPO keeps its standard Gaussian; the paper does not
    describe PPO's bounds.
  - Adapter change: per-joint s_j as the scale, and clip at the joint-limit bound instead of ±1 (or no clip).
  - Run FastSAC (and FastTD3 with the same gain) with Option B vs Option A.
  - `last_act` in the observation then reaches ~±9, so obs normalization becomes mandatory for PPO.
- FastSAC's RL-X defaults already equal the paper's: α_init 0.001, target entropy 0, log_std_max 0, no clipped
  double-Q, C51 101 atoms, LayerNorm, wd 0.001, beta2 0.95, batch 8192, obs norm.

Reward follow-ups (retrain all algorithms):
- [ ] **Effort-term sweep (×0.3)** between E2 and E3: the shape of the trade-off curve.
- [ ] **Arm-specific term** (arm pose / arm action_rate) applied to all algorithms. The pose ×5 (E5) and the
  FastTD3-only ×12.5 (E5a) are done.
- [ ] **Long budget** on the E3 reward: does PPO catch up in robustness?

Robustness / harder settings (the paper's PPO-fails cases):
- [ ] **Push-strong:** `"push_config.interval_range": [1.0, 3.0]` (new config).
- [ ] **Domain randomization** (`--environment.use_domain_randomization=True`): friction, mass, CoM, PD gains.
  Needs a model-mismatch evaluation in h2_play.
- [ ] **Action delay** (needs env support). **Rough terrain** (an `H2JoystickRoughTerrain` scene exists; not trained yet).
- [ ] **20 % zero commands** (paper); check the current standing-command fraction.
- [ ] **Other robot:** G1. The RL-X G1 adapter has the same action-space clip, so apply Option A there too.

Sim-to-sim and sim-to-real:
- [x] Sim-to-sim MuJoCo (CPU, h2_play) is already the evaluation path.
- [ ] **Isaac (Lab/Sim) sim-to-sim.** Needs: USD + actuator model, joint order, the exact 103-dim observation
  (phase freeze, normalizer stats), 50 Hz control/decimation, ONNX export. Estimate 3–5 days plus ~1 week of
  debugging.
- [ ] **Sim-to-real prerequisites.** Remove or estimate the base linear velocity in the observation, DR + action
  delay, real PD gains, safety limits.

---

## 5. Early runs (before E1) and the RL-X PPO failure

| Run | Algorithm | Reward | Steps | Notes |
|---|---|---|---|---|
| ppo01 | Brax PPO | ppo01 (defaults) | ~200M | reference: push 0.51, 349 W, jerky, heel kicking |
| ppo02_gait | Brax PPO | ppo02 | ~400M | reference gait, calm arms |
| rlx ppo (old) | RL-X PPO | ppo01 | 400M | no obs normalization |
| fasttd3_ppo02 | RL-X FastTD3 | ppo02 | | |
| fasttd3_ppo03 | RL-X FastTD3 | ppo03 | 400M (10.2 h) | no snapshots; replaced by fasttd3_ppo03_s0; episode length ≥ 580 at 74M / 112 min |
| ppo_ppo03_s0 | RL-X PPO + obs norm | ppo03 | 400M (2.9 h) | **failed**: 80 % falls without pushes; σ collapsed to 0.13, approx KL 1–20, clip fraction 0.7–0.8, episode length 125 |
| ppo_ppo03_nonorm_s0 | RL-X PPO, no obs norm | ppo03 | | collapses the same way (σ 0.87 → 0.14 by 75M, episode length ~56) |

- **FastTD3 ppo03 @100M (20 episodes).**
  - No pushes: 0 % falls, 314 W, tilt 11.7°.
  - Pushes up to 1.5 m/s: 45 % falls; up to 2.0 m/s: 60 % (same as ppo02).
  - @150M: the arms swing 36/32° peak-to-peak at stride frequency (ppo02: 9/7°), arm joint speed 1.80 vs
    0.41 rad/s, and the arms fidget 4× more when standing.
- **RL-X PPO failure on ppo03.**
  - Effort penalties: the new ppo03 penalties charge PPO for its own Gaussian exploration noise (action_rate
    −0.99/step at 10M vs FastTD3 −0.35). With entropy_coef 0, σ shrinks 1.0 → 0.13 by 50M (the old run kept
    0.42).
  - Optimisation: small σ + constant lr 3e-4, 4 epochs × 32 minibatches and no KL control give approx KL 1–20,
    most samples clipped, and collapses at ~147M and ~320M.
  - Observation normalization is not the main cause; it only adds larger KL spikes (up to 47).
  - Main suspect: RL-X PPO's action distribution (state-independent σ, init 1.0, unbounded Gaussian clipped by
    the env, entropy 0) vs Brax's (tanh-squashed, state-dependent σ = softplus + 0.001, entropy 0.005).
  - The same mechanism (σ collapse under the effort terms) later explained Brax PPO's E1 stall (D2).
- **Early estimate (single seed, mixed rewards, superseded by E1/E2).** FastTD3 reached 90 % of its return gain
  at ~75M steps / 1.9 h; RL-X PPO at ~324M / 2.4 h.

---

## 6. Decisions log (condensed; full text in `docs/backup_2026-12-10/RESEARCH_TODO.md`)

- **2026-12-01**
  - ppo03 frozen as the comparison reward. Standard SAC/TD3 dropped.
  - One action interface for all (Option A); the paper's joint-limit bounds become an ablation.
  - Implemented: Option A, PPO obs normalization, FastSAC script, seeds, snapshots, h2_play FastSAC.
- **2026-12-02**
  - RL-X PPO dropped (collapsed on ppo03); Brax PPO is the PPO baseline.
  - FastTD3 ppo03 rerun with snapshots (fasttd3_ppo03_s0).
  - Seed keys in runs files are indices: Brax PPO key 0 = `--seed 1`.
- **2026-12-03**
  - **E1 frozen** as "ppo03 + default Brax PPO". Its ~200M stall is caused by the effort penalties as a group
    (D2 stage 1 without them walks by ~60M).
  - Mechanism: action_rate costs ~58σ² per step in expectation, ~18× the tracking reward at the start, so PPO
    shrinks σ (0.6 → 0.21 by 72M) and cannot find walking. D2 keeps σ ~0.53.
  - FastTD3's noise is fixed, and FastSAC's auto-α keeps an entropy floor.
  - Raw per-term sums at the D2 switch: action_rate −563, energy −138, dof_acc −133.
- **2026-12-03, E2 probes** (Brax PPO, ppo03 from step 0, seed 1, 100M): both fail.
  - Entropy 0.01: σ 0.285 (σ* ~ √c predicts 0.30), episode length 84 @100M.
  - Plus adaptive KL (lr 1e-3, KL 0.01): lr driven to ~4e-5, σ 0.24, episode length 68.
  - D2 curriculum: threshold 57 min / 100M; final @296M ≈ E1 final quality.
  - ppo03 penalty scales are within Playground's own humanoid range (action_rate: G1 −0.02, ppo03 −0.1, H1 −0.2).
  - Decision: **E2 = Brax PPO + penalty curriculum (switch 100M) vs off-policy, 3 h cap**. Env steps are the
    second axis.
- **2026-12-04, E2 done** (3 seeds).
  - Threshold: FastSAC 23 min / 17M, PPO + curriculum 61 / 103M, FastTD3 90 / 57M, E1 PPO 171 / 315M.
  - Push fall at 3 h: 0.45 / 0.62 / 0.53 / 0.75.
  - E1 PPO uncut (600M) converges to the curriculum gait, but its push fall stays 0.69. The curriculum buys
    speed only.
  - FastSAC's entropy sits at its target from 0.6M steps, and its final noise ≈ PPO's.
  - Report figures: tracking reward per step (Seo et al. style); return in the appendix.
- **2026-12-04, E3 and E4 queued** (predictions in `SUMMARY_E3_E4.md`). The training scripts pass extra
  arguments through.
- **2026-12-06/07, E3 (3 seeds) and E4a/b/c done.**
  - The effort terms cost robustness for every algorithm; the ranking is unchanged.
  - Entropy target 0 buys smoothness/efficiency (E4a).
  - FastTD3's jerk is mostly not its noise (E4b).
  - The update ratio buys sample efficiency only (E4c).
  - Wording: FastSAC's trade-off line lies below PPO's, not point-wise Pareto. `tradeoff_plot.py` was added.
- **2026-12-07, E5 queued:** pose ×5, PPO switch at 200M (two changes vs E2's PPO). Predictions in
  `SUMMARY_E5.md`.
- **2026-12-09, E5 done.**
  - No PPO stall from the pose term.
  - Pose cost −34 / −37 / −67 % (FastSAC / PPO / FastTD3); push fall nearly unchanged.
  - FastSAC–PPO gap at equal power 0.17 → 0.09 (confounded).
- **2026-12-09, videos reviewed** (`SUMMARY_E5.md`).
  - Arm flailing appears in the low-entropy actors (FastTD3, FastSAC entropy −29) and survives pose ×5.
  - RL-X FastTD3's target smoothing is 0.001, practically off.
  - Queued E5a (reward side, FastTD3-only pose ×12.5); E4d (smoothing 0.2) prepared in the same queue.
- **2026-12-10, E5a done.**
  - Pose cost 0.13 and power 210 W, both FastSAC level.
  - Jerk 0.044, unchanged vs E5. Push fall 0.56. Threshold 95 min.
  - eval_td3gait report bug (copied E5 evaluations merged into E2 FastTD3) fixed. Docs cleaned and moved to
    `docs/`.
- **2026-12-10, report.** Up to 15 pages including figures (user's decision; the course rules say 8–10 pages,
  see `REPORT_OUTLINE.md`).
