# PPO vs FastSAC vs FastTD3 for humanoid locomotion on the Unitree H2: outline (draft 2026-12-09)

Part A is a one-page summary to send to the professor ("what we will present"). Part B is the structure of the
written report (10-15 pages) and Part C the matching presentation. Part D lists the open decisions.
Numbers come from `SUMMARY_E5.md` (all experiments), `results/eval_e2/SUMMARY_E2.md` and `SUMMARY_E3_E4.md`.
Items marked [check] still need confirming before sending.

---

## Part A: Summary for the professor

**Title (working):** On-policy vs fast off-policy RL for humanoid locomotion: a controlled comparison on the
Unitree H2 in MuJoCo Playground.

**Motivation.** PPO with thousands of parallel simulated environments is the standard recipe for high-DoF humanoid
locomotion. Classic off-policy methods (SAC, TD3) reuse data better but have not scaled to massively parallel
simulation. Recent work (Seo et al. 2025, FastTD3/FastSAC; "sim-to-real humanoid locomotion in 15 minutes")
claims that off-policy methods adapted to large-scale parallel training (large batches, distributional critics,
high update ratios) learn humanoid walking faster than PPO. We test this claim on a robot that was not in their
study, the Unitree H2: it is available in the lab, which keeps sim-to-real possible later.

**Question.** With the same environment, the same action interface, the same evaluation and the same wall-clock
budget (3 h on one GPU), how do PPO, FastSAC and FastTD3 compare in
(i) time to a reliable walking policy,
(ii) robustness to pushes, and
(iii) gait quality and efficiency (power, smoothness, posture)?
How much of the answer depends on the reward?

**What we did.**
1. Built the H2 joystick locomotion task in MuJoCo Playground (MJX) and developed a walking reward with Brax PPO
   (Playground default → added feet terms, effort penalties).
2. Set up a fair protocol: one action interface for all algorithms (we fixed a bug that scaled FastSAC's actions
   wrongly), the same observations (asymmetric actor-critic), observation normalisation and actor size for all,
   each algorithm's published defaults (not tuned by us), a 3 h wall-clock cap, 2-3 seeds and one deterministic
   evaluator (100 seeded episodes, with and without pushes).
3. Experiments:
   - **E1/E2, main comparison.** Default PPO stalls under the effort penalties (they charge PPO for its own
     exploration noise). A PPO with a penalty curriculum ("strong PPO") fixes this.
   - **E3, reward without effort penalties.** All algorithms retrained.
   - **E5, stronger posture term.** All algorithms retrained.
   - (E4, mechanism tests: one setting of FastSAC or FastTD3 changed at a time.)

**Main findings so far.**
- **Speed.** FastSAC is the fastest to a reliable walking policy (~20 min vs ~60 min for strong PPO and
  ~90 min for FastTD3). Default PPO needs ~170 min.
- **Trade-off.** FastSAC is the most robust to pushes, and PPO is the most energy-efficient. No method is best on
  every metric: they sit on a robustness-vs-efficiency trade-off.
- **Reward sensitivity.** The reward moves all methods along that trade-off more than the choice of algorithm
  does. Removing the effort penalties makes all policies far more robust but costlier. The effort penalties hurt
  PPO in particular.
- **Gait quality.** FastSAC and PPO converge to similar, natural gaits. FastTD3 keeps a jerky gait with swinging
  arms even with a 5x stronger posture term. Low-entropy SAC shows the same arm swing, which points to the
  near-deterministic actor rather than the reward.

**Limitations.** 2-3 seeds; simulation only, flat terrain, no domain randomisation; one robot; defaults not tuned
for H2.

**Next.** We are testing FastTD3's gait directly, from the algorithm side and from the reward side. After that:
domain randomisation and the sim-to-sim/sim-to-real path.

---

## Part B: Report structure (target 12-14 pages + appendix)

| # | Section | Pages | Main content | Figures / tables |
|---|---|---|---|---|
| 1 | Introduction | 1 | motivation, question, contributions (3 bullets) | F1 H2 in sim |
| 2 | Background | 1.5-2 | PPO for legged robots; SAC/TD3; what "Fast" changes and why | T1 vanilla vs Fast |
| 3 | Environment and reward | 2 | H2 task, observations/actions, reward development | F2 reward evolution (stills) |
| 4 | Fair comparison protocol | 1.5 | what is matched, what cannot be, evaluation and metrics | T2 fairness checklist |
| 5 | Results | 4-5 | E1/E2 main, E3 reward without effort terms, E5 posture, (E4) | F3-F6, T3 |
| 6 | Discussion | 1-1.5 | trade-off, reward-algorithm coupling, gait, limitations | |
| 7 | Conclusion and next steps | 0.5 | DR, sim-to-sim, sim-to-real | |
| A | Appendix | - | hyperparameters, extra per-seed tables, video links | T4 hyperparameters |

### 1. Introduction
- PPO + massive parallel simulation is the de-facto standard for humanoids. Off-policy methods were the standard
  for sample efficiency but did not scale to it, and FastTD3/FastSAC claim to change that.
- Gap: their comparisons come from the proposers' own setups. We need an independent, controlled test on a new
  robot under the same environment, interface, budget and evaluator.
- Contributions:
  1. an H2 locomotion task for MuJoCo Playground;
  2. a fair comparison protocol and evaluator;
  3. results showing that the ranking is a trade-off and depends on the reward, with a mechanism for each
     algorithm's failure mode (PPO stall, FastTD3 gait).

### 2. Background
- **PPO** in legged locomotion: legged_gym/rsl_rl, Playground's Brax PPO. Strengths: throughput and stability.
  Weakness: sample efficiency.
- **SAC and TD3:** replay buffer, data reuse, maximum entropy (SAC) vs a deterministic actor with noise (TD3).
- **What FastTD3/FastSAC change, and why** (T1, one row per change): many parallel envs feeding the replay buffer;
  large batches; distributional C51 critic; LayerNorm; observation normalisation; high update-to-data ratio;
  optimiser settings (weight decay, beta2); exploration (mixed per-env noise for TD3; target entropy 0 for SAC).
- **Scope:** vanilla SAC/TD3 are not run. Justify this by citation, or by one sanity run (see Part D, decision 1).

### 3. Environment and reward
- **H2 in MuJoCo Playground (MJX):** model source, 29 actuated joints, PD control at 50 Hz, termination conditions.
  It follows the Playground humanoid joystick tasks [check: G1/H1 as template, what was written from scratch].
- **Observations:** actor 103-D (noisy proprioception, command, last action, gait phase). The critic is privileged
  (asymmetric actor-critic for all methods).
- **Actions:** a ∈ [-1, 1] maps to the PD target default + a·s_j.
- **Commands and perturbations:** velocity commands, random pushes 0.1-2.0 m/s, observation noise, no domain
  randomisation.
- **Reward development with Brax PPO** (one paragraph plus F2):
  - ppo01: Playground defaults;
  - ppo02: gait terms;
  - ppo03: feet orientation and distance, stance ratio, foot height, plus the effort terms action_rate, dof_acc
    and energy.
  - Frozen at ppo03 for all comparisons. Video: no heel kicking, more natural walk vs ppo01.

### 4. Fair comparison protocol
- **Matched** (T2):
  - environment, config and wrapper;
  - observations and asymmetric critic;
  - action interface (FastSAC action-scale bug fixed);
  - observation normalisation for all;
  - actor size 512-256-128;
  - discount 0.97;
  - one GPU (RTX 5070), one job at a time;
  - wall-clock budget including compilation (3 h), with env steps reported;
  - snapshot cadence;
  - 2-3 seeds.
- **Not matched, stated as such:**
  - hyperparameters are each method's published defaults (no tuning on H2);
  - critic architectures are inherent to each method;
  - FastTD3's replay buffer is reduced (GPU memory);
  - timeout handling differs between frameworks;
  - PPO's penalty curriculum (E2 onwards) is a PPO-only fix.
- **Evaluation:** deterministic policies; identical seeded episodes; 100 episodes per condition (no push, training
  pushes, fixed 1.0 m/s push, observation noise).
  - Metrics:
    - time and env steps to the threshold (≤ 5 % falls, vx error ≤ 0.35 m/s);
    - fall rate under pushes;
    - mean power;
    - jerk (rms joint-target change);
    - posture cost;
    - videos for qualitative gait.
  - Training returns are not used for comparison.

### 5. Results
- **5.1 Main comparison (E1 → E2).**
  - Learning curves vs wall-clock and vs env steps (F3).
  - E1: default PPO stalls (σ collapse; the effort penalty costs ∝ σ², shown by diagnostic D2).
  - E2: strong PPO with a penalty curriculum. Final table at 3 h (T3).
- **5.2 Reward without effort terms (E3).** All methods faster and much more robust, but more power and jerk.
  Trade-off plot E2 → E3 (F4).
- **5.3 Stronger posture term (E5).** Posture improves for all methods, with no PPO stall and a small robustness
  cost. Trade-off plot E2 → E5 (F5). FastTD3's arms still swing (F6, video strip).
- **5.4 Why do the methods differ? (E4, ~1 page or appendix)**
  - Halving FastSAC's data reuse changes only its sample efficiency.
  - A lower SAC entropy target reproduces the TD3-like arm swing.
  - Lowering FastTD3's noise stops learning.
  - E4d (TD3 target smoothing) and E5a (TD3-specific posture reward) are pending.

### 6. Discussion
- **Robustness vs efficiency.** There is no single winner; the reward chooses the operating point.
- **Reward-algorithm coupling.** Penalties on actions tax on-policy exploration (an effect of 2σ²), while
  state penalties (posture) do not. Reward design is not algorithm-neutral.
- **Gait quality.** The near-deterministic actor + critic in FastTD3 → swinging arms. This relates to Seo et al.
  needing an algorithm-specific reward.
- **Practical recommendation.** FastSAC for fast iteration; PPO when efficiency/smoothness matters
  [revise after E4d/E5a].
- **Limitations:**
  - few seeds;
  - one robot;
  - flat terrain;
  - no DR;
  - sim only;
  - defaults not tuned on H2;
  - single GPU (wall-clock rankings are hardware-dependent).

### 7. Conclusion and next steps
- Three-sentence answer to the question.
- Next:
  - domain randomisation with a model-mismatch evaluation;
  - Isaac sim-to-sim;
  - sim-to-real requirements (no base linear velocity in the observation, action delay);
  - longer budgets.

### Appendix
- T4 full hyperparameters per method (from `RESEARCH_TODO.md` section 2a).
- Per-seed results.
- List of videos.
- Experiment index (internal names E1-E5, D2 → report sections).

### Figure sources (already produced)
| Figure | File |
|---|---|
| F2 | `results/videos/walk_reward_feet_ppo01_vs_ppo03_strip.png` |
| F3 | `results/eval_e2/plots_max180min/` |
| F4 | `results/tradeoff/tradeoff.pdf` |
| F5 | `results/tradeoff/tradeoff_e5.pdf` |
| F6 | `results/videos/walk_e5_algos_strip.png`, `walk_e2_vs_e5_fasttd3_strip.png` |
| E4 | `results/tradeoff/tradeoff_e4.pdf` |

---

## Part C: Presentation (~12-15 slides, follows the report)

| Slide(s) | Content |
|---|---|
| 1 | title |
| 2 | motivation: PPO standard vs Fast off-policy claim |
| 3 | question |
| 4 | H2 task (video) |
| 5 | reward development (video ppo01 vs ppo03) |
| 6 | fairness protocol (one table) |
| 7 | evaluator and metrics |
| 8 | E1 PPO stall → curriculum (one plot) |
| 9 | E2 main result: curves + table |
| 10 | E3 trade-off plot |
| 11 | E5 trade-off plot + gait video |
| 12 | (E4 / TD3 gait mechanism) |
| 13 | takeaways |
| 14 | limitations and next steps |
| backup | hyperparameters, per-seed tables, extra videos |

---

## Part D: Open decisions

1. **Vanilla SAC/TD3: run them or not?**
   - Recommendation: do not run a full experiment. Cite the FastTD3/FastSAC papers, which show that the vanilla
     methods do not learn humanoid locomotion with massively parallel simulation in comparable time.
   - Add one cheap sanity run (RL-X `sac`, 1 seed, same 3 h cap) only if the professor asks or a reviewer would
     ask. It turns the claim into our own data point for ~3 h of GPU time.
   - Do not run an ablation tree of each Fast ingredient: it is out of scope.
2. **E4 in or out?**
   - Recommendation: in, as a short mechanism section (or appendix if pages are tight). It is what supports the
     gait explanation in the discussion, and it gets stronger once E4d/E5a are done.
3. **PPO curriculum asymmetry:** confirm with the professor that a PPO-only curriculum is acceptable as
   "strong PPO". The alternative is to report E1 (defaults) and E2 side by side, which the outline already does.
4. **Seeds:** whether 2-3 seeds are enough for the report (fine for a project report; a paper needs 5).
