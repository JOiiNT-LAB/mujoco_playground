# PPO vs FastSAC vs FastTD3 for humanoid locomotion on the Unitree H2: report outline (updated 2026-12-10)

Parts:
- Part A: pointer to the professor summary.
- Part B: structure of the written report (up to 15 pages including figures), plus the course requirements.
- Part C: the matching presentation.
- Part D: open decisions.

Numbers come from `SUMMARY_E5.md` (all experiments), `SUMMARY_E2.md` and `SUMMARY_E3_E4.md` (all in `docs/`).
The setup and hyperparameter tables are in `RESEARCH_TODO.md` sections 1–3.

---

## Part A: Summary for the professor

The sent version is `outline_project.md` (the user's shortened version of the earlier draft, which is kept in
`docs/backup_2026-12-10/REPORT_OUTLINE.md`). Its open fixes (2026-12-09 review):
- PPO is Brax PPO, not RL-X;
- seeds are 2–3, not 3;
- 3 h is a budget, not convergence;
- "non-PPO tuned reward" should be E5a/E4d.

---

## Part B: Report structure (up to 15 pages including figures, plus appendix)

Course requirements (NNDL project rules), each mapped to a section:
- **Title page:** course name, project title, optional picture, delivery date, authors with student ID and email.
- **Application** → section 1. **Network types** (actor/critic MLPs, C51 critics) → sections 2 and 4.
- **Language and framework:** Python, JAX/Flax, Brax, RL-X, MuJoCo Playground (MJX) → section 4.
- **"Dataset":** in RL, the simulated environment, commands and perturbations, and the seeded evaluation
  episodes; no augmentation → sections 3 and 4.
- **All hyperparameters:** appendix T4.
- **Metrics:** section 4.
- **Experiments:** section 5.
- **Code:** not in the report. It goes in a separate folder; delivery is one `.zip` named with the surnames and a
  short project name.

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
  It is an H2 port of the Playground G1 joystick task (`_src/locomotion/h2/{joystick,model}.md`).
  - Robot: menagerie fork, feet-only collisions; head held at the keyframe pose.
  - Per-joint action scale 0.25 × effort/kp, foot sites at the sole, orientation target [0, 0, 1].
  - A rough-terrain scene also exists.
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
  - E5a (TD3-specific posture reward, done) brings pose cost and power to FastSAC's level, but not the jerk.
  - E4d (TD3 target smoothing) is pending.

### 6. Discussion
- **Robustness vs efficiency.** There is no single winner; the reward chooses the operating point.
- **Reward-algorithm coupling.** Penalties on actions tax on-policy exploration (an effect of 2σ²), while
  state penalties (posture) do not. Reward design is not algorithm-neutral.
- **Gait quality.** The near-deterministic actor + critic in FastTD3 → swinging arms. This relates to Seo et al.
  needing an algorithm-specific reward.
- **Practical recommendation.** FastSAC for fast iteration; PPO when efficiency/smoothness matters
  [revise after E4d].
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
- T4 full hyperparameters per method (from `RESEARCH_TODO.md` section 1).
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
| E5a | `results/eval_td3gait/plots_max180min/`; video still to make (`commands.md` section 7) |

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
     gait explanation in the discussion. E5a is done; it gets stronger once E4d is done.
   - E5a is a FastTD3-only reward, so present it as "algorithm-specific reward tuning" (as Seo et al. do), not as
     part of the same-reward comparison.
3. **PPO curriculum asymmetry:** confirm with the professor that a PPO-only curriculum is acceptable as
   "strong PPO". The alternative is to report E1 (defaults) and E2 side by side, which the outline already does.
4. **Seeds:** whether 2-3 seeds are enough for the report (fine for a project report; a paper needs 5).
