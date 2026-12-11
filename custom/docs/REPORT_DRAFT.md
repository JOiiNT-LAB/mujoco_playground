<!--
Draft text for chapters 3 and 4 (2026-12-10). The original outline bullets are in
backup_2026-12-10/REPORT_DRAFT.md.before_ch3_4; the version before the review pass of 2026-12-10 is in
backup_2026-12-10/REPORT_DRAFT.md.before_review_ch3_4. [TODO: ...] marks places to expand or decide,
[check] marks facts to verify against the cited paper. Equations are LaTeX ($...$), ready for the .tex version.
Sources: mujoco_playground/_src/locomotion/h2/{joystick.py,joystick.md,model.md}, configs/h2_ppo03_fast.json,
RESEARCH_TODO.md sections 1-3, SUMMARY_E2.md section 1, scripts/snapshot_models.sh.
2026-12-11: tables and details not needed in the main text moved to REPORT_APPENDIX.md (Appendix A);
previous version: backup_2026-12-10/REPORT_DRAFT.md.before_appendix_split.
-->

## 3. Environment, task and reward

Our objective is to compare on-policy and off-policy RL algorithms on a task that is representative of state-of-the-art humanoid locomotion work: velocity-commanded ("joystick") walking of a full-size humanoid with many actuated degrees of freedom, trained in a massively parallel GPU simulator. This chapter describes the robot model used in simulation, the joystick task, the observation and action spaces, and the reward we selected. All of these are shared by every algorithm to make the comparison as fair as possible.

### 3.1 The Unitree H2 in MuJoCo Playground

We use the Unitree H2 [cite], a 1.8 m humanoid with a mass of around 75.6 kg and 31 actuated joints. We chose it because it is available in our lab, which makes a later sim-to-real transfer possible. As simulation environment we use MuJoCo Playground [cite], a recent RL framework built on top of MuJoCo MJX [cite], which provides robot models and tasks for training RL policies with massively parallel GPU simulation. It natively includes joystick locomotion tasks for the smaller Unitree G1 and Booster T1 humanoids, but not for the recently released H2. We therefore first ported the G1 joystick task to the H2 robot. Since an official MuJoCo model of the H2 that is complete enough is not yet available, we put together the closest version to the real robot from several sources:
- The main model was built from Unitree's MJCF for kinematics, inertias, joint ranges, torque limits, armature
  and friction loss, and from its URDF for the pelvis inertia, which the MJCF lacks.
- The PD gains and the default standing posture ("knees-bent") come from Unitree's `unitree_rl_mjlab` [cite] H2 configuration.
- As in the G1 task, collisions are restricted to the feet and the floor (plus hand-thigh and foot-foot contacts
  for termination and penalty terms), to keep the MJX simulation fast.

The policy controls 29 joints (legs, waist and arms), while the two head joints are held at the default pose, consistent with the other Playground humanoid environments. Table 1 summarizes the H2 model, and Figure 1 shows it in the simulation environment.

Compared with the G1, the H2 is about 2.2 times heavier, so gains, action scales and the force-dependent reward terms had to be adapted (Appendix A.1).

**Table 1: H2 model used in this work.**

| Property | Value |
|---|---|
| Mass / joints | 75.6 kg / 31 (29 controlled by the policy, head fixed) |
| Controlled joints | per leg: hip pitch/roll/yaw, knee, ankle pitch/roll (6 $\times$ 2); waist yaw/roll/pitch (3); per arm: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw (7 $\times$ 2) |
| PD gains kp / kd | hips and knees 200 / 4; waist 150 / 3; ankles and arms 40 / 2; wrist pitch/yaw 20 / 1 |
| Simulation / control rate | 500 Hz physics (MJX, JAX backend) / 50 Hz policy |
| Contacts | foot-floor, foot-foot, foot-shin, hand-thigh |
| Episode | up to 1000 control steps (20 s) |

**Figure 1: the H2 model in its default standing configuration inside the MuJoCo Playground environment.**

### 3.2 The joystick locomotion task

The chosen task is to learn to walk while following a commanded velocity, a classical humanoid locomotion capability that is shipped with commercial Unitree humanoids, which can be steered with a joystick. The command specifies the horizontal linear velocity of the pelvis, expressed in the pelvis frame, and its yaw rate. The simulator measures both with velocity and gyroscope sensors at the pelvis IMU site. As we use classical RL with manual reward shaping instead of imitation learning or motion tracking, the walking behaviour is defined only by the task structure and the reward (Section 3.4).

At the start of each episode, a velocity command $c = (v_x^{cmd}, v_y^{cmd}, \omega_z^{cmd})$ is sampled uniformly and held for 10 s (500 control steps), after which it is resampled:
- forward speed $v_x^{cmd} \in [-1.0, 1.5]$ m/s;
- lateral speed $v_y^{cmd} \in [-0.5, 0.5]$ m/s;
- yaw rate $\omega_z^{cmd} \in [-1, 1]$ rad/s.

The selected ranges cover human walking speeds in the plane and exclude motions such as running, which would require a different task structure. With probability of 10 % the whole velocity command is set to zero, so that the robot also learns to stand still. To learn a natural walking pattern, a standard periodic gait clock (phase $\phi$, with a frequency sampled per episode in [1.0, 1.5] Hz, a typical human stepping range) provides a reference swing trajectory for the feet. While the command is zero the clock is frozen, so that the robot can stand still instead of stepping in place to follow the phase.

An episode ends early (**termination**) if:
- the torso tilts by more than 90$^\circ$, i.e. the robot has fallen;
- the two feet touch each other, or a foot hits the shin of the other leg;
- the simulation becomes numerically unstable (NaN state).

Otherwise, the episode is truncated and reset at the 20 s limit. Because the torso tilt condition only detects a robot lying on the ground, the evaluation adds a stricter fall criterion based on the pelvis height (Section 4.5).

To obtain robust walking policies, training includes three kinds of **perturbation**:
- **random pushes:** every 5-10 s, a velocity change of 0.1-2.0 m/s in a random horizontal direction is added directly to the pelvis (floating-base) velocity, i.e. an instantaneous change in momentum (impulse);
- **observation noise:** additive uniform noise on all proprioceptive observations, to mimic real sensors (Table 2);
- **randomized initial state:** base position offset of $\pm 0.5$ m, random yaw, base linear and angular velocities in $\pm 0.5$ (m/s, rad/s), and each joint's default angle multiplied by a factor drawn from U(0.5, 1.5), i.e. up to $\pm 50$ % of the default angle (joints whose default angle is zero are not perturbed).

We explicitly do not use domain randomization of the physical parameters in the experiments reported here (see Chapter 7). Finally, the training environment is a flat terrain without obstacles, with a foot-floor friction coefficient of 0.6 (typical of dry indoor surfaces).

### 3.3 Observations and actions

**Observations**.
We use an asymmetric actor-critic setup [cite Pinto et al. 2018] for all algorithms, a standard recipe for robust sim-to-real locomotion policies. The actor receives only quantities that the real robot can measure from proprioception, with added noise, while the critic additionally receives the noise-free values and privileged simulator state. The noise scales are the defaults of the Playground G1 joystick task, and noise is added as $\tilde{o}_i = o_i + n_i\,\epsilon_i$, with $\epsilon_i \sim \mathcal{U}(-1,1)$ and $n_i$ the noise scale. Table 2 lists the observations of actor and critic.

**Table 2: Observations for actor and critic networks.**

| Input | Dim. | Actor | Critic |
|---|---|---|---|
| pelvis linear velocity (noise 0.1) | 3 | $\checkmark$ | $\checkmark$ (+ noise-free) |
| pelvis angular velocity, gyro (noise 0.2) | 3 | $\checkmark$ | $\checkmark$ (+ noise-free) |
| gravity direction in the pelvis frame, IMU (noise 0.05) | 3 | $\checkmark$ | $\checkmark$ (+ noise-free) |
| velocity command | 3 | $\checkmark$ | $\checkmark$ |
| joint positions $-$ default pose (noise 0.03) | 29 | $\checkmark$ | $\checkmark$ (+ noise-free) |
| joint velocities (noise 1.5) | 29 | $\checkmark$ | $\checkmark$ (+ noise-free) |
| previous action | 29 | $\checkmark$ | $\checkmark$ |
| gait phase (cos, sin of both feet) | 4 | $\checkmark$ | $\checkmark$ |
| accelerometer, global angular velocity (3 + 3), root height (1) | 7 | | $\checkmark$ |
| actuator forces (29), foot contacts (2), foot velocities (6), feet air time (2) | 39 | | $\checkmark$ |
| **total** | | **103** | **216** |

We note that the pelvis linear velocity, an actor observation, is not directly measurable on the real robot. We keep it because it is part of the Playground G1 task, and because on hardware it is commonly replaced by a state estimator [cite, e.g. Bloesch 2013]. We have not tested our policies without it so we explicitly list this as a sim-to-real limitation (see Chapter 7). 

**Actions.** The policy outputs an action $a \in \mathcal{A} = [-1, 1]^{29}$, which is mapped to PD position targets around the default joint position:
$$ q_j^{target} = q_j^{default} + s_j \, \mathrm{clip}(a_j, -1, 1), \qquad s_j = 0.25 \, \frac{\tau_j^{max}}{k_{p,j}} $$
- The per-joint scale $s_j$ is taken from `unitree_rl_mjlab`. A full action $|a_j| = 1$ moves the target by $s_j$, which at rest makes the PD controller apply $k_{p,j} s_j = 0.25\,\tau_j^{max}$, a quarter of the joint's torque limit. Scaling by $\tau_j^{max}/k_{p,j}$ gives every action dimension a comparable weight, even if the PD gains differ by a factor of 10 between joints.
- The PD controllers then produce the joint torques at 500 Hz to follow the target joint positions.
- All three algorithms use exactly this action interface (Section 4.2).

### 3.4 Reward

The reward is a weighted sum of $K$ terms, scaled by the control period $\Delta t = 0.02$ s, so that the episode return does not depend on the control frequency:
$$ r_t = \Delta t \sum_{k=1}^{K} w_k \, r_k(s_t, a_t). $$
We started from the default reward of the Playground G1 task and adapted it to the H2 in three stages, using PPO as the reference algorithm (Table 3). The final reward is therefore tuned for PPO, which biases the comparison towards the on-policy baseline and makes our estimate of the off-policy performance more conservative.

**Table 3: Reward development, each stage adds to the previous one (details in Table A.1).**

| Stage | Main changes | Effect |
|---|---|---|
| ppo01 | Playground G1 reward, effort terms off | walks; high power, jerky joints, heel kicking |
| ppo02 | stance phase in the foot-height reference, foot orientation, effort terms | calmer gait, lower power |
| ppo03 (final) | commands up to 1.5 m/s, pushes up to 2 m/s, min. foot distance, clock frozen at zero command | more robust, no foot crossing, stable standing |

The final reward, *ppo03*, is used as baseline for all algorithms unless stated otherwise. Its terms, grouped by objective, are listed in Table A.2 (Appendix A). While more terms could be added, the tuning process is quite tedious, which clearly illustrates a downside of manual reward shaping for any task beyond simple walking.

<!-- check wheter to keep, remove or move later on -->
Beyond the standard tracking, orientation, posture, gait and termination terms, the effort terms turn out to be central to the results. A penalty on the action rate also charges a stochastic policy for its own exploration noise: for Gaussian actions with mean $\mu$ and standard deviation $\sigma$, drawn independently at each step,
$$ \mathbb{E}[(a_t - a_{t-1})^2] = (\mu_t - \mu_{t-1})^2 + 2\sigma^2, $$
so a stochastic policy pays for its own exploration in the objective it optimizes.
- PPO responds by shrinking $\sigma$, which can stall learning (Section 5.1).
- TD3's deterministic actor is optimized at its mean action, so the $2\sigma^2$ term does not enter its objective.
- FastSAC pays it too, but its automatic entropy temperature holds the policy entropy at the target, so its
  exploration cannot collapse.

[TODO: Figure F2, photo strip ppo01 vs ppo03 (`results/videos/walk_reward_feet_ppo01_vs_ppo03_strip.png`).]

---

## 4. Algorithms, implementations and comparison protocol

Our objective in this chapter is to explain how we made the comparison as controlled as possible. Everything except the learning algorithm is designed to be identical, and we state explicitly where something cannot be identical (for example the critic architecture, which is part of each method). Sections 4.1-4.3 describe the training details (implementations, matched settings, budget); Sections 4.4-4.5 describe how the trained policies are evaluated and compared.

### 4.1 Algorithms and implementations

As introduced in Chapter 2, we compare three model-free actor-critic RL algorithms: PPO (on-policy), and SAC and TD3 (off-policy) in their "Fast" variants for massively parallel simulation [cite Seo et al. 2025a, 2025b].
- **PPO:** we use the Brax PPO [cite] implementation that MuJoCo Playground provides for its humanoid joystick tasks (G1, T1), with its default hyperparameters, changing only the number of training steps and evaluations.
- **FastSAC and FastTD3:** we use the JAX implementations from the RL-X framework [cite Bohlinger], with their default hyperparameters, which follow Seo et al. [cite].

<!-- We do not run the classic SAC and TD3, as their limitations in this setting are the motivation for the Fast variants and are documented by Seo et al. [cite] [TODO: decide: cite only, or one sanity run]. All hyperparameters are listed in Table 4.
 -->

All hyperparameters are listed in Table 4.

**Differences from the published setups.** Our setup follows the published recipes, with a few differences that come from the platform and from the goal of a shared comparison, rather than from tuning:
- *Simulator and hardware:* MJX on a single RTX 5070, instead of IsaacLab/MJWarp on an RTX 4090. Fewer parallel environments and a smaller replay buffer (2048 steps per environment) fit in our GPU memory, which mainly reduces the data diversity of the off-policy methods.
- *Reward:* one shared, PPO-tuned reward (Section 3.4), instead of a short, algorithm-specific reward. This is intentional, as tuning the reward per algorithm would confound the comparison (studied separately in Section 5.x).
- *Action interface:* actions in $[-1, 1]$ scaled per joint for all algorithms (Section 3.3), while Seo et al. scale the policy output to the joint limits [check].
- *Hyperparameters:* RL-X's FastSAC follows the "15 minutes" recipe [Seo 2025b], while its FastTD3 follows the original FastTD3 paper [Seo 2025a] (e.g. weight decay 0.1 instead of 0.001, batch 32768 instead of 8192) [check]; we keep both as provided.

We expect these differences to affect absolute numbers (e.g. training times) more than the ranking of the algorithms, which is the object of this study.

**Table 4: Algorithm settings (defaults of each implementation unless marked $^\dagger$).**

| | PPO (Brax) | FastSAC (RL-X) | FastTD3 (RL-X) |
|---|---|---|---|
| Parallel environments | 8192 | 1024 | 1024 |
| Data per update | 8192 $\times$ 20-step rollout | replay buffer 2.1M (2048 per env $^\dagger$) | replay buffer 2.1M (2048 per env $^\dagger$, default 10240) |
| Batch / minibatch | 32 minibatches $\times$ 4 epochs | 8192 | 32768 |
| Updates per 1024 new transitions | ~0.8 | 8 critic, 2 actor | 2 critic, 1 actor |
| Reuse of each transition | ~4$\times$ | ~64$\times$ | ~64$\times$ |
| Actor | MLP 512-256-128, tanh-Gaussian, state-dependent $\sigma$ | MLP 512-256-128, tanh-Gaussian, $\log\sigma \in [-5, 0]$ | MLP 512-256-128, deterministic (tanh) |
| Critic | V: MLP 512-256-128 | 2 $\times$ Q, C51 101 atoms in $[-20, 20]$, 768-384-192, LayerNorm, average of the two | 2 $\times$ Q, C51 101 atoms in $[-10, 10]$, 1024-512-256, minimum of the two (clipped double-Q) |
| Optimizer | Adam, lr 3e-4, grad. clip 1.0 | AdamW, lr 3e-4, wd 0.001, $\beta_2$ 0.95 | AdamW, lr 3e-4, wd 0.1 |
| Discount $\gamma$ | 0.97 | 0.97 | 0.97 |
| Other | clip 0.2, GAE $\lambda$ 0.95, entropy coef. 0.005 | $\tau$ 0.125, $\alpha_0$ 0.001 (auto), target entropy 0 | $\tau$ 0.1, exploration $\sigma$ ~ U(0.001, 0.4) per env, target smoothing $\sigma$ 0.001 (clip 0.5) |
| Observation normalisation | yes | yes | yes |
| Throughput (one RTX 5070) | ~30k steps/s | ~13.5k steps/s | ~11k steps/s |
| Env steps in 3 h | ~330M | ~145M | ~115M |

$^\dagger$ The replay buffer is set to 2048 transitions per environment for both off-policy methods, limited by our own GPU memory.

### 4.2 Fair comparison choices

Table 5 lists what we kept identical across algorithms, and the differences that remain.

**Table 5: Matched and unmatched elements across algorithms.**

| Matched (identical for all algorithms) | Not matched (stated as limitations) |
|---|---|
| environment, reward config and Brax episode wrapper (auto-reset, 20 s limit) | hyperparameters: each method's published defaults, none tuned by us on the H2 |
| simulator backend (MJX, JAX) and GPU (one RTX 5070, one job at a time) | critic architecture (part of each method) |
| observations, asymmetric actor-critic inputs | number of parallel environments (8192 vs 1024, each method's default) |
| action interface, including the clip to $[-1, 1]$ | replay buffer 2048/env (GPU memory limit) |
| actor network size 512-256-128, observation normalization | handling of time-outs (see below) |
| discount 0.97 | PPO-only penalty curriculum (Section 5.1) |
| wall-clock budget, checkpoint schedule, evaluation | frameworks (Brax vs RL-X) |

**Action interface.** To match the action interface:
- We changed the declared action bounds of the RL-X H2 adapter to $[-1, 1]$, so that all three algorithms act through the same interface;
- The MuJoCo (CPU) adapter used for evaluation was also matched to clip actions at $[-1, 1]$.
- The original setup of Seo et al. [cite], with bounds at the joint limits, is a possible ablation that was not tested.

**Time-outs.** Episodes that reach the 20 s limit are truncated, not failed. Brax PPO excludes these steps from bootstrapping, while RL-X bootstraps them from the first state of the next episode; this affects at most 0.1 % of the transitions and, if anything, handicaps the off-policy methods [cite Sabatini 2026, check].

**Baseline choice for PPO.** We use Brax PPO with Playground's tuned settings as the PPO baseline, instead of RL-X's own PPO, which failed on our reward through a collapse of its exploration noise (Section 3.4; details in Appendix A.3). Using the weaker PPO implementation would have favoured the off-policy methods; with the stronger one, the comparison is again conservative for them.

### 4.3 Training budget and wall-clock efficiency

All algorithms are trained for the same **wall-clock time of 3 h**, measured from training launch (including JIT compilation), on the same GPU with nothing else running. We chose 3 h empirically, as it proved to be enough time for all algorithms to reach a reliably walking policy. Wall-clock time is the main comparison axis, because massively parallel simulation has made environment steps cheap, so a user mostly cares about GPU time rather than transitions. We also report metrics against the environment steps, so that results can be read both per unit of time (**wall-clock efficiency**) and per transition (**sample efficiency**). Off-policy methods are expected to be more sample-efficient by construction, since they reuse each transition many times, so a sample-efficiency comparison is less informative here. However, in a setting such as RL on real hardware, this priority would be reversed since every interaction costs time and safety risk.

Training snapshots of policies are saved during each run, with a frequency set by each framework:
- Brax (PPO) saves checkpoints natively at a fixed step interval, every ~10M steps (~5.5 min).
- RL-X (FastSAC, FastTD3) overwrites a single model file, so an external script copies it every 10 min.
- The **final policy** evaluated at 3 h is the last snapshot at or before 180 min (Appendix A.3).

### 4.4 Evaluation protocol

Training returns, often used in the literature to compare policies [cite], are not comparable across algorithm implementations or reward variants, as they sum differently weighted terms, include each algorithm's own exploration noise, and are logged from different episodes in Brax and RL-X (Appendix A.4). We therefore evaluate every saved policy separately:
- in the native MuJoCo simulator (CPU) instead of MJX, which also serves as a first sim-to-sim transfer test;
- with the **deterministic** policies (mean action), as it would be deployed;
- on **identical seeded episodes**: the same initial states, commands and push times/directions for every policy.

**Conditions and number of episodes.** Policies are evaluated without pushes, with the training pushes, both again with observation noise and random start states ("noisy"), and in a push sweep with fixed push speeds of 0.5-2.5 m/s every 5-10 s (Table A.3). Training snapshots are evaluated on 50 episodes per condition, final policies on 100 episodes per condition, which gives a standard error of the fall rate of at most 5 percentage points (Appendix A.4).

**Seeds.** Each configuration of the main comparison is trained with 3 seeds (ablations with 2 seeds are marked in the tables). We report the mean over seeds and the range.

### 4.5 Evaluation criteria and metrics

In humanoid RL a single number typically cannot capture a good walking policy, so we compare the algorithms along five criteria, each answering one question about the trained policies (metric definitions in Table A.4). The first criterion evaluates the training process of the policy, while the other four consider the final policy at the end of the 3 h budget.

1. **Learning efficiency:** how fast does each algorithm reach a robust and usable walking policy? We choose as main metric the *time to threshold*: the first policy snapshot that walks reliably (fall rate $\leq$ 5 % and rms $v_x$ error $\leq$ 0.35 m/s, no pushes, empirically chosen), reported in minutes (primary, wall-clock time) and environment steps (secondary, sample efficiency). It is complemented by learning curves of the deterministic snapshot evaluations (survival and tracking error vs time and vs steps) and by the training-log curves of the velocity-tracking reward and episode length. Both the tracking reward and episode length do not depend on the reward weights or total sum, so their curves can be compared across reward variants (note: tracking reward is recorded with exploration noise and is therefore only indicative).
2. **Task performance:** how well does the final policy do the task it was trained for? Fall rate (an episode counts as a fall if it terminates or the pelvis drops below half its initial height) and velocity-tracking errors without pushes, with and without observation noise.
3. **Robustness:** how well does it reject disturbances? Fall rate with training pushes, and the push sweep, which shows how the fall rate grows with the push speed and where each policy breaks.
4. **Motion quality and effort:** would the policy be suitable for hardware? Mean mechanical power, cost of transport, joint-target change per step ("jerk", a proxy for actuator stress and vibration) and posture cost (the pose term of the reward, from the training logs).
5. **Gait and feet (secondary):** heel and toe height and foot tilt, which detect foot behaviour that is unsafe on hardware (heel kicking, landing on the foot edge).

These quantitative criteria are complemented by a **qualitative** comparison from videos rendered on predefined walking courses: *walk*, *walk with pushes*, and *stand with pushes*. All policies run on identical commands and pushes, so that differences in gait (e.g. arm swing, foot placement) can be seen side by side.

<!-- Criteria 2-4 often conflict: a policy can survive more pushes by stepping more aggressively, at a higher power and jerk. We therefore report them together, per algorithm, in the result tables, and summarise the main trade-off (push robustness vs power and jerk) in a trade-off figure [TODO: Figure, `results/tradeoff/`]. -->
