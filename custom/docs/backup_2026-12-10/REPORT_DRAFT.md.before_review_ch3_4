<!--
Draft text for chapters 3 and 4 (2026-12-10). The original outline bullets are in
backup_2026-12-10/REPORT_DRAFT.md.before_ch3_4. [TODO: ...] marks places to expand or check.
Equations are written as LaTeX ($...$), so they can be copied into the .tex version.
Sources: mujoco_playground/_src/locomotion/h2/{joystick,model}.md, RESEARCH_TODO.md sections 1-3,
SUMMARY_E2.md section 1, configs/h2_ppo03_fast.json.
-->

## 3. Environment, task and reward

Our objective is to compare on-policy and off-policy RL algorithms on a task that is representative of state-of-the-art humanoid locomotion work: velocity-commanded ("joystick") walking of a full-size humanoid with many actuated degrees of freedom, trained in a massively parallel GPU simulator. This chapter describes the robot model used in simulation, the task, the observation and action spaces, and the reward we selected. All of them are shared by every algorithm to make the comparison as fair as possible.

### 3.1 The Unitree H2 in MuJoCo Playground

We use the Unitree H2 [cite], a 1.8 m humanoid with a mass of around 75.6 kg and 31 actuated joints. We chose it because it is available in our lab, which makes a later sim-to-real transfer possible. As simulation environment we use MuJoCo Playground [cite], a recent RL framework built on top of MuJoCo MJX [cite] which provides several robot models and tasks to train using RL policies and massively parallel GPU compute. It natively provides joystick locomotion tasks for the smaller Unitree G1 and Booster T1 humanoids, but not for the recently released H2. We therefore first ported the G1 joystick task to the H2. Since a unified model for the H2 in MuJoCo is not yet officially provided, we put together the closest version for a sim-to-real comparison in various steps:
- The main model was built from Unitree's MJCF for kinematics, inertias, joint ranges, torque limits, armature
  and friction loss, and from its URDF for the pelvis inertia, which the MJCF lacks.
- The PD gains and the default standing posture ("knees-bent") come from Unitree's `unitree_rl_mjlab` H2 configuration.
- As in the G1 task, collisions are restricted to the feet and the floor (plus hand-thigh and foot-foot contacts
  for termination and penalty terms), to keep the MJX simulation fast.

The policy is chosen to control 29 joints (legs, waist and arms), while the two head joints are held at the default pose, consistent with other Playground humanoid environments. Table 1 summarizes the H2 model, with a screenshot of the model in the simulation environment in Figure 1.

[TODO: one sentence on what differs from G1: heavier robot (2.2× G1), tilted hip-pitch axis, sole-level foot
sites; and that the reward scales therefore had to be revisited, see 3.4.
Maybe add comments on episode and Hz]

**Table 1: H2 model used in this work.**

| Property | Value |
|---|---|
| Mass / joints | 75.6 kg / 31 (29 controlled by the policy, head fixed) |
| Controlled joints | per leg: hip pitch/roll/yaw, knee, ankle pitch/roll (6 × 2); waist yaw/roll/pitch (3); per arm: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw (7 × 2) |
| PD gains kp / kd | hips and knees 200 / 4; waist 150 / 3; ankles and arms 40 / 2; wrist pitch/yaw 20 / 1 |
| Simulation / control rate | 500 Hz physics (MJX, JAX backend) / 50 Hz policy |
| Contacts | foot-floor, foot-foot, foot-shin, hand-thigh |
| Episode| up to 1000 control steps (20 s) |

**Figure 1: the H2 model used in its default standing configuration inside the MuJoCo Playground environment.**

### 3.2 The joystick locomotion task

The task chosen is to learn walking while following a commanded velocity ([TODO] of the torso, pelvis or what and how is it computed?), a classical humanoid locomotion capability actually shipped with Unitree humanoids, which can be walked around with a provided joystick. As we are using classical RL based on manual reward-shaping instead of imitation learning or motion tracking, the walking task and reward (Section 3.4) drive the policy to a successful behavior via a set of objectives and metrics. 

First of all, at the start of each episode, a velocity command $c = (v_x^{cmd}, v_y^{cmd}, \omega_z^{cmd})$ is sampled uniformly and held for up to 10 s, after which it is resampled:
- forward speed $v_x^{cmd} \in [-1.0, 1.5]$ m/s;
- lateral speed $v_y^{cmd} \in [-0.5, 0.5]$ m/s;
- yaw rate $\omega_z^{cmd} \in [-1, 1]$ rad/s.

Speed ranges are chosen to match human walking speed in planar directions, but don't allow running, which would require a different task structure. With probability 0.1 the command is zero, so the robot must also learn to stand still. To induce natural walking, a periodic gait clock (phase $\phi$, with frequency sampled per episode in [1.0, 1.5] Hz, a typical human range) provides a reference swing trajectory for the feet. While the command is zero, the clock is frozen so that the robot can stand still without trying to match the phase.

The termination conditions for each episode of the task, as in the locomotion literature, are:
- limit of 20 s reached (best case)
- the torso rotates more than a certain angle (robot is falling);
- the two feet touch each other, or a foot hits the other leg's shin.
- [TODO] what about the hand collision mentioned previously?

To obtain robust walking policies, training includes three kinds of perturbation:
- random pushes: a velocity change of 0.1–2.0 m/s in a random horizontal direction, every 5–10 s; [TODO] how is it added to the the model, as command or actually changing its velocity of the pelvis?
- additive uniform observation noise, to simulate real sensor readings;
- a randomized initial state: base position and yaw, and joint positions scaled by U(0.5, 1.5) (what is this scale?).

We explicitly do not use domain randomization of the physical parameters in the experiments reported here (see Chapter 7). Finally, the training environment is a flat terrain with no obstacles and chosen friction coefficient 0.6 (typical indoor dry surfaces).

### 3.3 Observations and actions

We use an asymmetric actor-critic setup [cite Pinto et al. 2018] for all algorithms, a standard recipe for robust sim-to-real locomotion policies. The actor receives only quantities that the real robot can measure from proprioception, with added noise, while the critic receives additional privileged simulator state. Noise levels are uniform at the scale given, and where kept at the default Playground joystick values. Table 2 summarizes the observations (for both actor and critic).

We note that the actor's pelvis linear velocity is actually not directly measurable on the real robot. It is kept here as also used in the Playground G1 task, and is listed as a sim-to-real limitation in Chapter 7.

[TODO] explain why we used this sim to real discrepancy, and would it work without?

**Table 2: Observations.** Noise is uniform, at the scale given.

| Input | Dim. | Actor | Critic |
|---|---|---|---|
| pelvis linear velocity (noise 0.1) | 3 | ✓ | ✓ (+ noise-free) |
| pelvis angular velocity, gyro (noise 0.2) | 3 | ✓ | ✓ (+ noise-free) |
| gravity direction in the pelvis frame, IMU (noise 0.05) | 3 | ✓ | ✓ (+ noise-free) |
| velocity command | 3 | ✓ | ✓ |
| joint positions − default pose (noise 0.03) | 29 | ✓ | ✓ (+ noise-free) |
| joint velocities (noise 1.5) | 29 | ✓ | ✓ (+ noise-free) |
| previous action | 29 | ✓ | ✓ |
| gait phase (cos, sin of both feet) | 4 | ✓ | ✓ |
| accelerometer, global angular velocity, root height | – | | ✓ |
| actuator forces, foot contacts, foot velocities, feet air time | – | | ✓ |
| **total** | | **103** | [TODO: dim.] |

[TODO] why is there still ambiguity on what the privileged critic state is an its dimensions?

**Actions.** The policy outputs and action $a \in [-1, 1]^{29} = \mathcal{A}$ in the joint action space, which is then mapped to PD position targets around the default pose through a standard incremental joint action interface:
$$ q_j^{target} = q_j^{default} + s_j \, \mathrm{clip}(a_j, -1, 1), \qquad s_j = 0.25 \, \frac{\tau_j^{max}}{k_{p,j}} $$
- The per-joint scale $s_j$, taken from `unitree_rl_mjlab`, is proportional to the ratio between the max joint torque and the motor P gain (EXPLAIN why) It ranges from 0.12 rad (ankle roll) to 0.45 rad (hips and knees), so that a unit action corresponds to roughly a quarter of the joint's torque limit.
- The PD controllers then produce the torques at 500 Hz to follow the reference joint positions.
- All three algorithms use exactly this action interface (Section 4.2).

### 3.4 Reward

The reward is a weighted sum of $K$ terms, scaled by the control period $\Delta t = 0.02$ s:
$$ r_t = \Delta t \sum_{k=1}^{K} w_k \, r_k(s_t, a_t). $$
We started from the default reward of the Playground G1 task and adapted it to the H2 environment in three stages, using PPO as the reference algorithm (Table 3). This means selecting a PPO-tuned reward and thus favoring the comparison towards on-policy RL for a conservative estimate of the off-policy performance.

**Table 3: Reward development.** Each stage adds to the previous one.

| Reward Stage | Changes | Motivation / observed effect |
|---|---|---|
| ppo01 | Playground G1 reward; effort terms set to 0 (with G1's values the H2 learned to simply fall, as effort terms were not tuned for H2) | walks, but with high power, jerky joints, tilted feet and heel kicking |
| ppo02 | gait frequency and stance ratio of the foot-height reference; foot-orientation penalty; effort terms (action rate, joint acceleration, energy) | calmer, more natural looking gait, lower power |
| ppo03 (final) | forward commands up to 1.5 m/s; stronger pushes (up to 2 m/s); minimum lateral foot distance; clock frozen at zero command | wider command range, no foot crossing, stable standing |

The final reward, ppo03, is used across all algorithms unless stated otherwise. The full list of its terms, grouped by objective, are listed in Table A.4. Additional rewards could be specified, but the process is tedious and highlights the downsides of manual reward tuning for any task that goes beyond simple walking. 

(put in appendix)
**Table 4: Terms of the ppo03 reward.**

| Group | Term | Weight | Definition (short) |
|---|---|---|---|
| Tracking | linear velocity | 1.0 | $\exp(-\lVert c_{xy} - v_{xy} \rVert^2 / 0.25)$ |
| | yaw rate | 0.75 | $\exp(-(c_\omega - \omega_z)^2 / 0.25)$ |
| Base | orientation | −2.5 | squared tilt of the torso z-axis |
| | roll/pitch rate | −0.25 | $\lVert \omega_{xy} \rVert^2$ |
| Gait and feet | feet phase | 1.0 | foot height follows the clock reference (stance ratio 0.55, max. 0.15 m) |
| | feet air time | 2.0 | rewards swing durations > 0.2 s |
| | feet slip | −0.25 | foot speed while in contact |
| | feet orientation | −1.0 | sideways foot tilt |
| | feet distance | −10 | feet closer than 0.16 m laterally |
| Posture | pose | −0.2 | $\sum_j w_j (q_j - q_j^{default})^2$; $w_j$ = 1, except 0.01 for hip pitch and knee |
| | hip / knee deviation | −0.25 / −0.1 | absolute deviation from the default pose |
| | stand still | −1.5 | deviation from the default pose at zero command |
| Effort | action rate | −0.1 | $\sum_j (a_{t,j} - a_{t-1,j})^2$ |
| | joint acceleration | −1e-6 | $\sum_j \ddot q_j^2$ |
| | energy | −5e-4 | $\sum_j \lvert \dot q_j \rvert \lvert \tau_j \rvert$ |
| Safety | termination | −100 | on early termination |
| | joint limits, contact force, hand–thigh collision | −1.0, −0.01, −0.1 | |

Beyond the standard tracking, base orientation, posture, gait, and termination rewards, the added effort terms are central to the results. A penalty on the action rate also charges a stochastic policy for its own exploration noise: for Gaussian actions with mean $\mu$ and standard deviation $\sigma$, 
$$ \mathbb{E}[(a_t - a_{t-1})^2] = (\mu_t - \mu_{t-1})^2 + 2\sigma^2, $$
so a stochastic policy pays for its own exploration in the objective it optimises.
- PPO responds by shrinking σ, which can stall learning (Section 5.1).
- TD3's deterministic actor is optimised at its mean action, so it does not pay this cost.
- FastSAC pays it too, but its automatic entropy temperature holds the policy entropy at the target, so its
  exploration cannot collapse.

[TODO] see if including or excluding this detailed part

[TODO: Figure F2, photo strip ppo01 vs ppo03 (`results/videos/walk_reward_feet_ppo01_vs_ppo03_strip.png`).]

---

## 4. Algorithms, implementations and comparison protocol

Our objective in this chapter is to explain how we made the comparison as controlled as possible. Everything except the
learning algorithm is designed to be identical, while we note explicitly when something cannot be identical (for example the critic architecture, which is part of each method).

### 4.1 Algorithms and implementations

We implement and compare three fundamental RL algorithms: PPO (on-policy), SAC and TD3 (off-policy).

**PPO** [cite Schulman 2017] is the standard on-policy actor-critic algorithm for learning locomotion in massively parallel simulation [cite Rudin 2022; Playground]. It collects short rollouts from thousands of parallel environments with the current stochastic policy and updates actor and critic for a few epochs on the fresh data, which is then discarded forever. We use the Brax PPO [CITE] implementation that MuJoCo Playground provides for its humanoid joystick tasks (G1, T1) with default hyperparameters, changing only the number of training steps and evaluations.

**SAC** [cite Haarnoja 2018] and **TD3** [cite Fujimoto 2018] are state-of-the-art off-policy actor-critic methods. Both store all transitions in a replay buffer and reuse each of them many times, which makes them more sample-efficient than PPO.
- SAC learns a stochastic policy that maximises return plus entropy (maximum-entropy algorithm).
- TD3 learns a deterministic policy and explores the action space with added Gaussian noise.

As stated in Chapter 2, classic SAC and TD3 implementations were designed for few environments and low-dof tasks (check if ok), not benefitting from the compute time advantages of massively parallel simulation. However, recent work introduced **FastTD3 and FastSAC** [cite Seo et al. 2025a, 2025b, Sabatini?] which adapt these methods to massively parallel GPU simulation. The main changes from the original algorithms are:
1. **Data:** many parallel environments (here 1024) feed a large replay buffer, and updates use very large
   batches (8k–32k).
2. **Critic:** a distributional critic (C51, 101 atoms) and two critics. FastTD3 takes the minimum of the two;
   FastSAC uses the average and LayerNorm.
3. **Training:** observation normalisation, weight decay and a high update-to-data ratio.
4. **Exploration:**
   - FastTD3 uses a different, fixed noise level per environment, $\sigma \sim U(0.001, 0.4)$.
   - FastSAC tunes the entropy temperature automatically, towards a target entropy of 0 (instead of the classic
     $-|\mathcal{A}|$).

We use the JAX implementations of FastTD3 and FastSAC from the RL-X framework [cite Bohlinger], with their default hyperparameters, which follow Seo et a [cite]. 

We do not run the classic SAC and TD3, as their limitations in this task are the motivation for the Fast variants and are documented by Seo et al [cite]. [TODO: decide: cite only, or one sanity run].

All hyperparameters are listed in Table 5 (appendix or not?).

**Table 5: Algorithm settings (defaults of each implementation unless specified †).**

| | PPO (Brax) | FastSAC (RL-X) | FastTD3 (RL-X) |
|---|---|---|---|
| Parallel environments | 8192 | 1024 | 1024 |
| Data per update | 8192 × 20-step rollout | replay buffer 2.1M (2048 per env †) | replay buffer 2.1M (2048 per env †, default 10240) |
| Batch / minibatch | 32 minibatches × 4 epochs | 8192 | 32768 |
| Updates per 1024 new transitions | ~0.8 | 8 critic, 2 actor | 2 critic, 1 actor |
| Reuse of each transition | ~4× | ~64× | ~64× |
| Actor | MLP 512-256-128, tanh-Gaussian, state-dependent σ | MLP 512-256-128, tanh-Gaussian, log σ ∈ [−5, 0] | MLP 512-256-128, deterministic (tanh) |
| Critic | V: MLP 512-256-128 | 2 × Q, C51 101 atoms in [−20, 20], 768-384-192, LayerNorm, average of the two | 2 × Q, C51 101 atoms in [−10, 10], 1024-512-256, minimum of the two (clipped double-Q) |
| Optimiser | Adam, lr 3e-4, grad. clip 1.0 | AdamW, lr 3e-4, wd 0.001, β₂ 0.95 | AdamW, lr 3e-4, wd 0.1 |
| Discount γ | 0.97 | 0.97 | 0.97 |
| Other | clip 0.2, GAE λ 0.95, entropy coef. 0.005 | τ 0.125, α₀ 0.001 (auto), target entropy 0 | τ 0.1, exploration σ ~ U(0.001, 0.4) per env, target smoothing σ 0.001 (clip 0.5) |
| Observation normalisation | yes | yes | yes |
| Throughput (RTX 5070) | ~30k steps/s | ~13.5k steps/s | ~11k steps/s |
| Env steps in 3 h | ~330M | ~145M | ~115M |

† The replay buffer is set to 2048 transitions per environment for both off-policy methods, limited by GPU memory.

### 4.2 Fair comparison choices

Table 6 lists what we kept identical across algorithms, and the differences that remain in the comparison.

**Table 6: Matched and unmatched elements.**

| Matched (identical for all algorithms) | Not matched (stated as limitations) |
|---|---|
| environment, reward config and Brax episode wrapper (auto-reset, 20 s limit) | hyperparameters: each method's published defaults, none tuned by us on H2 |
| simulator backend (MJX, JAX) and GPU (one RTX 5070, one job at a time) | critic architecture (part of each method) |
| observations, asymmetric actor-critic inputs | number of parallel environments (8192 vs 1024, each method's default) |
| action interface, including the clip to [−1, 1] | replay buffer 2048/env (memory) |
| actor network size 512-256-128, observation normalization | (explain here) handling of time-outs: Brax masks them; RL-X bootstraps from the reset state (~0.1 % of transitions) |
| discount 0.97 | PPO-only penalty curriculum (Section 5.1) |
| wall-clock budget, checkpoint schedule, evaluation | frameworks (Brax vs RL-X) |

**Action interface.** Matching the action interface required one correction.
- The RL-X H2 adapter, copied from RL-X's G1 adapter, declared the action bounds as the joint limits around the
  default pose. FastSAC reads this declaration to scale its tanh output, which gave per-joint gains of 1.4–12.1.
  The environment then clipped most of the action range away.
- PPO and FastTD3 ignore the declaration, so only FastSAC was affected.
- We changed the declaration to $[-1, 1]$, so that all three algorithms act through the same interface. The
  paper's setup (bounds at the joint limits) remains a possible ablation.

**Baseline choice for PPO.** We use Brax's PPO with Playground's tuned settings as the PPO baseline. [TODO: one sentence on why this is the stronger baseline: tanh-Gaussian with state-dependent σ and an entropy bonus.]

### 4.3 Training budget and wall-clock efficiency

All algorithms are trained for the same **wall-clock time of 3 h** (chosen empirically as sufficient time to reach a reliably walking policy across algorithms), measured from training launch (including JIT compilation), on the same GPU with nothing else running. We also report the environment steps, so that the results can be read both per unit of time (wall-clock efficiency, what a user pays in terms of compute) and per transition (sample efficiency). We use wall-clock time as the main comparison axis, since massively parallel simulation has made transitions (environment steps) much cheaper in practice. Moreover, a higher sample efficiency is intrinsic to the off-policy architecture, so this comparison is less important. We note that while wall clock efficiency is the fundamental metric in this simulation setting, real-world RL for example would prioritize sample efficiency for safety reasons (less interactions with real environments).

Additionally, training snapshots are generated as follows: (why diff between IMPLS?)
- RL-X policies are saved every 10 min.
- Brax checkpoints are saved every ~10M steps (~5.5 min).
- The policy evaluated at "3 h" is the last checkpoint at or before 180 min.

### 4.4 Evaluation protocol and metrics

[TODO] I would put explicitly wall clock efficiency and sample efficiency here or not? Or with the above chapter wall clock is the only relevant and measured by the time to threshold anyway? I would also put environmetns steps as a comparable metric togehter with our velocity tracking reward, which we used in the tb plots. So basically our evaluation becomes: wall clock efficiency as base for all with env steps as second chek (less important) with the tracking rewards and episode lenght as general metric; time to threshold for training speed to a walking robust gait; specific robustness to pushes metrics; effort metrics; additional gait, pose and feet quantititative metrics (optional would say); qualitiative gait analysis from videos given courses 

To evaluate the algorithms on the joystick tasks, we select a set of conditions and metrics to showcase both strengths and weaknesses of the trained policies. In particular we note that **training returns** are not comparable across algorithms: they include different exploration noise, and Brax and RL-X log them from different episodes. Moreover, across ablation and different choices of the reward, the returns are not comparable: we think this is also a limitation of the literature which sometimes compare training quality in terms of the returns, (eaxplin better)

We therefore evaluate every saved policy separately:
- in the native MuJoCo simulator (CPU), which also acts as a first sim-to-sim transfer;
- with the **deterministic** policy (mean action);
- on **identical seeded episodes**: the same initial states, commands and push times/directions for every policy.

Snapshots are evaluated on 50 episodes; final policies on 100 episodes per condition (Table 7) (explain statistical significance).

**Table 7: Evaluation conditions.**

| Condition | Description |
|---|---|
| no push | random commands, no perturbations |
| training pushes | pushes as in training (0.1–2.0 m/s every 5–10 s) |
| noisy, noisy + pushes | additionally observation noise and random start states |
| push sweep | fixed push speed 0.5 / 1.0 / 1.5 / 2.0 / 2.5 m/s every 5–10 s |

**Table 8: Metrics.**

| Metric | Definition |
|---|---|
| fall rate | fraction of episodes ending in a termination, or with the pelvis below half its initial height |
| time to threshold | first checkpoint with fall rate ≤ 5 % and rms $v_x$ error ≤ 0.35 m/s (no pushes), in minutes and env steps |
| tracking error | rms of $v_x$, $v_y$ and yaw-rate errors |
| mean power | $\frac{1}{T}\int \sum_j \lvert \tau_j \dot q_j \rvert \, dt$ [W], no pushes |
| cost of transport | energy / (m g · distance) |
| joint-target change ("jerk") | rms of $q^{target}_{t} - q^{target}_{t-1}$ per joint and step [rad] |
| feet | heel and toe height (95th percentile), foot tilt (95th percentile) |
| posture cost | the pose term $\sum_j w_j (q_j - q_j^{default})^2$, from the training logs |

**Seeds.** Each configuration is trained with 3 seeds [TODO] lets keep mentioning 3 seeds as before the final values we will have 3 seeds for most. We report the mean over seeds and the range or standard deviation. [TODO: decide on IQM / bootstrap CIs if more seeds are added.]

Qualitative gait comparisons use videos rendered on scripted courses: walk, walk with pushes, and stand with
pushes. All policies run in lockstep on identical commands and pushes [TODO: figure with a photo strip].
