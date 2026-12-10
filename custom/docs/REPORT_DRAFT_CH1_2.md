<!--
Draft text for chapters 1 and 2 (2026-12-10), same style as REPORT_DRAFT.md (chapters 3-4).
[cite ...] = reference to add; [check] = verify against the paper before submitting; [TODO] = expand.
Chapter 2 is theory only: algorithms as published. Our implementation choices (Brax/RL-X, hyperparameters,
env counts, buffer size, action-interface fix) stay in chapter 4.
-->

## 1. Introduction

### 1.1 Motivation

Learning-based locomotion controllers for legged robots are now routinely trained in simulation and transferred
to hardware. The standard recipe [cite Rudin et al. 2022; Hwangbo et al. 2019; Playground 2025] combines three
ingredients:
- a GPU simulator running thousands of environments in parallel;
- the on-policy algorithm PPO [cite Schulman et al. 2017];
- a hand-designed reward with many shaping terms.

PPO suits this setting because it turns simulation throughput directly into learning progress. Its weakness is
sample efficiency: every sample is used for a few gradient steps and then discarded.

Off-policy actor-critic methods such as SAC [cite Haarnoja et al. 2018] and TD3 [cite Fujimoto et al. 2018] reuse
each transition many times from a replay buffer. They are the standard choice when samples are expensive, but
they were designed for one or a few environments and did not profit from massively parallel simulation
[cite Li et al. 2023 (PQL)].

Recent work by Seo et al. [cite FastTD3 2025; "15 minutes" 2025] revisits this. With a set of modifications
(large parallel data collection, very large batches, distributional critics, tuned exploration), the resulting
*FastTD3* and *FastSAC* are reported to learn humanoid locomotion faster than PPO in wall-clock time, and to
transfer to real humanoids after about 15 minutes of training [check exact claim and robots: G1, T1].

### 1.2 Problem statement

These claims come from the proposers' own setups (robots, rewards, simulators and tuning). We ask whether they
hold in an independent, controlled comparison on a different and larger robot, the Unitree H2. The H2 is
available in our lab, which makes later sim-to-real experiments possible.

Research question: *with the same environment, action interface, reward, evaluation and wall-clock budget, how
do PPO, FastSAC and FastTD3 compare in*
- *(i) time to a reliable walking policy,*
- *(ii) robustness to external pushes, and*
- *(iii) gait quality and efficiency (power, smoothness, posture)?*

A second question emerged during the work: *how much of the answer depends on the reward design rather than on
the algorithm?*

### 1.3 Contributions

1. An H2 joystick locomotion task for MuJoCo Playground (MJX), ported from the G1 task (chapter 3).
2. A comparison protocol that holds everything except the algorithm fixed, with a deterministic evaluator on
   identical episodes (chapter 4).
3. Results (chapter 5):
   - the ranking is a robustness-vs-efficiency trade-off, not a single winner;
   - the reward moves all algorithms along it;
   - a mechanism for each algorithm's failure mode: the PPO stall under action penalties, and FastTD3's
     jerky arm motion.
   [TODO: final wording once E4d is in.]

### 1.4 Report structure

- Chapter 2: background on PPO, SAC, TD3 and their Fast variants.
- Chapter 3: robot, task and reward.
- Chapter 4: implementations and comparison protocol.
- Chapter 5: experiments.
- Chapter 6: discussion.
- Chapter 7: conclusions and next steps.

---

## 2. Background

### 2.1 Reinforcement learning for legged locomotion

The control problem is a Markov decision process with:
- state $s_t$ and action $a_t$;
- reward $r_t$ and discount $\gamma$;
- the goal of finding a policy $\pi(a|s)$ that maximises the expected discounted return
  $J(\pi) = \mathbb{E}_\pi[\sum_t \gamma^t r_t]$.

In locomotion, actions are usually joint position targets for low-level PD controllers. Observations are
proprioceptive (joint states, IMU, command), and the reward combines command tracking with many regularising
terms.

Two families of model-free methods dominate:
- **on-policy** methods learn only from data collected by the current policy;
- **off-policy** methods learn from a replay buffer of past data.

The trade-off between them is sample efficiency vs simplicity and stability. Massively parallel simulation
changes this trade-off, because samples become cheap and wall-clock time becomes the main cost
[cite Rudin et al. 2022].

### 2.2 Proximal Policy Optimization (PPO)

PPO [cite Schulman et al. 2017] is a policy-gradient method with a learned value function (actor-critic). Each
iteration:
1. collects a batch of short rollouts with the current stochastic policy;
2. estimates advantages $\hat A_t$ with generalised advantage estimation (GAE) [cite Schulman et al. 2016];
3. updates the policy for a few epochs of minibatch SGD on the clipped surrogate objective
   $$ L^{CLIP}(\theta) = \mathbb{E}_t\big[\min\big(\rho_t(\theta)\hat A_t,\ \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat A_t\big)\big],
   \qquad \rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}, $$
   usually together with a value loss and an entropy bonus.

The clip keeps each update close to the data-collecting policy. Exploration comes from the policy's own Gaussian
noise, whose standard deviation $\sigma$ is learned.

| Advantages | Disadvantages |
|---|---|
| simple and stable; few critical hyperparameters | sample-inefficient: each sample is used for only a few gradient steps, then discarded |
| scales directly with simulator throughput (thousands of envs, large batches) | exploration is tied to the learned $\sigma$; if $\sigma$ collapses, learning stalls |
| the de-facto standard for legged robots, with many sim-to-real successes [cite] | the objective is evaluated on sampled actions, so reward terms that penalise action changes also penalise exploration (chapter 3.4) |
| cheap updates (no replay buffer, small networks) | needs fresh data for every update, so it gains nothing from reusing old experience |

### 2.3 Soft Actor-Critic (SAC)

SAC [cite Haarnoja et al. 2018a,b] is an off-policy actor-critic method that maximises return plus policy entropy:
$$ J(\pi) = \mathbb{E}_\pi\Big[\sum_t \gamma^t \big(r_t + \alpha\, \mathcal{H}(\pi(\cdot|s_t))\big)\Big]. $$

- **Critics.** Two Q-functions are trained on replay data with the soft Bellman target
  $$ y = r + \gamma\big(\min_{i=1,2} Q'_i(s', a') - \alpha \log\pi(a'|s')\big), \qquad a' \sim \pi(\cdot|s'). $$
- **Actor.** A tanh-squashed Gaussian, trained with the reparameterisation trick to maximise
  $\mathbb{E}[Q(s,a) - \alpha \log \pi(a|s)]$.
- **Temperature.** $\alpha$ is tuned automatically so that the policy entropy tracks a target, classically
  $-\dim(\mathcal{A})$ [cite Haarnoja et al. 2018b].

| Advantages | Disadvantages |
|---|---|
| sample-efficient: each transition is reused many times | many gradient steps per sample: expensive in wall-clock time |
| exploration is part of the objective; automatic $\alpha$ keeps it from collapsing | designed for one or a few environments and small batches (e.g. 256); does not scale naively to thousands of envs |
| stochastic policy: smoother, more robust behaviour [cite] | value overestimation and instability at high update ratios [cite Chen et al. 2021 (REDQ)] |
| strong results on continuous-control benchmarks | sensitive to reward scale and target entropy |

### 2.4 Twin Delayed DDPG (TD3)

TD3 [cite Fujimoto et al. 2018] extends DDPG [cite Lillicrap et al. 2016]. It learns a **deterministic** policy
$\mu_\phi(s)$ and explores by adding Gaussian noise to its actions. It adds three fixes against overestimation
and critic-error exploitation:
1. **Clipped double-Q:** the target uses the minimum of two critics.
2. **Delayed policy updates:** the actor and the target networks are updated less often than the critics
   (every 2 critic updates).
3. **Target policy smoothing:** noise is added to the target action,
   $$ y = r + \gamma \min_{i=1,2} Q'_i\big(s', \mu'(s') + \mathrm{clip}(\epsilon, -c, c)\big), \qquad \epsilon \sim \mathcal{N}(0, \sigma^2), $$
   with $\sigma = 0.2$, $c = 0.5$ in the original paper. This makes the critic smooth in action space, so the
   deterministic actor cannot exploit narrow, spurious peaks of Q.

| Advantages | Disadvantages |
|---|---|
| simple, sample-efficient, strong on MuJoCo benchmarks | exploration only through external noise of a fixed scale, which needs tuning |
| deterministic policy: cheap actor update, no entropy term to tune | the deterministic actor follows the critic's gradient exactly, so critic errors (e.g. along task-irrelevant joints) go directly into the behaviour |
| clipped double-Q limits overestimation | also designed for few envs and small batches; same scaling issue as SAC |

### 2.5 Scaling off-policy RL to massively parallel simulation

With thousands of environments, an off-policy method receives thousands of new transitions per step. With
classic settings (batch 256, one update per step), the update-to-data ratio drops to a tiny fraction, and most of
the data is never learned from. Simply increasing the number of updates makes training slow and unstable.

Parallel Q-Learning [cite Li et al. 2023] was an early system that decoupled data collection, critic and actor
updates to run SAC/DDPG-style learning at this scale. FastTD3 [cite Seo et al. 2025a] showed that a simpler
recipe is enough. Table 2.1 summarises the changes of FastTD3 and FastSAC [cite Seo et al. 2025b] relative to the
classic algorithms, with the improvement each is supposed to bring.

**Table 2.1: Classic vs Fast off-policy algorithms.** [check every row against both papers]

| Change | Classic SAC / TD3 | FastTD3 / FastSAC | Supposed improvement |
|---|---|---|---|
| Data collection | 1 to few envs | hundreds to thousands of parallel GPU envs | more diverse data per wall-clock second; the replay buffer refreshes quickly |
| Batch size | 256 | 8k–32k | stable gradients from the large, diverse buffer; uses the GPU fully |
| Critic | scalar Q (MSE regression) | distributional C51 (101 atoms) [cite Bellemare et al. 2017] | more stable value learning with large rewards/penalties |
| Double-Q | min of two (both) | TD3: min of two; FastSAC: average of two | min limits overestimation; averaging (FastSAC) reduces underestimation, the distributional critic is already stable |
| Normalisation | none | observation normalisation; LayerNorm in the critics (FastSAC) | robustness to differently scaled inputs; stable high update ratios |
| Optimiser | Adam | AdamW with weight decay, $\beta_2$ 0.95 (FastSAC) | regularisation, stability with large batches |
| Update ratio | 1 update per env step | several critic updates per vectorised step | extract more learning from each batch of parallel data |
| Exploration (TD3) | one fixed $\sigma$ (e.g. 0.1) | $\sigma$ drawn per environment from $U[\sigma_{min}, \sigma_{max}]$ | a mixture of cautious and exploratory actors, less tuning |
| Target smoothing (TD3) | $\sigma = 0.2$ | 0.001 for humanoid tasks (practically off) in the reference code [check paper] | – (our E4d tests restoring 0.2) |
| Temperature (SAC) | target entropy $-\dim(\mathcal{A})$, $\alpha_0$ 1 or 0.1 | target entropy 0, $\alpha_0$ 0.001, bounded $\log\sigma$ | keeps more exploration in high-dimensional action spaces without dominating the reward early on |
| Action bounds | symmetric [−1, 1] | per-joint bounds at the joint limits [check] | full joint range available to the tanh policy |
| Other (paper, sim-to-real) | – | simple reward with curriculum, symmetry augmentation, strong domain randomisation [check] | robust, transferable gaits |

Claimed results:
- FastTD3 solves HumanoidBench tasks in a few hours on one GPU [check numbers], and is reported to be faster than
  PPO in wall-clock time at similar final performance.
- With FastSAC and FastTD3, Seo et al. 2025b report humanoid locomotion policies (G1, T1) trained in about
  15 minutes on one GPU and transferred to hardware. In some hard settings (strong pushes, strong domain
  randomisation) PPO is reported to fail [check].

What these papers do not provide, and what this work adds:
- a comparison in which the reward, action interface, evaluation and budget are fixed independently of the
  proposed method;
- an analysis of *why* the methods differ (chapter 5, mechanism tests).

### 2.6 Related work

[TODO, short:
- massively parallel locomotion with PPO (legged_gym, Isaac Lab, MuJoCo Playground, rsl_rl);
- off-policy at scale (PQL, SAPG [cite Singla et al. 2024], SimbaV2/BRO-style critic scaling if relevant);
- humanoid sim-to-real (Radosavovic et al. 2024, Unitree G1/H1 works);
- reward design and its interaction with exploration (e.g. action-rate penalties and curricula in legged_gym).]
