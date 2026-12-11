<!--
Appendix draft for chapters 3 and 4 (2026-12-11): tables and details moved out of REPORT_DRAFT.md to save space.
Converted to Project_report_tex/section/appendix.tex in the same way as the chapters (commands.md section 11).
Main-text references: "Appendix A" / "Table A.x".
-->

### A.1 From the G1 to the H2 model

Compared with the G1, the H2 is about 2.2 times heavier, has a tilted hip-pitch axis, and its foot reference sites are placed at sole level. Gains, action scales and the force-dependent reward terms (e.g. the maximum contact force, 500 N for G1, 1100 N for H2) therefore had to be adapted, and the reward weights revisited (Section 3.4).

### A.2 Reward

**Table A.1: Reward development, each stage adds to the previous one.**

| Reward stage | Changes | Motivation / observed effect |
|---|---|---|
| ppo01 | Playground G1 reward; effort terms set to 0 (with G1's values the H2 learned to simply fall, as effort terms were not tuned for H2) | walks, but with high power, jerky joints, tilted feet and heel kicking |
| ppo02 | gait frequency and stance ratio of the foot-height reference; foot-orientation penalty; effort terms (action rate, joint acceleration, energy) | calmer, more natural looking gait, lower power |
| ppo03 (final) | forward commands up to 1.5 m/s; stronger pushes (up to 2 m/s); minimum lateral foot distance; clock frozen at zero command | wider command range and more robustness, no foot crossing, stable standing |

**Table A.2: Terms of the ppo03 reward.**

| Group | Term | Weight | Definition (short) |
|---|---|---|---|
| Tracking | linear velocity | 1.0 | $\exp(-\lVert c_{xy} - v_{xy} \rVert^2 / 0.25)$ |
| | yaw rate | 0.75 | $\exp(-(c_\omega - \omega_z)^2 / 0.25)$ |
| Base | orientation | $-2.5$ | squared tilt of the torso z-axis |
| | roll/pitch rate | $-0.25$ | $\lVert \omega_{xy} \rVert^2$ |
| Gait and feet | feet phase | 1.0 | foot height follows the clock reference (stance ratio 0.55, max. 0.15 m) |
| | feet air time | 2.0 | rewards swing durations > 0.2 s |
| | feet slip | $-0.25$ | foot speed while in contact |
| | feet orientation | $-1.0$ | sideways foot tilt |
| | feet distance | $-10$ | feet closer than 0.16 m laterally |
| Posture | pose | $-0.2$ | $\sum_j w_j (q_j - q_j^{default})^2$; $w_j$ = 1, except 0.01 for hip pitch and knee |
| | hip / knee deviation | $-0.25$ / $-0.1$ | absolute deviation from the default pose |
| | stand still | $-1.5$ | deviation from the default pose at zero command |
| Effort | action rate | $-0.1$ | $\sum_j (a_{t,j} - a_{t-1,j})^2$ |
| | joint acceleration | $-10^{-6}$ | $\sum_j \ddot q_j^2$ |
| | energy | $-5\cdot 10^{-4}$ | $\sum_j \lvert \dot q_j \rvert \lvert \tau_j \rvert$ |
| Safety | termination | $-100$ | on early termination |
| | joint limits, contact force, hand-thigh collision | $-1.0$, $-0.01$, $-0.1$ | |

### A.3 Implementation details

**Time-outs.** An episode that reaches the 20 s limit is truncated, not terminated: the robot has not failed, so the value target should still bootstrap from the true next state. Brax PPO handles this by masking truncated steps. RL-X instead stores the first observation of the new episode (after the automatic reset) as the next state of a truncated transition, so its critic bootstraps from an unrelated state. This affects at most one transition in 1000 (~0.1 %), and Sabatini et al. [cite, 2026, Sec. 3.4] [check] report that it matters for SAC; if anything, it handicaps the off-policy methods.

**RL-X PPO.** With the ppo03 reward, RL-X PPO failed (80 % falls without pushes): its state-independent, unbounded Gaussian policy without entropy bonus let $\sigma$ collapse under the effort penalties (Section 3.4), and its updates became unstable (approximate KL 1-20). Brax PPO's tanh-Gaussian policy with state-dependent $\sigma$ and an entropy bonus is more robust to this collapse, and its settings were tuned by the Playground authors for the same humanoid task family.

**Snapshot schedules.** Brax saves a checkpoint every ~10M steps (~5.5 min), RL-X snapshots are copied every 10 min. PPO's final policy can therefore be up to 5.5 min (3 % of the budget) older than 180 min, and the time to threshold is resolved to 5.5 min for PPO and 10 min for the off-policy methods; the coarser grid can only delay the off-policy times, i.e. it favours PPO. Both effects are smaller than the differences reported in Chapter 5.

### A.4 Evaluation

**Why training returns are not used.** Training returns are not comparable across algorithms or reward variants, for four reasons:
1. the return is a weighted sum of ~20 terms, so any change of the reward weights (Chapter 5) changes its scale and meaning;
2. it is recorded with exploration noise, which differs between algorithms (PPO's $\sigma$, FastTD3's per-environment $\sigma$ up to 0.4, FastSAC's entropy target) and which the effort terms penalize directly (Section 3.4);
3. Brax logs separate stochastic evaluation episodes, while RL-X logs its training episodes;
4. a higher return does not imply a better gait: a policy can trade tracking for lower penalties, or vice versa.

**Statistical precision.** The fall rate is a binomial proportion with standard error $\sqrt{p(1-p)/n}$: with 100 episodes this is at most 5 percentage points (at $p = 0.5$) and about 2 points at $p = 0.05$. Differences of less than ~10 points between two single policies are therefore not significant; in practice, the variation between seeds is larger than this evaluation noise.

**Table A.3: Evaluation conditions.**

| Condition | Description |
|---|---|
| no push | random commands, no perturbations |
| training pushes | pushes as in training (0.1-2.0 m/s every 5-10 s) |
| noisy, noisy + pushes | additionally observation noise and random start states |
| push sweep | fixed push speed 0.5 / 1.0 / 1.5 / 2.0 / 2.5 m/s every 5-10 s |

**Table A.4: Metrics, grouped by evaluation criterion (Section 4.5).**

| Criterion | Metric | Definition | Conditions |
|---|---|---|---|
| 1. Learning efficiency | time to threshold | first snapshot with fall rate $\leq$ 5 % and rms $v_x$ error $\leq$ 0.35 m/s, in minutes and env steps | no push, 50 ep. |
| | learning curves | survival and tracking error of the snapshots; training-log tracking reward and episode length | vs time and vs steps |
| 2. Task performance | fall rate | fraction of episodes ending in a termination, or with the pelvis below half its initial height | no push, noisy |
| | tracking error | rms of $v_x$, $v_y$ and yaw-rate errors | no push, noisy |
| 3. Robustness | push fall rate | fall rate as above | training pushes, noisy + pushes |
| | push sweep | fall rate per fixed push speed | push sweep |
| 4. Motion quality and effort | mean power | $\frac{1}{T}\int \sum_j \lvert \tau_j \dot q_j \rvert \, dt$ [W] | no push |
| | cost of transport | energy / ($m g \cdot$ distance) | no push |
| | joint-target change ("jerk") | rms of $q^{target}_{t} - q^{target}_{t-1}$ per joint and step [rad] | no push |
| | posture cost | the pose term $\sum_j w_j (q_j - q_j^{default})^2$ | training logs |
| 5. Gait and feet | foot clearance | heel and toe height (95th percentile) | no push |
| | foot tilt | foot tilt angle (95th percentile) | no push |
