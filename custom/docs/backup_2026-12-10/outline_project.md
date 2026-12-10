## Project Outline

**Title:** On-policy vs (fast) off-policy RL for humanoid locomotion: a controlled comparison on the
Unitree H2 in MuJoCo.

**Motivation:** PPO with thousands of parallel simulated environments is currently the standard recipe for learning high-DoF humanoid
locomotion. Classic off-policy methods (SAC, TD3) reuse data better but have not scaled to massively parallel
simulation. Recent work (Seo et al. 2025, FastTD3/FastSAC: "[Learning Sim-to-Real Humanoid Locomotion
in 15 Minutes](https://arxiv.org/pdf/2512.01996)")
claims that off-policy methods adapted to large-scale parallel training (large batches, distributional critics,
high update ratios) learn humanoid walking faster than PPO. We test this claim on a robot that was not in their
study, the Unitree H2: it is available in our lab, which makes a sim-to-real transition possible if needed.

**Question:** With the same environment, the same action interface, the same evaluation and the same wall-clock
budget (3 hours on one GPU, empirical limit where convergence is obtained for all algorithms), how do PPO, FastSAC and FastTD3 compare in
(i) time to a reliable walking policy,
(ii) robustness to external pushes, and
(iii) gait quality and efficiency (e.g. power, smoothness, posture)?
We investigate how much of the answer depends on the reward and the implementation choices.

**What we did:**
1. Built the H2 joystick locomotion task in [MuJoCo Playground (MJX)](https://arxiv.org/pdf/2502.08844) and designed a walking reward with PPO (started from Playground defaults, added gait and feet terms, added effort penalties).
2. Set up a fair comparison: one action interface for all algorithms, the same observations (asymmetric actor-critic), observation normalisation and actor size for all,
   each algorithm's default implemenations using the [RL-X framework](https://github.com/nico-bohlinger/RL-X), a 3 hour wall-clock limit, 3 seeds for each and one deterministic
   evaluator (100 seeded episodes, with and without pushes).
3. Experiments:
   1. **Main comparison:** Default PPO stalls under the effort penalties. A PPO with a penalty curriculum ("strong PPO") fixes this.
   2. **Reward without effort penalties:** All algorithms retrained.
   3. **Stronger posture term:** All algorithms retrained.
   4. **Additional single algorithm mechanism tests:** one setting of FastSAC or FastTD3 changed at a time.

**Main findings so far.**
- **Speed to walking policy:** FastSAC is the fastest to a reliable walking policy (~20 min vs ~60 min for strong PPO and
  ~90 min for FastTD3).
- **Trade-off.** FastSAC is the most robust to pushes, and PPO is the most energy-efficient. No method is best on
  every metric: we show a robustness-vs-efficiency trade-off.
- **Reward tuning sensitivity:** The reward moves all methods along the trade-off. Removing the effort penalties makes all policies far more robust but much less energy efficient. The effort penalties hurt PPO in particular.
- **Gait quality.** A qualitative analysis, shows that FastSAC and PPO converge to similar, natural gaits. FastTD3 keeps a jerky gait with swinging
  arms even with a 5x stronger posture term.

**Limitations.** 3 seeds, simulation only, flat terrain, no domain randomisation, one robot.

**Next steps.** Improving FastTD3's gait directly with a non-PPO tuned reward. Subsequently, domain randomisation, extended sim-to-sim (Isaac) and sim-to-real deployment.