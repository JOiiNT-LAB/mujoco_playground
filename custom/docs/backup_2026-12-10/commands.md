### 1. RUN THE VIEWER WITH A SPECIFIC CHECKPOINT
```sh
python viewer.py \
  --env_name G1JoystickFlatTerrain \
  --checkpoint /home/rl_h2_project_container/ros2_ws/src/mujoco_playground/logs/g1_baseline/G1JoystickFlatTerrain-20260727-125712/checkpoints/000170393600
```

### 2. START A BRAND NEW TRAINING RUN
(Saves to a new log folder so you don't overwrite the old one)
```sh
train-jax-ppo \
  --env_name G1JoystickFlatTerrain \
  --logdir ./logs/g1_baseline \
  --use_tb=True
```

### 3. RESUME TRAINING FROM A SPECIFIC CHECKPOINT 
(Saves to a new log folder so you don't overwrite the old one)
```sh
train-jax-ppo \
  --env_name G1JoystickFlatTerrain \
  --logdir ./logs/g1_baseline_resumed \
  --load_checkpoint_path /home/rl_h2_project_container/ros2_ws/src/mujoco_playground/logs/g1_baseline/G1JoystickFlatTerrain-20260727-125712/checkpoints \
  --use_tb=True
```

Fine tune the new policy with new rewards, resuming from checkpoint while changing the reward function or weights:
```sh
train-jax-ppo \
  --env_name G1JoystickFlatTerrain \
  --logdir ./logs/g1_optimized_1 \
  --load_checkpoint_path ./logs/g1_baseline_resumed/G1JoystickFlatTerrain-20260730-143621/checkpoints \
  --use_tb=True
```

### 4. TENSORBOARD
(Saves to a new log folder so you don't overwrite the old one)
```sh
tensorboard --logdir ./logs/g1_baseline_resumed --bind_all
```





### 5. TEST AN H2 POLICY: h2_play.py
Native MuJoCo physics + policy on the CPU (does not use the GPU). Keys and flags: `python h2_play.py --help`.
`--checkpoint` takes one step folder, or a run's `checkpoints/` folder (then the latest step is used).
```sh
source ~/rl_venvs/playground_venv/bin/activate
cd ~/ros2_ws/src/mujoco_playground/custom
CK=logs/ppo01/H2JoystickFlatTerrain-20261109-134934/checkpoints

# GUI, pushes off (default), clean start, no observation noise
python h2_play.py --checkpoint $CK
# GUI, training pushes (0.1-2.0 m/s every 5-10 s)
python h2_play.py --checkpoint $CK --pushes
# GUI, weaker pushes (Unitree mjlab H2: up to ~0.7 m/s every 5-6 s)
python h2_play.py --checkpoint $CK --pushes --push_mag_range 0.1 0.7 --push_interval_range 5 6
# GUI, closest to the training evaluation
python h2_play.py --checkpoint $CK --pushes --obs_noise --random_init --random_commands --episode_sec 20

# Headless statistics (20 episodes of 20 s, fall rate and causes)
python h2_play.py --checkpoint $CK --headless 20 --random_commands
python h2_play.py --checkpoint $CK --headless 20 --random_commands --pushes

# Save results (settings + per-episode + summary) for later comparison
python h2_play.py --checkpoint $CK --headless 20 --random_commands --pushes --out results/ppo01_pushes.json
# Replay headless episode 7 in the GUI (same start, commands and pushes; use the same flags)
python h2_play.py --checkpoint $CK --random_commands --pushes --start_episode 7
# Gait frequency outside the training range (keys 8 / 9)
python h2_play.py --checkpoint $CK --allow_ood
```
Episode k is identical (start state, commands, push times/speeds/directions, noise) for every
policy and flag combination with the same `--seed`, so results files can be compared episode by episode.
`--checkpoint` also accepts a TorchScript `.pt` file (103 raw observations in, 29 actions out)
for the PyTorch algorithms, and an RL-X `.model` file (PPO, SAC, FastTD3 or FastSAC `flax_full_jit`;
run it in the `rlx` env). The actions match RL-X's own deterministic evaluation, including the
observation normalization saved in FastTD3, FastSAC and (since 2026-12-01, optional) PPO models.
RL-X overwrites `latest.model` at every save, so copy it to keep a fixed version for comparisons.
Copy the run's `config.json` (the env config it was trained with) into the same folder, so
`h2_play.py` evaluates it on its own settings (runs from before 2026-11-13 have none: env defaults).
```sh
R=~/ros2_ws/src/RL/RL-X/experiments/runs/h2/fasttd3_ppo02/<run>
mkdir -p results/fasttd3_ppo02 && cp $R/models/latest.model $R/config.json results/fasttd3_ppo02/
python h2_play.py --checkpoint results/fasttd3_ppo02/latest.model --headless 100 --random_commands --pushes --out results/fasttd3_ppo02_pushes.json
```
The policy name is shown at the top of the window (default: built from the path, e.g.
`Brax PPO: ppo02_gait @ 202M`, `RL-X fasttd3: fasttd3_ppo02`); set your own with `--name`.
Run two GUIs side by side with different `--checkpoint` to compare gaits.
Commands are limited to the training ranges shown under the command line; `--allow_ood` lifts this.

### 6. H2 RUN WITH CHANGED SETTINGS (ppo02: gait, feet, effort, pushes)
The env defaults reproduce ppo01 exactly; the changes are only in `configs/h2_ppo02_gait.json`,
passed as overrides. The run's `checkpoints/config.json` stores the full effective env config,
and `h2_play.py` loads it automatically, so each policy is evaluated on its own settings.
```sh
source ~/rl_venvs/playground_venv/bin/activate
cd ~/ros2_ws/src/mujoco_playground/custom
train-jax-ppo \
  --env_name H2JoystickFlatTerrain \
  --logdir ./logs/ppo02_gait \
  --playground_config_overrides "$(cat configs/h2_ppo02_gait.json)" \
  --use_tb=True
```
Check the printed "Environment Config Overrides" at the start of the run.

The same JSON files work for RL-X (H2 adapter): `--environment.playground_config_overrides=<file or JSON string>`.
It is set through `ENV_OVERRIDES` in `RL/scripts/train_h2_ppo.sh` and `RL/scripts/train_h2_fasttd3.sh`;
the run logs "Playground config overrides: ..." and saves the full env config as `<run>/config.json`.
Both scripts default to `configs/h2_ppo03_fast.json`; `ENV_OVERRIDES` and `EXP_NAME` can be set from outside.

`configs/h2_ppo03_fast.json` (ppo03) = ppo02 plus:
forward commands up to 1.5 m/s (`lin_vel_x`), gait 1.0-1.5 Hz, stance_ratio 0.55, foot height 0.15,
pushes up to 2.0 m/s, `freeze_phase_at_zero_command` (phase held at [0, pi] while the command is zero,
mirrored in `h2_play.py`) and `feet_distance` (-10 per metre the feet are closer sideways than
`min_feet_distance` = 0.16 m). Both new options are off in the env defaults, so older runs are unchanged.
```sh
# RL-X PPO (~3 h) then FastTD3 (~5.3 h), one after the other on the GPU
nohup bash -c "bash ~/ros2_ws/src/RL/scripts/train_h2_ppo.sh; bash ~/ros2_ws/src/RL/scripts/train_h2_fasttd3.sh" > /dev/null 2>&1 &
# Brax PPO on the same settings
train-jax-ppo --env_name H2JoystickFlatTerrain --logdir ./logs/ppo03_fast \
  --playground_config_overrides "$(cat configs/h2_ppo03_fast.json)" --use_tb=True
```

### 7. ALGORITHM COMPARISON SETUP (changes of 2026-12-01)
Goal: PPO, FastTD3 and FastSAC trained on the same ppo03 reward with the same action interface and
observation normalization. Plan and open items: `RESEARCH_TODO.md`. Backups of the files as they were
before: `git -C ~/ros2_ws/src/RL/RL-X diff` for RL-X files.

| What | Before | Now |
|---|---|---|
| RL-X H2 adapter action space (`RL-X/rl_x/environments/mujoco_playground/h2_joystick_flat_terrain/mjx/wrappers.py`) | `BoxSpace(low/high = joint limits, center = default pose, scale = 0.25)`, copied from the RL-X G1 adapter. Only (Fast)SAC reads it: FastSAC tanh gain = max\|limit - default\| / 0.25 = 1.4-12.1 per joint, then the adapter's `clip(-1, 1)` cut everything above \|tanh\| ~ 0.12 | `BoxSpace(low = -1, high = 1, center = 0, scale = 1)`: FastSAC gain = 1, same [-1, 1] interface as Brax PPO, RL-X PPO and FastTD3. The clip and the env (`target = default + a * per-joint scale`) are unchanged. PPO / FastTD3 never read the declaration, so their training and old models are unaffected |
| RL-X PPO observation normalization (`ppo/flax_full_jit/ppo.py`, `default_config.py`) | none | option `enable_observation_normalization` (default False, so old models and commands behave as before). Running mean/std over the full observation, updated after each PPO update from that rollout; the rollout and the update use the same statistics. Saved in the model as `observation_normalizer` |
| `RL/scripts/train_h2_ppo.sh` | 200M steps, seed 0 and no normalization hard-coded, run named `${EXP_NAME}` | `TOTAL_TIMESTEPS` (default 200M), `SEED` (default 0), `OBS_NORM` (default **True**), `SNAPSHOT_MIN` (default 10) settable from outside; run named `${EXP_NAME}_s${SEED}`, e.g. `ppo_ppo03_s0` |
| `RL/scripts/train_h2_fastsac.sh` | did not exist | new: FastSAC with RL-X defaults (= 15-minute paper), 1024 envs, buffer 2048 per env, gamma 0.97, ppo03, 400M, saves every ~1M steps; `SEED`, `TOTAL_TIMESTEPS`, `NR_ENVS`, `SNAPSHOT_MIN`, `EXP_NAME`, `ENV_OVERRIDES` settable |
| `RL/scripts/snapshot_models.sh` | did not exist | new, started by the PPO and FastSAC scripts: copies `latest.model` every `SNAPSHOT_MIN` minutes to `<run>/snapshots/t<min>min_<steps>M.model` (minutes from script start incl. compilation; steps from the log), plus `_final` at the end |
| `h2_play.py` | RL-X PPO, SAC, FastTD3 | + FastSAC (`tanh(mean)`, gain 1, saved normalizer) and PPO models with a saved normalizer. Old models load as before |
| `RL/scripts/train_h2_fasttd3.sh` | unchanged (it is running the fasttd3_ppo03 job) | still seed 0, no snapshots; update after that run |

Snapshots evaluate like any other RL-X model; `config.json` is found two levels up (`<run>/config.json`):
```sh
R=~/ros2_ws/src/RL/RL-X/experiments/runs/h2/fastsac_ppo03_s0/<run>
ls $R/snapshots
python h2_play.py --checkpoint $R/snapshots/t0060min_0035M.model --headless 100 --random_commands --pushes --out results/fastsac_s0_60min.json
```

Queue PPO then FastSAC (both 400M, seed 0) after the running FastTD3 job (PID 89775) ends,
with `RL/scripts/queue_ppo_fastsac.sh` (prints a status line every 5 min while waiting):
```sh
nohup bash ~/ros2_ws/src/RL/scripts/queue_ppo_fastsac.sh > ~/ros2_ws/src/RL/RL-X/experiments/log/queue_ppo_fastsac.txt 2>&1 &
tail -f ~/ros2_ws/src/RL/RL-X/experiments/log/queue_ppo_fastsac.txt   # Ctrl+C stops only the tail
pgrep -af queue_ppo_fastsac                                           # is the queue alive?
pkill -f queue_ppo_fastsac                                            # cancel the queue (a started training keeps running)
```
Other PID or step count: `TOTAL_TIMESTEPS=200_000_000 nohup bash .../queue_ppo_fastsac.sh <pid> > ... &`.
Follow the trainings: `tail -f ~/ros2_ws/src/RL/RL-X/experiments/log/h2_ppo_out_and_err.txt` (then `h2_fastsac_out_and_err.txt`).

### 8. EVALUATION ACROSS ALGORITHMS AND SEEDS: eval_compare.py
Runs headless `h2_play.py` on every checkpoint listed in a runs file, with the same `--seed` for all
(identical episodes), in parallel on the CPU. Results are cached per checkpoint and condition in
`results/eval_<name>/`, so rerunning only evaluates new snapshots or seeds.
Runs file `configs/eval_ppo03.json`: algorithm → seed → run folder (globs allowed, newest match used).
Add seeds as `"1": ".../fastsac_ppo03_s1/*"`.
```sh
cd ~/ros2_ws/src/RL/mujoco_playground/custom
# 1. Learning efficiency: every snapshot, 50 episodes, without and with the run's training pushes
python eval_compare.py snapshots --runs configs/eval_ppo03.json
#    (faster: --every_min 20 keeps one checkpoint per 20 min; --algs "FastSAC,Brax PPO"; --seeds 0,1)
# 2. Final policies: 100 episodes, no pushes, training pushes, push sweep 0.5-2.5 m/s
python eval_compare.py final --runs configs/eval_ppo03.json
# 3. Rebuild tables and plots from the cache only
python eval_compare.py report --runs configs/eval_ppo03.json
```
Output in `results/eval_ppo03/`: `report.md` (tables), `snapshots.csv`, `final.csv`, `plots/`. Values are mean ± std over seeds.
Plots (each: left column vs wall-clock, right column vs env steps; a footer states episodes, seed and conditions):
- `training_curves.png`: episode return and episode length from TensorBoard (no evaluation needed).
  Brax = its own eval episodes (`eval/*`, stochastic policy: deterministic_eval is off), RL-X = the training
  episodes (`rollout/*`, EMA `--smooth 0.9`). Different measurements: compare shapes and timing, not absolute values.
- `survival_<cond>.png`: fall rate and mean survival of the snapshots (h2_play).
- `tracking_<cond>.png`: rms linear (vx, vy combined) and yaw-rate error of the snapshots (h2_play).
- `push_sweep.png`: fall rate of the final policies vs fixed push speed.
Power, cost of transport, smoothness and feet stay in the tables (2026-12-02; before: one 2x2 `efficiency_<cond>_<x>.png`
per x axis with fall rate, vx error, yaw error, cost of transport).
Wall-clock = minutes since the run was launched (including compilation), for RL-X and Brax alike.
"Time to reach" uses `--threshold "fall_rate<=0.05,rms_err_vx<=0.35"` on the no-push evaluation.
Runs without snapshots (fasttd3_ppo03) only have their final model: their time to reach is an upper bound.
Watch one checkpoint of the comparison in h2_play (2026-12-02; before: --checkpoint with an exact path only):
```sh
python h2_play.py --runs configs/eval_ppo03.json --alg "Brax PPO" --at final     # or --at 20min, --at 300M, a snapshot label
python h2_play.py --runs configs/eval_ppo03.json --alg FastSAC --run_seed 0 --at 20min --random_commands
python h2_play.py --checkpoint "logs/ppo03_fast/H2JoystickFlatTerrain-*" --at 60min   # a run folder or glob also works
```
The window title / results name become e.g. "Brax PPO s0 @ 169 min, 310M"; plain checkpoint paths work as before.
Run `final` for a run only after its training has ended (otherwise "final" is the latest checkpoint so far).

Multi-stage runs and a common wall-clock cut (2026-12-04; defaults unchanged, old files in `.eval_compare.py.before_stages`,
`.h2_play.py.before_stages`):
```jsonc
// runs file: a seed entry can be a list of consecutive stages (each resumed from the previous one's last checkpoint)
"Brax PPO curriculum": {"0": ["~/.../logs/ppo03_d2_stage1_nopenalty/H2*", "~/.../logs/ppo03_d2_stage2_ppo03/H2*"]}
```
```sh
python eval_compare.py snapshots --runs configs/eval_e2.json                      # stages joined, nothing cut
python eval_compare.py final --runs configs/eval_e2.json --max_minutes 180        # final = last checkpoint <= 180 min
python eval_compare.py report --runs configs/eval_e2.json --max_minutes 180       # -> report_max180min.md, plots_max180min/
python h2_play.py --runs configs/eval_e2.json --alg "Brax PPO curriculum" --run_seed 0 --at 120min
```
Stage k is shifted by the minutes and steps of the last checkpoint of the stages before it (wall-clock = training time,
the gap between stages is not counted); stage k >= 2 labels get a `stage<k>_` prefix (separate cache files).
With `--max_minutes N`, snapshots after N are skipped/left out and the report files get the suffix `_max<N>min`
(the uncut `report.md`, `plots/`, CSVs stay). In every report a seed's final policy is its latest evaluated
final-mode checkpoint within the cut.
Plots (2026-12-04): the wall-clock axis is linear by default (`--time_scale symlog` gives the old linear-to-10-min, log-above
axis); joined runs get a dotted line at the stage switch (mean over seeds), in the same colour.

### 9. NIGHT QUEUE FOR E1 (ppo03), 2026-12-02
FastTD3 s0 with snapshots (~10.3 h) → runs file switched to fasttd3_ppo03_s0 (old results to
`results/old_fasttd3_ppo03/`) → FastTD3 snapshots + final for all (new conditions `noisy`, `noisy_push`:
obs noise + random start) → Brax PPO training seed 2 (~5.5 h, `BRAX_SEED2=0` skips it) → its evaluations → report.
```sh
nohup bash ~/ros2_ws/src/RL/scripts/queue_night_ppo03.sh > ~/ros2_ws/src/RL/RL-X/experiments/log/queue_night_ppo03.txt 2>&1 &
tail -f ~/ros2_ws/src/RL/RL-X/experiments/log/queue_night_ppo03.txt
```
The runs file before the queue is kept as `configs/eval_ppo03.json.before_night_queue`.

### 10. COMPARISON VIDEOS AND PHOTO STRIPS: h2_video.py (2026-12-03)
Same simulation and policy loading as h2_play (imported), all policies stepped in lockstep on a scripted course
(`configs/courses/*.json`: timed commands + pushes relative to the heading), rendered offscreen (EGL), tiled left to right.
```sh
cd ~/ros2_ws/src/RL/mujoco_playground/custom
python h2_video.py --runs configs/eval_ppo03.json --policy FastSAC --policy FastTD3 --policy "Brax PPO" \
  --course configs/courses/walk.json --strip 3:5:0.5          # walk_push.json, stand_push.json
# other checkpoints / seeds: "FastSAC@20min", "Brax PPO/1@170min", or any h2_play --checkpoint path
# options: --speed 0.5 (slow motion), --tag name, --names "A,B,C", --camera 3.2 135 -12, --width/--height,
#          --strip "3,3.5,4" or start:stop:step, --no_video, --obs_noise, --random_init, --seed, --gait_freq
```
Output: `results/videos/<course>[_<tag>].mp4` (H.264, 25 fps, real time) and `<course>[_<tag>]_strip.png`.
Tile names with commas: separate them with `;` (`--names "PPO (no effort, no feet);PPO (ppo03)"`); a count that does not match
the policies stops with an error. Long names shrink to fit the tile (ellipsis if still too long) and wrap in the
strip label column; the playback speed (e.g. `0.5x`) is shown top right in every tile (2026-12-04).
After a termination the robot gets <= 0.6 s of passive physics (policy off) and the tile freezes with "FELL t s":
the MJX model only has foot-floor contacts, so a fallen body would sink through the floor.
h2_play.py was made importable for this (parse_args only when run as a script); its CLI is unchanged.
