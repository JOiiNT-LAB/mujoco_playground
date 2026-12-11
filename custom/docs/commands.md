# Commands and tools (H2 comparison)

How to train, evaluate and visualize. Status, decisions and open items: `RESEARCH_TODO.md`; results: `SUMMARY_*.md`.
Cleaned 2026-12-10; the previous version is in `docs/backup_2026-12-10/commands.md`.

Paths and environments:
- `C=~/ros2_ws/src/RL/mujoco_playground/custom`: the h2 tools (`h2_play.py`, `eval_compare.py`, `h2_video.py`,
  `tradeoff_plot.py`, `viewer.py`), configs, Brax logs (`logs/`) and results (`results/`).
- `~/ros2_ws/src/RL/scripts/`: training and queue scripts.
- `~/ros2_ws/src/RL/RL-X/experiments/runs/h2/<run>/`: RL-X runs. Logs are in `RL-X/experiments/log/`.
- Python environments:
  - `~/miniconda3/envs/rlx/bin/python`: everything; the scripts use it directly. It has `train-jax-ppo`.
  - `~/rl_venvs/playground_venv`: the older Playground venv, still fine for Brax PPO and h2_play.

## 1. Brax PPO (train-jax-ppo)

Train with a reward/env config (overrides on top of the env defaults; the env defaults = ppo01):
```sh
cd ~/ros2_ws/src/RL/mujoco_playground/custom
train-jax-ppo --env_name H2JoystickFlatTerrain --logdir ./logs/ppo03_fast \
  --playground_config_overrides "$(cat configs/h2_ppo03_fast.json)" --use_tb=True \
  [--num_timesteps=... --num_evals=... --seed 1]
# resume / continue with a different reward (curriculum stage 2): add
#   --load_checkpoint_path ./logs/<stage1>/H2JoystickFlatTerrain-<date>/checkpoints
tensorboard --logdir ./logs/<name> --bind_all
```
- Check the "Environment Config Overrides" printed at the start of the run.
- `checkpoints/config.json` stores the full effective env config, and h2_play loads it, so each policy is
  evaluated on its own settings.
- train-jax-ppo exits with code 1 after training only because ffmpeg is missing for its rollout video. The
  checkpoints are complete. The queue scripts put the rlx env's ffmpeg on PATH.

## 2. RL-X FastSAC / FastTD3 / PPO (`RL/scripts/train_h2_{fastsac,fasttd3,ppo}.sh`)

```sh
ENV_OVERRIDES=$C/configs/h2_ppo03_fast.json EXP_NAME=fastsac_ppo03 SEED=0 TOTAL_TIMESTEPS=150_000_000 \
  nohup bash ~/ros2_ws/src/RL/scripts/train_h2_fastsac.sh [--algorithm.target_entropy=-29.0] > /dev/null 2>&1 &
tail -f ~/ros2_ws/src/RL/RL-X/experiments/log/h2_fastsac_out_and_err.txt
pkill -f "algorithm.name=fastsac"
```
- Settable variables: `ENV_OVERRIDES` (JSON file or string, default `configs/h2_ppo03_fast.json`), `EXP_NAME`,
  `SEED`, `TOTAL_TIMESTEPS`, `NR_ENVS` (1024), `SNAPSHOT_MIN` (10). The PPO script also has `OBS_NORM` (True).
- Extra arguments go to `experiment.py` unchanged; none means the RL-X defaults.
- The run is named `${EXP_NAME}_s${SEED}`. The full env config is saved as `<run>/config.json`.
- `scripts/snapshot_models.sh` copies `latest.model` every `SNAPSHOT_MIN` min to
  `<run>/snapshots/t<min>min_<steps>M.model`, plus `_final`. Minutes count from launch, including compilation.
  RL-X overwrites `latest.model`, so use the snapshots for comparisons.
- The log file is fixed per algorithm (`h2_<alg>_out_and_err.txt`). The queues copy it to `h2_<run>.txt` after
  each run.

## 3. Experiment queues (`RL/scripts/`)

Each queue:
- waits until no other training/evaluation runs;
- skips run folders that already exist (never overwrites);
- stops RL-X runs at 186 min;
- then builds the runs file and runs eval_compare (cut at 180 min).

| Script | Experiment | Output |
|---|---|---|
| `queue_night_ppo03.sh` | E1 (FastTD3 s0 with snapshots, Brax seed 2) | `results/eval_ppo03/` |
| `d2_brax_curriculum.sh` | D2 (PPO curriculum, seed 1) | `logs/ppo03_d2_stage{1,2}_*` |
| `e2_ppo_probe.sh` | E2 probes (entropy 0.01, adaptive KL) | `logs/e2_probe_*`, `results/eval_e2_probes/` |
| `queue_night_e2.sh` | E2 (PPO curriculum `PPO_SEEDS` 2 3, off-policy `OFF_SEEDS` 1, then 2) | `results/eval_e2/` |
| `queue_e3.sh` | E3 (no effort terms, `SEEDS=<k>`) | `results/eval_e3/` |
| `queue_e4.sh` | E4a/b/c (`VARIANTS="a:1 c:0 ..."`) | `results/eval_e4/` |
| `queue_e5.sh` | E5 (pose ×5, all algorithms, PPO switch 200M) | `results/eval_e5/`, `results/tradeoff/tradeoff_e5.*` |
| `queue_td3_gait.sh` | E5a (`pose12`), E4d (`smooth`), `VARIANTS="smooth:0 smooth:1"` | `results/eval_td3gait/` |

```sh
nohup bash ~/ros2_ws/src/RL/scripts/queue_e5.sh > ~/ros2_ws/src/RL/RL-X/experiments/log/queue_e5.txt 2>&1 &
tail -f ~/ros2_ws/src/RL/RL-X/experiments/log/queue_e5.txt    # Ctrl+C stops only the tail
pkill -f queue_e5; pkill -f train-jax-ppo  # or pkill -f "algorithm.name=fast"   (cancel queue, then the training)
# E4d (planned):
VARIANTS="smooth:0 smooth:1" nohup bash ~/ros2_ws/src/RL/scripts/queue_td3_gait.sh > ~/ros2_ws/src/RL/RL-X/experiments/log/queue_td3_gait_e4d.txt 2>&1 &
```

## 4. Test one policy: h2_play.py

h2_play runs native MuJoCo physics with the policy on the CPU. Keys and flags: `python h2_play.py --help`.
```sh
cd ~/ros2_ws/src/RL/mujoco_playground/custom
CK=logs/ppo01/H2JoystickFlatTerrain-20261109-134934/checkpoints   # step folder, checkpoints/ folder (latest), or an RL-X .model
python h2_play.py --checkpoint $CK                                  # GUI, no pushes, clean start, no obs noise
python h2_play.py --checkpoint $CK --pushes                         # training pushes (0.1-2.0 m/s every 5-10 s)
python h2_play.py --checkpoint $CK --pushes --push_mag_range 0.1 0.7 --push_interval_range 5 6   # weaker (Unitree mjlab H2)
python h2_play.py --checkpoint $CK --pushes --obs_noise --random_init --random_commands --episode_sec 20   # closest to training
python h2_play.py --checkpoint $CK --headless 20 --random_commands --pushes --out results/x.json   # statistics, saved
python h2_play.py --checkpoint $CK --random_commands --pushes --start_episode 7   # replay headless episode 7 in the GUI
python h2_play.py --checkpoint $CK --allow_ood                      # gait frequency / commands outside the training ranges
# select a checkpoint of a comparison runs file
python h2_play.py --runs configs/eval_e2.json --alg "Brax PPO curriculum" --run_seed 0 --at 120min   # or --at final / 300M / a label
python h2_play.py --checkpoint "logs/ppo03_fast/H2JoystickFlatTerrain-*" --at 60min
```
- Episode k is identical (start state, commands, push times/speeds/directions, noise) for every policy and flag
  combination with the same `--seed`.
- `--checkpoint` also accepts:
  - a TorchScript `.pt` (103 observations in, 29 actions out);
  - an RL-X `.model` (PPO, SAC, FastTD3, FastSAC `flax_full_jit`; use the rlx env).
- Actions match RL-X's deterministic evaluation, including the saved observation normalizer.
- RL-X: `<run>/config.json` is found two levels up from `snapshots/` or `models/`. Runs from before 2026-11-13
  have none and get the env defaults.
- The window title shows the policy name, e.g. "Brax PPO s0 @ 169 min, 310M"; `--name` sets your own. Two GUIs
  side by side compare gaits.

## 5. Evaluation across algorithms and seeds: eval_compare.py

Headless h2_play on every checkpoint of a runs file, with identical episodes (`--seed 0`), in parallel on the CPU.
```sh
python eval_compare.py snapshots --runs configs/eval_e5.json --max_minutes 180   # all snapshots, 50 episodes, nopush + push
python eval_compare.py final     --runs configs/eval_e5.json --max_minutes 180   # last checkpoint <= 180 min, 100 episodes, 9 conditions
python eval_compare.py report    --runs configs/eval_e5.json --max_minutes 180   # tables + plots from the cache only
# options: --seeds 0,1  --algs "FastSAC,Brax PPO"  --every_min 20  --threshold "fall_rate<=0.05,rms_err_vx<=0.35"  --time_scale symlog
```

Runs file:
```jsonc
{"name": "e5",
 "runs": {"FastSAC": {"0": "~/.../runs/h2/fastsac_pose5_s0/*"},          // seed key -> run folder (glob, newest match)
          "Brax PPO curriculum": {"0": ["~/.../logs/e5_ppo_curr_s1_stage1/H2*",    // list = consecutive stages, joined
                                        "~/.../logs/e5_ppo_curr_s1_stage2/H2*"]}},
 "labels": {"Brax PPO curriculum": "Brax PPO + curriculum (200M)"}, "notes": "..."}
```
- Seed keys are indices, not training seeds. Brax PPO key k = `--seed k+1`; RL-X key k = `--environment.seed k`.
- Final conditions:
  - `nopush`, `push` (the run's training pushes);
  - `noisy`, `noisy_push` (observation noise + random start);
  - `push0.5` … `push2.5` (fixed push speed every 5–10 s).
- The cache is `results/eval_<name>/{snapshots,final}/<slug(alg)>/s<seed>/<label>_<cond>_ep<N>.json`, so reruns
  only evaluate new checkpoints.
  - **Gotcha:** each cached JSON stores the alg name of the runs file it came from. When you copy cached results
    into another `eval_<name>/` under a different key, rename `eval_meta.alg`, or they merge into the old key
    (bug fixed in `queue_td3_gait.sh`, 2026-12-10).
- Stages: stage k is shifted by the minutes/steps of the stages before it. The gap between stages is not counted.
  Labels of stage k ≥ 2 get a `stage<k>_` prefix, and a dotted line marks the switch in the plots.
- `--max_minutes N` writes `report_max<N>min.md`, `plots_max<N>min/` and the `*_max<N>min.csv`; the uncut files
  stay. A seed's final policy is its latest final-mode checkpoint within the cut.
- Run `final` only after a training has ended.
- Plots (each: left vs wall-clock, right vs env steps):
  - `training_curves`: TensorBoard tracking reward per step + episode length. Brax = stochastic eval episodes;
    RL-X = training episodes, EMA 0.9.
  - `training_return`;
  - `survival_<cond>`, `tracking_<cond>` (h2_play snapshots);
  - `push_sweep`.
  - Power, CoT, jerk and feet are in the tables only.

## 6. Trade-off figures: tradeoff_plot.py

```sh
python tradeoff_plot.py     # -> results/tradeoff/tradeoff{,_e4,_e5}.{png,pdf}
```
- Push fall vs power (left) and vs jerk (right), one point per seed and the seed mean.
- Arrows go from E2 to E3/E4/E5 of the same algorithm.
- Reads only the cached `final_max180min.csv`.
- Groups, figures and label offsets are set in the `GROUPS`, `FIGURES` and `OFFSETS` tables at the top.

## 7. Videos and photo strips: h2_video.py

All policies are stepped in lockstep on a scripted course (`configs/courses/{walk,walk_push,stand_push}.json`:
timed commands and pushes relative to the heading), rendered offscreen (EGL) and tiled left to right.
```sh
python h2_video.py --runs configs/eval_e5.json --policy "FastSAC/0@t0180min_0142M" --policy "FastTD3/0@t0180min_0115M" \
  --course configs/courses/walk.json --strip 3:5:0.5 --tag e5_algos --names "FastSAC;FastTD3"
# policy: "<alg>[/<seed key>][@<label|20min|300M|final>]" or any h2_play --checkpoint path/glob
# options: --speed 0.5, --camera 3.2 135 -12, --width/--height, --no_video, --obs_noise, --random_init, --seed, --gait_freq
bash ~/ros2_ws/src/RL/scripts/videos_e2_e5.sh                    # all report videos (skips existing files)
ONLY=e2_vs_e5 bash ~/ros2_ws/src/RL/scripts/videos_e2_e5.sh      # only tags containing this text
```
- Output: `results/videos/<course>_<tag>.mp4` (H.264, 25 fps, real time) and `_strip.png`.
- `--names` are separated by `;`, and their number must match the policies.
- After a termination the tile freezes with "FELL t s". The MJX model only has foot-floor contacts, so a fallen
  body would otherwise sink.
- `scripts/videos_e2_e5.sh` includes E5a (`ONLY=fasttd3_`) and E4d (`ONLY=fasttd3_e2_e4d`: E2 vs E4d vs E5a FastTD3, walk + walk_push).

Freeze the report assets (copies only, read-only, refuses an existing tag; `MANIFEST.md` with seeds and sha256):
```sh
bash ~/ros2_ws/src/RL/scripts/freeze_report_assets.sh 2026-12-11            # -> results/report_freeze_2026-12-11/
EXPS="eval_e5" VIDEOS=0 bash ~/ros2_ws/src/RL/scripts/freeze_report_assets.sh <new tag>   # partial re-freeze
```

## 8. Viewer

```sh
python viewer.py --env_name H2JoystickFlatTerrain --checkpoint <brax checkpoint step folder>
```

Static picture of the default pose (report Figure 1; no physics, keyframe knees_bent):
```sh
MUJOCO_GL=egl python h2_snapshot.py --out results/figures/h2_default_pose.png   # --camera 3.2 135 -12, --size 900 1200
python h2_snapshot.py --interactive                                             # viewer, OS screenshot
```

## 9. Code changes for the fair comparison (2026-12-01)

The old versions of these files are visible with `git -C ~/ros2_ws/src/RL/RL-X diff`.

| What | Before | Now |
|---|---|---|
| RL-X H2 adapter action space (`RL-X/rl_x/environments/mujoco_playground/h2_joystick_flat_terrain/mjx/wrappers.py`) | `BoxSpace(low/high = joint limits, center = default pose, scale = 0.25)`, copied from the RL-X G1 adapter. Only (Fast)SAC reads it: FastSAC tanh gain = max\|limit - default\| / 0.25 = 1.4-12.1 per joint, then the adapter's `clip(-1, 1)` cut everything above \|tanh\| ~ 0.12 | `BoxSpace(low = -1, high = 1, center = 0, scale = 1)`: FastSAC gain = 1, same [-1, 1] interface as Brax PPO, RL-X PPO and FastTD3. The clip and the env (`target = default + a * per-joint scale`) are unchanged. PPO / FastTD3 never read the declaration, so their training and old models are unaffected |
| RL-X PPO observation normalization (`ppo/flax_full_jit/ppo.py`, `default_config.py`) | none | option `enable_observation_normalization` (default False, so old models and commands behave as before). Running mean/std over the full observation, updated after each PPO update from that rollout; the rollout and the update use the same statistics. Saved in the model as `observation_normalizer` |
| `RL/scripts/train_h2_ppo.sh` | 200M steps, seed 0 and no normalization hard-coded, run named `${EXP_NAME}` | `TOTAL_TIMESTEPS`, `SEED`, `OBS_NORM` (default **True**), `SNAPSHOT_MIN` settable; run named `${EXP_NAME}_s${SEED}` |
| `RL/scripts/train_h2_fastsac.sh` | did not exist | FastSAC with RL-X defaults (= 15-minute paper), 1024 envs, buffer 2048 per env, gamma 0.97 |
| `RL/scripts/train_h2_fasttd3.sh` | seed 0, no snapshots, 200M default | (2026-12-02) `SEED`, snapshots, 400M default; algorithm settings unchanged |
| `RL/scripts/snapshot_models.sh` | did not exist | started by the training scripts, see section 2 |
| `h2_play.py` | RL-X PPO, SAC, FastTD3 | + FastSAC (`tanh(mean)`, gain 1, saved normalizer) and PPO models with a saved normalizer |

Later tool changes (defaults unchanged; old files kept as `.<name>.before_<change>`):
- 2026-12-02: `eval_compare.py`; `h2_play --runs/--at`.
- 2026-12-03: `h2_video.py`.
- 2026-12-04: multi-stage runs and `--max_minutes`; extra training-script arguments are passed through.
- 2026-12-06: `tradeoff_plot.py`.

## 10. Reward configs (`configs/`)

| File | Content | Used by |
|---|---|---|
| (env defaults) | ppo01 = Playground-style defaults, no effort terms, forward commands ≤ 1.0 m/s | ppo01 |
| `h2_ppo02_gait.json` | gait, feet, effort, pushes | ppo02_gait |
| `h2_ppo03_fast.json` | **ppo03** (frozen comparison reward) = ppo02 + forward commands up to 1.5 m/s, gait 1.0-1.5 Hz, stance_ratio 0.55, foot height 0.15, pushes up to 2.0 m/s, `freeze_phase_at_zero_command` (phase held at [0, π] at zero command, mirrored in h2_play), `feet_distance` (-10 per metre below 0.16 m); effort terms action_rate -0.1, dof_acc -1e-6, energy -5e-4 | E1, E2, E4 |
| `h2_ppo03_d2_nopenalty.json` | ppo03 without action_rate/dof_acc/energy | D2/E2 curriculum stage 1, E3 |
| `h2_ppo03_pose5.json`, `h2_ppo03_pose5_nopenalty.json` | ppo03 with pose -1.0 (default -0.2), with/without effort terms | E5 (PPO stage 1 / stage 2, off-policy) |
| `h2_ppo03_pose12.json` | ppo03 with pose -2.5 | E5a |

`freeze_phase_at_zero_command` and `feet_distance` are off in the env defaults, so older runs are unchanged.

## 11. Report draft (.md) to LaTeX chapters (jl_papers)

One-way conversion: after it, edit the .tex (teammates write there); the .md stays as notes.
Script (does all steps below, backups to `docs/backup_2026-12-10/tex/`, adds `% !TEX root` and the Sec:3/Sec:4 labels):
`bash ~/ros2_ws/src/RL/scripts/md2tex_report.sh` (`ONLY="4"` = only chapter 4; any of `3 4 A`; `COMPILE=1` runs latexmk).
VS Code: extension LaTeX Workshop (James-Yu.latex-workshop) in the container; Ctrl+Alt+B builds, Ctrl+Alt+V shows the PDF.
Manual steps, for reference:
```sh
sudo apt install pandoc            # 22.04: 2.9.2 (needs >= 2.8)
D=~/ros2_ws/src/RL/mujoco_playground/custom/docs; J=~/ros2_ws/src/jl_papers/Project_report_tex/section; T=$(mktemp -d)
awk '/^## 3\./{f=1;next} /^## 4\./{f=0} f' $D/REPORT_DRAFT.md > $T/ch3.md
awk '/^## 4\./{f=1;next} f'               $D/REPORT_DRAFT.md > $T/ch4.md
cp $D/REPORT_APPENDIX.md $T/chA.md
sed -i -E '/^---$/d; s/^(#+) [A-Z0-9]+\.[0-9]+ /\1 /; s/^\*\*Table [A-Z0-9.]+: ([^*]*)\*\*(.*)$/Table: \1\2/' $T/ch3.md $T/ch4.md $T/chA.md
for c in 3 4 A; do pandoc $T/ch$c.md -f markdown-auto_identifiers -t latex --shift-heading-level-by=-1 --wrap=preserve -o $T/ch$c.tex; done
{ echo '\label{Sec:3}'; cat $T/ch3.tex; } > $J/environment.tex; cp $T/ch4.tex $J/comparison_protocol.tex; cp $T/chA.tex $J/appendix.tex
```
Preamble of `main.tex`: `\usepackage{amsmath}`, `\usepackage{longtable,array,calc}`,
`\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}`.
Compile: `sudo apt install latexmk texlive-latex-extra texlive-science texlive-publishers`, then
`cd ~/ros2_ws/src/jl_papers/Project_report_tex && latexmk -pdf main.tex`.
Appendix tables: LaTeX numbers them A.1, A.2, ... only with `\counterwithin{table}{section}` after `\appendix`
(`\usepackage{chngcntr}` on old TeX); otherwise use `\ref`. Then by hand: `\label`/`\ref` for tables and sections, `[cite ...]` -> `\cite{}`, figures.

## Legacy (G1, earlier container, before the H2 project)

```sh
python viewer.py --env_name G1JoystickFlatTerrain \
  --checkpoint /home/rl_h2_project_container/ros2_ws/src/mujoco_playground/logs/g1_baseline/G1JoystickFlatTerrain-20260727-125712/checkpoints/000170393600
train-jax-ppo --env_name G1JoystickFlatTerrain --logdir ./logs/g1_baseline --use_tb=True
train-jax-ppo --env_name G1JoystickFlatTerrain --logdir ./logs/g1_baseline_resumed --use_tb=True \
  --load_checkpoint_path /home/rl_h2_project_container/ros2_ws/src/mujoco_playground/logs/g1_baseline/G1JoystickFlatTerrain-20260727-125712/checkpoints
```
Earlier one-off queues:
- `queue_ppo_fastsac.sh`: RL-X PPO + FastSAC after a FastTD3 run, 2026-12-01.
- `queue_night_ppo03.sh`: E1 night queue, 2026-12-02. The runs file from before it is kept as
  `configs/eval_ppo03.json.before_night_queue`, and the old FastTD3 results are in `results/old_fasttd3_ppo03/`.
