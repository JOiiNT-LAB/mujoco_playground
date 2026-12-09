"""Compare H2 policies across algorithms and seeds with deterministic h2_play evaluations.

Modes (run with the rlx env's python, from this folder):
  snapshots  Evaluate every saved checkpoint of every run (wall-clock / sample-efficiency curves).
  final      Evaluate the final checkpoint of every run in more conditions (robustness, quality):
             nopush, push, noisy (obs noise + random start), noisy_push, push sweep.
  report     Rebuild CSVs, tables and plots from the cached results (also done after the modes above).

Runs are listed in a JSON file (see configs/eval_ppo03.json):
  {"name": "ppo03", "runs": {"FastSAC": {"0": "<run folder or glob>", "1": "..."}, "Brax PPO": {...}}}
A seed entry can also be a list of run folders/globs: consecutive training stages of one run, each resumed from
the previous stage's last checkpoint (e.g. a penalty curriculum, Brax --load_checkpoint_path). They are joined on
one axis: stage k is shifted by the minutes and env steps of the last checkpoint of the stages before it (so the
wall-clock is training time, without the gap between stages); labels of stage k >= 2 get a "stage<k>_" prefix and
only the last stage's final checkpoint is final. Example: "0": ["logs/x_stage1/H2*", "logs/x_stage2/H2*"].
RL-X run folder: RL-X/experiments/runs/<project>/<exp>/<run id>; checkpoints are snapshots/*.model
(t<minutes>min_<steps>M.model) or, without snapshots, models/latest.model (time from TensorBoard).
Brax run folder: logs/<exp>/H2JoystickFlatTerrain-<date>-<time>; checkpoints/<step>, time from TensorBoard.
Minutes count from the launch of the run (including JIT compilation) for both frameworks.

Every evaluation uses the same --seed, so episode k (start, commands, pushes) is identical for every
policy. Results are cached in results/eval_<name>/ (one h2_play JSON per checkpoint and condition);
existing results are reused, so new seeds or snapshots only cost their own evaluations.

--max_minutes N (default: off) treats every run as if it had stopped at N minutes: snapshots after N are skipped
or left out, "final" is the last checkpoint at or before N, and the report goes to report_max<N>min.md,
plots_max<N>min/ and *_max<N>min.csv, next to the uncut ones. In the report, the final policy of a seed is its
latest evaluated final-mode checkpoint (within the cut).

Optional "labels" in the runs file: {"<alg>": "<name shown in the figures>"} (results and tables keep the key).

Figures (results/eval_<name>/plots, left column vs wall-clock, right column vs env steps; PNG and PDF, legend
below, the explanation is the caption under the image in the report):
  training_curves.png      linear-velocity tracking reward per step and episode length from TensorBoard
                           (the tracking term has the same scale in every curriculum stage, as in Seo et al. 2025)
  training_return.png      episode return; for joined stages only the last stage (earlier stages used another reward)
  survival_<cond>.png      fall rate, mean survival of the snapshots
  tracking_<cond>.png      rms linear (vx, vy) and yaw-rate error of the snapshots
  push_sweep.png           final policies: fall rate vs fixed push speed
"""

import argparse
import concurrent.futures
import csv
import datetime
import functools
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ["fall_rate", "mean_survival_s", "rms_err_lin", "rms_err_vx", "rms_err_vy", "rms_err_yaw", "mean_power_w",
           "cost_of_transport", "rms_target_rate_rad", "heel_height_p95_m", "toe_height_p95_m", "foot_tilt_p95_deg"]
# Snapshot figures: one figure per group, one row per metric, columns wall-clock | env steps.
SNAPSHOT_FIGURES = {
    "survival": [("fall_rate", "fall rate"), ("mean_survival_s", "mean survival [s] (max 20)")],
    "tracking": [("rms_err_lin", "rms linear velocity error\n(vx, vy) [m/s]"),
                 ("rms_err_yaw", "rms yaw-rate error [rad/s]")],
}
# Training curves from TensorBoard: (return tag, length tag, description) per framework.
TRAIN_TAGS = {"brax": ("eval/episode_reward", "eval/avg_episode_length", "Brax eval episodes, stochastic"),
              "rlx": ("rollout/episode_return", "rollout/episode_length", "training episodes, stochastic")}
# Linear-velocity tracking reward (scale 1, max 1 per step): (tag, per-episode sum -> divide by episode length).
TRACK_TAGS = {"brax": ("eval/episode_reward/tracking_lin_vel", True), "rlx": ("reward/tracking_lin_vel", False)}
LABELS = {}  # algorithm -> display name in the figures (runs-file "labels"), set in report()


def display(alg):
  return LABELS.get(alg, alg)
CONDITION_TEXT = {"nopush": "no pushes", "push": "random pushes with each run's training push settings",
                  "noisy": "training observation noise and random start state, no pushes",
                  "noisy_push": "training pushes, observation noise and random start state"}


def parse_args():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("mode", choices=["snapshots", "final", "report"])
  p.add_argument("--runs", required=True, help="JSON file with the runs (see the module docstring).")
  p.add_argument("--algs", default=None, help="Comma-separated subset of algorithms.")
  p.add_argument("--seeds", default=None, help="Comma-separated subset of seeds.")
  p.add_argument("--episodes", type=int, default=None, help="Episodes per evaluation (default 50 snapshots, 100 final).")
  p.add_argument("--conditions", default="nopush,push",
                 help="snapshots: nopush (random commands) and/or push (plus the run's training pushes).")
  p.add_argument("--every_min", type=float, default=0.0,
                 help="snapshots: keep at most one checkpoint per this many minutes (0 = all).")
  p.add_argument("--push_sweep", default="0.5,1.0,1.5,2.0,2.5",
                 help="final: fixed push speeds [m/s] for the push sweep (empty = none).")
  p.add_argument("--threshold", default="fall_rate<=0.05,rms_err_vx<=0.35",
                 help="Criteria for 'time/steps to reach', checked on --threshold_condition.")
  p.add_argument("--threshold_condition", default="nopush")
  p.add_argument("--workers", type=int, default=6, help="Parallel h2_play processes (CPU).")
  p.add_argument("--eval_seed", type=int, default=0, help="h2_play --seed (same episodes for all policies).")
  p.add_argument("--smooth", type=float, default=0.9, help="EMA weight for the RL-X TensorBoard curves (0 = none).")
  p.add_argument("--time_scale", choices=["linear", "symlog"], default="linear",
                 help="Wall-clock axis of the plots (symlog: linear to 10 min, log above; the default before 2026-12-04).")
  p.add_argument("--max_minutes", type=float, default=0.0,
                 help="Cut every run at this wall-clock [min] (0 = off): snapshots, final checkpoint and report.")
  return p.parse_args()


def slug(text):
  return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


@functools.lru_cache(maxsize=None)
def tb_scalars(run_dir):
  """All TensorBoard scalars of a run: {tag: [(step, wall_time, value)]}, read once per run."""
  os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
  ea.Reload()
  return {t: [(e.step, e.wall_time, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}


def tb_events(run_dir, tag):
  return tb_scalars(str(run_dir)).get(tag, [])


def is_brax(run_dir):
  return (run_dir / "checkpoints").is_dir()


def run_start(run_dir):
  """Launch time (epoch seconds): Brax from the folder name (<env>-YYYYMMDD-HHMMSS), RL-X from the run id."""
  if is_brax(run_dir):
    date, time = run_dir.name.rsplit("-", 2)[-2:]
    return datetime.datetime.strptime(date + time, "%Y%m%d%H%M%S").timestamp()
  return float(run_dir.name) if run_dir.name.isdigit() else None


def resolve_run(pattern):
  matches = sorted(glob.glob(os.path.expanduser(pattern)), key=os.path.getmtime)
  if not matches:
    raise FileNotFoundError(f"No run folder matches {pattern}")
  return Path(matches[-1])


def find_checkpoints(run_dir):
  """Returns [{label, path, minutes, steps, final}] sorted by minutes."""
  checkpoints = []
  start = run_start(run_dir)
  if is_brax(run_dir):
    events = tb_events(run_dir, "eval/episode_reward")
    steps_dirs = sorted(d for d in (run_dir / "checkpoints").iterdir() if d.is_dir() and d.name.isdigit())
    for d in steps_dirs:
      step = int(d.name)
      if not events:
        raise RuntimeError(f"No eval events in {run_dir} to time its checkpoints")
      wall = min(events, key=lambda e: abs(e[0] - step))[1]
      checkpoints.append({"label": f"step{step:012d}", "path": str(d), "minutes": (wall - start) / 60.0,
                          "steps": step, "final": d == steps_dirs[-1]})
  else:  # RL-X
    snaps = sorted((run_dir / "snapshots").glob("t*min_*M*.model")) if (run_dir / "snapshots").is_dir() else []
    for s in snaps:
      m = re.match(r"t(\d+)min_(\d+)M(_final)?", s.stem)
      checkpoints.append({"label": s.stem, "path": str(s), "minutes": float(m.group(1)),
                          "steps": int(m.group(2)) * 1_000_000, "final": bool(m.group(3))})
    if not snaps:
      latest = run_dir / "models" / "latest.model"
      events = tb_events(run_dir, "steps/nr_env_steps")
      if not latest.exists() or not events or start is None:
        raise FileNotFoundError(f"No snapshots, latest.model or timing information in {run_dir}")
      step, wall, _ = events[-1]
      checkpoints.append({"label": "latest", "path": str(latest), "minutes": (wall - start) / 60.0,
                          "steps": int(step), "final": True})
  return sorted(checkpoints, key=lambda c: c["minutes"])


def entry_stages(entry):
  """Run folders of a runs-file entry: one folder/glob, or a list of them (consecutive training stages)."""
  return [resolve_run(p) for p in ([entry] if isinstance(entry, str) else entry)]


def stage_offsets(stages):
  """[(run_dir, minutes offset, steps offset, stage number)]: stage k starts where the last checkpoint of
  stage k-1 ends (its minutes and env steps, accumulated)."""
  out, minutes, steps = [], 0.0, 0
  for k, d in enumerate(stages, 1):
    out.append((d, minutes, steps, k))
    checkpoints = find_checkpoints(d)
    if k < len(stages):
      if not checkpoints:
        raise FileNotFoundError(f"Stage {k} ({d}) has no checkpoints to continue from")
      last = checkpoints[-1]
      minutes, steps = minutes + last["minutes"], steps + last["steps"]
  return out


def joined_checkpoints(stages):
  """find_checkpoints over consecutive stages on one minutes/steps axis (see the module docstring).
  One stage: the same checkpoints and labels as find_checkpoints."""
  joined = []
  for d, minutes, steps, k in stage_offsets(stages):
    for c in find_checkpoints(d):
      joined.append({**c, "label": c["label"] if k == 1 else f"stage{k}_{c['label']}", "run": str(d),
                     "minutes": c["minutes"] + minutes, "steps": c["steps"] + steps,
                     "final": c["final"] and k == len(stages)})
  return sorted(joined, key=lambda c: c["minutes"])


def entry_checkpoints(entry):
  return joined_checkpoints(entry_stages(entry))


def within(rows_or_checkpoints, max_minutes):
  """Items at or before max_minutes (all if max_minutes <= 0)."""
  if max_minutes <= 0:
    return list(rows_or_checkpoints)
  return [r for r in rows_or_checkpoints if r["minutes"] <= max_minutes + 1e-6]


def thin(checkpoints, every_min):
  if every_min <= 0:
    return checkpoints
  kept, last = [], -1e9
  for c in checkpoints:
    if c["final"] or c["minutes"] - last >= every_min:
      kept.append(c)
      last = c["minutes"]
  return kept


def load_runs(args):
  spec = json.loads(Path(args.runs).read_text())
  algs = args.algs.split(",") if args.algs else None
  seeds = args.seeds.split(",") if args.seeds else None
  runs = []
  for alg, by_seed in spec["runs"].items():
    if algs and alg not in algs:
      continue
    for seed, pattern in by_seed.items():
      if seeds and seed not in seeds:
        continue
      stages = entry_stages(pattern)
      runs.append({"alg": alg, "seed": seed, "dir": stages[-1], "stages": stages})
  return spec["name"], runs


def conditions_for(args):
  if args.mode == "snapshots":
    base = {"nopush": [], "push": ["--pushes"]}
    return {c: base[c] for c in args.conditions.split(",")}
  # noisy: training-like observation noise and random start state (closest to sim-to-real).
  conds = {"nopush": [], "push": ["--pushes"], "noisy": ["--obs_noise", "--random_init"],
           "noisy_push": ["--pushes", "--obs_noise", "--random_init"]}
  for v in [float(x) for x in args.push_sweep.split(",") if x]:
    conds[f"push{v:.1f}"] = ["--pushes", "--push_mag_range", str(v), str(v)]
  return conds


def run_job(job):
  out = Path(job["out"])
  if out.exists():
    return job, "cached"
  out.parent.mkdir(parents=True, exist_ok=True)
  cmd = [sys.executable, str(HERE / "h2_play.py"), "--checkpoint", job["path"], "--headless", str(job["episodes"]),
         "--random_commands", "--seed", str(job["eval_seed"]), "--out", str(out) + ".tmp"] + job["extra"]
  env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
  with open(str(out) + ".log", "w") as log:
    status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE).returncode
  if status != 0 or not Path(str(out) + ".tmp").exists():
    return job, f"FAILED (exit {status}, see {out}.log)"
  result = json.loads(Path(str(out) + ".tmp").read_text())
  result["eval_meta"] = {k: job[k] for k in ("alg", "seed", "run", "label", "path", "minutes", "steps", "final",
                                             "condition", "kind")}
  out.write_text(json.dumps(result, indent=1))
  Path(str(out) + ".tmp").unlink()
  return job, "done"


def evaluate(args, name, runs, root):
  episodes = episodes_for(args, args.mode)
  jobs = []
  for r in runs:
    checkpoints = joined_checkpoints(r["stages"])
    if args.max_minutes > 0:  # cut: the last checkpoint at or before the cut is the final one
      checkpoints = within(checkpoints, args.max_minutes)
      checkpoints = [{**c, "final": i == len(checkpoints) - 1} for i, c in enumerate(checkpoints)]
    selected = thin(checkpoints, args.every_min) if args.mode == "snapshots" else [c for c in checkpoints if c["final"]][-1:]
    stages = f"{len(r['stages'])} stages, last " if len(r["stages"]) > 1 else ""
    print(f"{r['alg']} seed {r['seed']}: {len(checkpoints)} checkpoints, evaluating {len(selected)} ({stages}{r['dir']})")
    for c in selected:
      for cond, extra in conditions_for(args).items():
        jobs.append({**c, "alg": r["alg"], "seed": r["seed"], "run": c.get("run", str(r["dir"])), "condition": cond,
                     "kind": args.mode, "extra": extra, "episodes": episodes, "eval_seed": args.eval_seed,
                     "out": str(root / args.mode / slug(r["alg"]) / f"s{r['seed']}" / f"{c['label']}_{cond}_ep{episodes}.json")})
  todo = sum(not Path(j["out"]).exists() for j in jobs)
  print(f"{len(jobs)} evaluations ({todo} new, {episodes} episodes each), {args.workers} workers")
  with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
    for i, (job, status) in enumerate(pool.map(run_job, jobs), 1):
      if status != "cached":
        print(f"[{i}/{len(jobs)}] {job['alg']} s{job['seed']} {job['label']} {job['condition']}: {status}", flush=True)


def episodes_for(args, kind):
  return args.episodes or (50 if kind == "snapshots" else 100)


def collect(root, kind, episodes):
  rows = []
  for f in sorted((root / kind).rglob(f"*_ep{episodes}.json")):
    d = json.loads(f.read_text())
    meta, summary = d["eval_meta"], d["summary"]
    # Combined planar tracking error per episode, averaged like the other rms errors.
    summary["rms_err_lin"] = float(np.mean([np.hypot(e["rms_err_vx"], e["rms_err_vy"]) for e in d["episodes"]]))
    rows.append({**{k: meta[k] for k in ("alg", "seed", "label", "minutes", "steps", "final", "condition")},
                 "episodes": summary["episodes"], **{m: summary.get(m) for m in METRICS}})
  return rows


def write_csv(rows, path):
  if rows:
    with open(path, "w", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
      w.writeheader()
      w.writerows(rows)


def mean_std(values):
  v = np.array([x for x in values if x is not None], dtype=float)
  if v.size == 0:
    return "-"
  return f"{v.mean():.3g} ± {v.std():.2g}" if v.size > 1 else f"{v.mean():.3g}"


def time_to_threshold(rows, criteria, condition):
  """Per alg and seed: first (minutes, steps) at which all criteria hold on the given condition."""
  checks = [re.match(r"(\w+)\s*(<=|>=)\s*([-\d.eE]+)", c.strip()).groups() for c in criteria.split(",")]
  result = {}
  for (alg, seed) in sorted({(r["alg"], r["seed"]) for r in rows}):
    series = sorted((r for r in rows if r["alg"] == alg and r["seed"] == seed and r["condition"] == condition),
                    key=lambda r: r["minutes"])
    hit = next((r for r in series if all((r[m] <= float(v)) if op == "<=" else (r[m] >= float(v))
                                         for m, op, v in checks)), None)
    result[(alg, seed)] = (hit["minutes"], hit["steps"], len(series) == 1) if hit else None
  return result


def pyplot():
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "serif",
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
  })
  return plt


def alg_colors(algs):
  return dict(zip(algs, pyplot().rcParams["axes.prop_cycle"].by_key()["color"]))


def ema(y, weight):
  """TensorBoard-style debiased exponential moving average."""
  out, last = np.empty(len(y)), 0.0
  for i, v in enumerate(y):
    last = weight * last + (1 - weight) * v
    out[i] = last / (1 - weight ** (i + 1))
  return out


def draw_seeds(ax, curves, color, label):
  """curves: [(x, y)] per seed. One seed: its line. Several: thin seed lines and the mean ± std band,
  interpolated on a common grid over the x range that all seeds cover."""
  curves = [(x, y) for x, y in curves if len(x)]
  if not curves:
    return
  if len(curves) == 1:
    x, y = curves[0]
    ax.plot(x, y, color=color, marker="o" if len(x) < 25 else None, ms=3, lw=1.4, label=label)
    return
  for x, y in curves:
    ax.plot(x, y, color=color, alpha=0.25, lw=0.7)
  lo, hi = max(x.min() for x, _ in curves), min(x.max() for x, _ in curves)
  if hi <= lo:
    return
  grid = np.linspace(lo, hi, 100)
  ys = np.array([np.interp(grid, x, y) for x, y in curves])
  ax.plot(grid, ys.mean(0), color=color, lw=1.6, label=label)
  ax.fill_between(grid, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), color=color, alpha=0.2)


def plot_grid(series, panels, algs, path, title, time_scale="linear"):
  """series[(alg, seed)] = {"minutes", "steps", <metric>...: arrays,
  optional "switches": [(minutes, steps)] stage boundaries, drawn as dotted lines at the seeds' mean}.
  One row per (metric, y label) in panels; left column vs wall-clock, right column vs env steps.
  One legend for the figure, below the panels; the explanation goes into the report as the caption."""
  from matplotlib.lines import Line2D
  plt = pyplot()
  colors = alg_colors(algs)
  fig, axes = plt.subplots(len(panels), 2, figsize=(10, 2.9 * len(panels) + 0.7), sharey="row", squeeze=False,
                           layout="constrained")
  handles, any_switch = [], False
  for alg in algs:
    keys = [k for k in series if k[0] == alg]
    if not keys:
      continue
    label = f"{display(alg)} (n={len(keys)})"
    handles.append(Line2D([], [], color=colors[alg], lw=2, label=label))
    for i, (metric, _) in enumerate(panels):
      for j, x_key in enumerate(("minutes", "steps")):
        curves = []
        for k in keys:
          x = np.asarray(series[k][x_key], dtype=float) / (1e6 if x_key == "steps" else 1.0)
          y = np.asarray(series[k][metric], dtype=float)
          ok = np.isfinite(x) & np.isfinite(y)
          order = np.argsort(x[ok])
          curves.append((x[ok][order], y[ok][order]))
        draw_seeds(axes[i, j], curves, colors[alg], label)
        switches = [series[k]["switches"] for k in keys if series[k].get("switches")]
        for b in range(min(map(len, switches)) if switches else 0):
          x = np.mean([sw[b][j] for sw in switches]) / (1e6 if x_key == "steps" else 1.0)
          axes[i, j].axvline(x, color=colors[alg], ls=":", lw=1.2, alpha=0.8)
          any_switch = True
  if any_switch:
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.2, label="curriculum switch (seed mean)"))
  for i, (_, y_label) in enumerate(panels):
    axes[i, 0].set_ylabel(y_label)
    if time_scale == "symlog":
      axes[i, 0].set_xscale("symlog", linthresh=10)
    axes[i, 0].set_xlim(left=0)
    axes[i, 1].set_xlim(left=0)
    for ax in axes[i]:
      ax.grid(alpha=0.5, which="both", lw=0.5)
  axes[-1, 0].set_xlabel("wall-clock since launch [min]" + (" (linear to 10, log above)" if time_scale == "symlog" else ""))
  axes[-1, 1].set_xlabel("env steps [M]")
  fig.suptitle(title, fontsize=11)
  fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 3), frameon=False,
             handlelength=2.2, columnspacing=2.0)
  fig.savefig(path, dpi=200)
  fig.savefig(path.with_suffix(".pdf"))
  plt.close(fig)


def snapshot_series(rows, condition):
  series = {}
  for (alg, seed) in sorted({(r["alg"], r["seed"]) for r in rows if r["condition"] == condition}):
    s = sorted((r for r in rows if r["alg"] == alg and r["seed"] == seed and r["condition"] == condition),
               key=lambda r: r["minutes"])
    series[(alg, seed)] = {k: [np.nan if r[k] is None else r[k] for r in s] for k in ["minutes", "steps"] + METRICS}
  return series


def training_series(runs, smooth, max_minutes=0.0):
  """From each run's TensorBoard log, timed like the checkpoints (stages joined): episode return and length,
  linear-velocity tracking reward per step ("tracking"), and "return_last_stage" (the return with the points of
  earlier stages left out: a curriculum stage before the last one used a different reward)."""
  series = {}
  for r in runs:
    framework = "brax" if is_brax(r["dir"]) else "rlx"
    ret_tag, len_tag, desc = TRAIN_TAGS[framework]
    track_tag, per_episode = TRACK_TAGS[framework]
    stages = stage_offsets(r.get("stages", [r["dir"]]))
    minutes, steps, ret_v, len_v, track_v, stage_v = [], [], [], [], [], []
    for d, dt, ds, k in stages:
      ret, start = tb_events(d, ret_tag), run_start(d)
      length = dict((e[0], e[2]) for e in tb_events(d, len_tag))
      track = dict((e[0], e[2]) for e in tb_events(d, track_tag))
      if not ret or start is None:
        print(f"No {ret_tag} in {d}, skipping it in the training curve")
        continue
      minutes += [(e[1] - start) / 60.0 + dt for e in ret]
      steps += [e[0] + ds for e in ret]
      ret_v += [e[2] for e in ret]
      len_v += [length.get(e[0], np.nan) for e in ret]
      # Brax logs the per-episode sum of the term; per step = sum / episode length (pooled over the eval episodes).
      track_v += [track.get(e[0], np.nan) / (length.get(e[0], np.nan) if per_episode else 1.0) for e in ret]
      stage_v += [k] * len(ret)
    if not ret_v:
      continue
    minutes, steps, ret_v, len_v, track_v = (np.array(v, dtype=float) for v in (minutes, steps, ret_v, len_v, track_v))
    if len(ret_v) > 100 and smooth > 0:  # dense RL-X logs; the ~60 Brax evals are left as they are
      ret_v, len_v, track_v = ema(ret_v, smooth), ema(len_v, smooth), ema(track_v, smooth)
    keep = minutes <= max_minutes + 1e-6 if max_minutes > 0 else np.ones(len(minutes), bool)
    last = np.array(stage_v) == len(stages)
    tag = desc + (f", {len(r['stages'])} stages joined" if len(r.get("stages", [])) > 1 else "")
    series[(r["alg"], r["seed"])] = {"minutes": minutes[keep], "steps": steps[keep], "episode_return": ret_v[keep],
                                     "return_last_stage": np.where(last, ret_v, np.nan)[keep],
                                     "episode_length": len_v[keep], "tracking": track_v[keep], "tag": tag}
  return series


def plot_push_sweep(rows, path, algs):
  plt = pyplot()
  colors = alg_colors(algs)
  fig, ax = plt.subplots(figsize=(6, 4))
  for alg in [a for a in algs if any(r["alg"] == a for r in rows)]:
    sweep = sorted({float(r["condition"][4:]) for r in rows if r["alg"] == alg and r["condition"][4:]})
    m = [np.mean([r["fall_rate"] for r in rows if r["alg"] == alg and r["condition"] == f"push{v:.1f}"]) for v in sweep]
    s = [np.std([r["fall_rate"] for r in rows if r["alg"] == alg and r["condition"] == f"push{v:.1f}"]) for v in sweep]
    n = len({r["seed"] for r in rows if r["alg"] == alg})
    ax.errorbar(sweep, m, yerr=s, marker="o", capsize=3, color=colors[alg], label=f"{display(alg)} (n={n})")
  ax.set_xlabel("push speed [m/s] (every 5-10 s, random direction)")
  ax.set_ylabel("fall rate")
  ax.set_title(f"Push sweep, final policies ({rows[0]['episodes']} episodes x 20 s per point)", fontsize=10)
  ax.set_ylim(-0.03, 1.03)
  ax.grid(alpha=0.5, lw=0.5)
  ax.legend(loc="lower right", frameon=False)
  fig.tight_layout()
  fig.savefig(path, dpi=200)
  fig.savefig(path.with_suffix(".pdf"))
  plt.close(fig)


def latest_per_seed(rows):
  """Final rows: per (alg, seed, condition) the latest checkpoint (one, unless a cut added an earlier one)."""
  best = {}
  for r in rows:
    k = (r["alg"], r["seed"], r["condition"])
    if k not in best or r["minutes"] > best[k]["minutes"]:
      best[k] = r
  return [r for r in rows if best[(r["alg"], r["seed"], r["condition"])] is r]


def report(args, name, root, runs):
  algs = list(dict.fromkeys(r["alg"] for r in runs))  # runs-file order, fixed colours in every figure
  LABELS.clear()
  LABELS.update(json.loads(Path(args.runs).read_text()).get("labels", {}))
  cut = args.max_minutes
  suffix = f"_max{cut:g}min" if cut > 0 else ""
  plots = f"plots{suffix}"
  lines = [f"# Evaluation {name}" + (f" (runs cut at {cut:g} min)" if cut > 0 else ""), "",
           f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. "
           f"Deterministic h2_play episodes with --seed {args.eval_seed} (same episodes for every policy); "
           "values are mean ± std over seeds (single value for one seed)."
           + (f" Every run is cut at {cut:g} min of wall-clock: later checkpoints are left out and the final "
              f"policy is the last checkpoint at or before {cut:g} min." if cut > 0 else ""), ""]
  staged = [f"{r['alg']} s{r['seed']}" for r in runs if len(r["stages"]) > 1]
  if staged:
    lines += [f"Joined training stages (each resumed from the previous stage's last checkpoint; minutes and steps "
              f"continue from it): {', '.join(staged)}.", ""]
  # Stage boundaries of joined runs: (minutes, steps) where stage k >= 2 starts, drawn as dotted lines.
  switches = {(r["alg"], r["seed"]): [(dt, ds) for _, dt, ds, k in stage_offsets(r["stages"]) if k > 1]
              for r in runs if len(r["stages"]) > 1}
  switch_note = (" Dotted lines: curriculum stage switch (mean over the seeds' switch times)." if switches else "")
  names = (" Legend names: " + "; ".join(f"{v} = {k}" for k, v in LABELS.items() if k in algs) + "."
           if any(k in algs for k in LABELS) else "")
  # Only algorithms in the runs file (and --algs), so dropped runs with cached results stay out.
  snap = within([r for r in collect(root, "snapshots", episodes_for(args, "snapshots")) if r["alg"] in algs], cut)
  if snap:
    write_csv(snap, root / f"snapshots{suffix}.csv")
    lines += ["## Learning efficiency (snapshots)", "", "| algorithm | seed | checkpoints | final minutes | final steps | steps/s (incl. compile) |",
              "|---|---|---|---|---|---|"]
    for (alg, seed) in sorted({(r["alg"], r["seed"]) for r in snap}):
      s = [r for r in snap if r["alg"] == alg and r["seed"] == seed and r["condition"] == snap[0]["condition"]]
      last = max(s, key=lambda r: r["minutes"])
      lines.append(f"| {alg} | {seed} | {len(s)} | {last['minutes']:.0f} | {last['steps'] / 1e6:.0f}M | "
                   f"{last['steps'] / max(last['minutes'] * 60, 1):,.0f} |")
    hits = time_to_threshold(snap, args.threshold, args.threshold_condition)
    lines += ["", f"Time to reach `{args.threshold}` ({args.threshold_condition}), first checkpoint that meets it:", "",
              "| algorithm | seeds reached | minutes | env steps [M] |", "|---|---|---|---|"]
    for alg in sorted({a for a, _ in hits}):
      reached = [v for (a, _), v in hits.items() if a == alg and v]
      total = sum(1 for (a, _) in hits if a == alg)
      bound = " (upper bound: final checkpoint only, no snapshots)" if any(v[2] for v in reached) else ""
      lines.append(f"| {alg} | {len(reached)}/{total} | {mean_std([v[0] for v in reached])}{bound} | "
                   f"{mean_std([v[1] / 1e6 for v in reached])} |")
    (root / plots).mkdir(exist_ok=True)
    for cond in sorted({r["condition"] for r in snap}):
      series = snapshot_series(snap, cond)
      for k in series:
        series[k]["switches"] = switches.get(k, [])
      n_ep = sorted({r["episodes"] for r in snap if r["condition"] == cond})
      note = (f"h2_play evaluation of saved checkpoints: deterministic policy (mean action, no exploration noise), "
              f"{'/'.join(map(str, n_ep))} episodes x 20 s per checkpoint, the same seeded episodes for every policy "
              f"(eval seed {args.eval_seed}); random commands from the training ranges, resampled every 10 s; "
              f"{CONDITION_TEXT.get(cond, cond)}; no observation noise, nominal start pose. "
              "n = training seeds; several seeds: thin lines per seed, bold mean, band ± std.")
      for group, panels in SNAPSHOT_FIGURES.items():
        png = root / plots / f"{group}_{cond}.png"
        plot_grid(series, panels, algs, png, f"{group.capitalize()} during training ({cond}, "
                  f"{'/'.join(map(str, n_ep))} episodes per checkpoint)", args.time_scale)
        lines += ["", f"![{group} {cond}]({plots}/{png.name})", "", f"*{note + switch_note}*"]
    lines.append("")
  train = training_series(runs, args.smooth, cut)
  for k in train:
    train[k]["switches"] = switches.get(k, [])
  if train:
    (root / plots).mkdir(exist_ok=True)
    note = ("TensorBoard training logs (no h2_play); both use the stochastic policy (sampled actions). "
            "Brax PPO (eval/*): 128 separate eval episodes started together from reset and run to the end, every "
            "~10M steps (deterministic_eval is off in train_jax_ppo). RL-X (rollout/*): the training episodes "
            "themselves, mean of those that ended in each logging interval (favours short episodes early on, and "
            "long ones are cut by the 1000-step limit); FastTD3 also adds its exploration noise. "
            f"EMA smoothing {args.smooth} on RL-X curves. Episodes: up to 1000 steps (20 s), random commands, the run's "
            "training pushes, observation noise and random start. n = training seeds; several seeds: thin lines per "
            "seed, bold mean, band ± std.")
    sources = " Curves: " + "; ".join(sorted({f"{display(a)}: {v['tag']}" for (a, _), v in train.items()})) + "."
    plot_grid(train, [("tracking", "linear-velocity tracking\nreward per step (max 1)"),
                      ("episode_length", "episode length [steps]")],
              algs, root / plots / "training_curves.png", "Training curves", args.time_scale)
    plot_grid(train, [("return_last_stage", "episode return")],
              algs, root / plots / "training_return.png", "Training return", args.time_scale)
    lines += ["## Training curves (TensorBoard)", "", f"![training curves]({plots}/training_curves.png)", "",
              f"*{note} Tracking = linear-velocity tracking term of the reward, exp(-|v_cmd - v|^2 / 0.25), scale 1 "
              "in every stage (as plotted by Seo et al. 2025); Brax: per-episode sum / episode length, RL-X: mean over "
              f"all training steps of the logging interval.{switch_note}{sources}{names}*", "",
              f"![training return]({plots}/training_return.png)", "",
              f"*Episode return = undiscounted sum of the ppo03 reward x dt, same episodes as above."
              + (" Joined runs: only the last stage is shown, because the earlier stages were trained on a different "
                 "reward (the curriculum stage without action_rate/dof_acc/energy); their return is not comparable."
                 if switches else "") + f"{switch_note}{names}*", ""]
  final = latest_per_seed(within([r for r in collect(root, "final", episodes_for(args, "final")) if r["alg"] in algs], cut))
  if final:
    write_csv(final, root / f"final{suffix}.csv")
    lines += ["## Final policies", ""]
    for cond in ["nopush", "push", "noisy", "noisy_push"] + sorted({r["condition"] for r in final}
                                                                  - {"nopush", "push", "noisy", "noisy_push"}):
      sub = [r for r in final if r["condition"] == cond]
      if not sub:
        continue
      lines += [f"### {cond}", "", "| algorithm | seeds | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|"]
      for alg in sorted({r["alg"] for r in sub}):
        a = [r for r in sub if r["alg"] == alg]
        lines.append(f"| {alg} | {len(a)} | " + " | ".join(mean_std([r[m] for r in a]) for m in METRICS) + " |")
      lines.append("")
    if any(r["condition"].startswith("push") and r["condition"] != "push" for r in final):
      (root / plots).mkdir(exist_ok=True)
      plot_push_sweep([r for r in final if r["condition"].startswith("push") and r["condition"] != "push"],
                      root / plots / "push_sweep.png", algs)
      lines += [f"![push sweep]({plots}/push_sweep.png)", ""]
  (root / f"report{suffix}.md").write_text("\n".join(lines))
  print(f"Report: {root / f'report{suffix}.md'}")


def main():
  args = parse_args()
  name, runs = load_runs(args)
  root = HERE / "results" / f"eval_{slug(name)}"
  root.mkdir(parents=True, exist_ok=True)
  if args.mode != "report":
    evaluate(args, name, runs, root)
  report(args, name, root, runs)


if __name__ == "__main__":
  main()
