"""Side-by-side videos and photo strips of H2 policies on the same scripted course.

Uses h2_play.py for everything that matters (simulation, observations, policies, env config, run
selection); this script only adds a command/push schedule, offscreen rendering, a text overlay and
the tiling. Every policy gets the same start state, gait frequency, commands and pushes, stepped in
lockstep, so frame k shows all policies at the same moment of the same course.

Policies (--policy, repeat it; order = left to right):
  with --runs:  "FastSAC", "Brax PPO/1" (runs-file seed key), "FastSAC@20min", "Brax PPO/0@300M"
  otherwise:    any h2_play --checkpoint (path or glob), optionally with @<at>
  --at values as in h2_play: final (default), <N>min, <N>M, a snapshot label.

Courses (--course, JSON in configs/courses/): timed commands and pushes, e.g.
  {"duration": 32, "commands": [{"t": 0, "cmd": [0, 0, 0], "label": "stand"}, ...],
   "pushes": [{"t": 6, "speed": 1.0, "dir_deg": 90}]}
  dir_deg is relative to the robot heading (0 = pushed forward, 90 = to its left).
  "commands_from": "walk.json" reuses another course's commands (and duration).

Video quality: defaults are tuned for 3 tiles (3 x 640x540 -> 1928x540) at 50 fps, H.264 CRF 20,
preset slow, 8x MSAA. The frame rate is derived from the control step so playback is exactly
real time x --speed (with dt = 0.02 s: --fps 50 renders every step, --fps 25 every 2nd step).

Examples (rlx env, from this folder):
  python h2_video.py --runs configs/eval_ppo03.json --policy FastSAC --policy FastTD3 --policy "Brax PPO" \\
      --course configs/courses/walk.json --strip 3:6:0.5
  python h2_video.py --runs configs/eval_ppo03.json --policy "FastSAC@20min" --policy "Brax PPO@170min" \\
      --course configs/courses/walk_push.json --speed 0.5
  Smaller files: --crf 23 --fps 25. Sharper: --crf 18 --width 960 --height 720 (1-2 policies).

Output (default results/videos/): <course>[_<tag>].mp4 and, with --strip, <course>[_<tag>]_strip.png
(rows = policies, columns = times, no overlay except labels).
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
# mediapy calls ffmpeg from PATH; the rlx env has one next to its python.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

import h2_play  # noqa: E402  (sets JAX to CPU, imports jax/mujoco)
import mediapy  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco_playground import registry  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent


def parse_args():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--policy", action="append", required=True, help="Policy spec, repeat for each tile.")
  p.add_argument("--runs", default=None, help="Runs file of eval_compare.py (e.g. configs/eval_ppo03.json).")
  p.add_argument("--names", default=None,
                 help="Tile names, one per --policy, separated by ';' (or by ',' when there is no ';', so names "
                      "with commas need ';'), e.g. 'PPO (no effort, no feet);PPO (ppo03)'. Default: from h2_play.")
  p.add_argument("--course", required=True, help="Course JSON (configs/courses/*.json).")
  p.add_argument("--duration", type=float, default=None, help="Override the course duration [s].")
  p.add_argument("--out_dir", default=str(HERE / "results" / "videos"))
  p.add_argument("--tag", default="", help="Suffix for the output file names.")
  # Defaults sized for 3 tiles side by side (1928x540 total); keep both dimensions even.
  p.add_argument("--width", type=int, default=640, help="Tile width [px] (even).")
  p.add_argument("--height", type=int, default=540, help="Tile height [px] (even).")
  p.add_argument("--fps", type=float, default=50.0,
                 help="Target frame rate; the actual rate is snapped to a whole number of control steps.")
  p.add_argument("--speed", type=float, default=1.0,
                 help="Playback speed (0.5 = slow motion); shown as '0.5x' in each tile's top-right corner.")
  p.add_argument("--crf", type=int, default=20,
                 help="H.264 quality: 18 = near-lossless, 20 = default, 23 = smaller files.")
  p.add_argument("--preset", default="slow", help="x264 preset (slower = smaller file, same quality).")
  p.add_argument("--msaa", type=int, default=8, help="Offscreen anti-aliasing samples (MuJoCo offsamples).")
  p.add_argument("--camera", type=float, nargs=3, default=[3.2, 135.0, -12.0],
                 metavar=("DIST", "AZIMUTH", "ELEVATION"), help="Tracking camera around the pelvis.")
  p.add_argument("--strip", default=None,
                 help="Photo strip times [s]: 't1,t2,...' or 'start:stop:step' (stop included).")
  p.add_argument("--strip_width", type=int, default=320, help="Width of one strip image [px].")
  p.add_argument("--no_video", action="store_true", help="Only make the photo strip.")
  p.add_argument("--after_fall", type=float, default=0.6,
                 help="Seconds of passive physics after a termination (last joint targets held, no policy), "
                      "stopped early when the pelvis is below 0.45 m: the MJX model only has foot-floor contacts, "
                      "so a fallen body would sink through the floor. Then the tile freezes.")
  # Passed on to h2_play for every policy.
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--episode", type=int, default=1, help="h2_play episode number (start state, gait frequency).")
  p.add_argument("--gait_freq", type=float, default=None, help="Fixed gait frequency (default: course or seeded).")
  p.add_argument("--obs_noise", action="store_true")
  p.add_argument("--random_init", action="store_true")
  args = p.parse_args()
  args.width += args.width % 2
  args.height += args.height % 2
  return args


# Course

def load_course(path):
  path = Path(path)
  course = json.loads(path.read_text())
  if "commands_from" in course:
    base = load_course(path.parent / course["commands_from"])
    course = {**base, **{k: v for k, v in course.items() if k != "commands_from"},
              "commands": base["commands"]}
  course["commands"] = sorted(course["commands"], key=lambda c: c["t"])
  course["pushes"] = sorted(course.get("pushes", []), key=lambda q: q["t"])
  course["name"] = path.stem
  return course


def command_at(course, t):
  current = course["commands"][0]
  for c in course["commands"]:
    if c["t"] <= t + 1e-9:
      current = c
  return np.array(current["cmd"], dtype=np.float64), current.get("label", "")


def strip_times(spec):
  if spec is None:
    return []
  if ":" in spec:
    start, stop, step = (float(x) for x in spec.split(":"))
    return [round(t, 6) for t in np.arange(start, stop + step / 2, step)]
  return [float(x) for x in spec.split(",")]


# Policies

def make_sim(spec, args):
  """One h2_play H2Sim per policy, built from the same h2_play arguments as the CLI."""
  spec, at = (spec.rsplit("@", 1) + ["final"])[:2] if "@" in spec else (spec, "final")
  argv = ["--at", at, "--seed", str(args.seed), "--start_episode", str(args.episode)]
  alg, seed = spec, None
  runs = json.loads(Path(args.runs).read_text())["runs"] if args.runs else {}
  if "/" in spec and spec.rsplit("/", 1)[0] in runs:
    alg, seed = spec.rsplit("/", 1)
  if alg in runs:
    argv += ["--runs", args.runs, "--alg", alg] + (["--run_seed", seed] if seed is not None else [])
  else:
    argv += ["--checkpoint", spec]
  argv += (["--gait_freq", str(args.gait_freq)] if args.gait_freq else []) + \
          (["--obs_noise"] if args.obs_noise else []) + (["--random_init"] if args.random_init else [])
  pargs = h2_play.parse_args(argv)
  h2_play.resolve_checkpoint(pargs)
  env = registry.load(pargs.env_name, config_overrides=h2_play.env_overrides(pargs))
  policy, desc = h2_play.load_policy(pargs.checkpoint, env)
  name = pargs.name or h2_play.policy_label(pargs.checkpoint, desc)
  sim = h2_play.H2Sim(env, policy, pargs)
  sim.reset()
  return sim, name


# Rendering

def make_renderer(sim, args):
  """Offscreen renderer with MSAA and a framebuffer large enough for the tile size."""
  vis = sim.m.vis
  vis.quality.offsamples = args.msaa
  vis.global_.offwidth = max(vis.global_.offwidth, args.width)
  vis.global_.offheight = max(vis.global_.offheight, args.height)
  return mujoco.Renderer(sim.m, args.height, args.width)


def make_writer(path, shape, fps, args):
  """H.264 writer tuned for rendered scenes; falls back to defaults on old mediapy versions."""
  try:
    return mediapy.VideoWriter(
        path, shape=shape, fps=fps, codec="h264", crf=args.crf, encoded_format="yuv420p",
        ffmpeg_args=["-preset", args.preset, "-tune", "animation", "-movflags", "+faststart"])
  except TypeError:
    print("note: this mediapy has no crf/ffmpeg_args (pip install -U mediapy); using its defaults")
    return mediapy.VideoWriter(path, shape=shape, fps=fps)


def add_push_arrow(scene, sim, t):
  """Red arrow along the last push, shown for 1 s of course time t (as in the h2_play GUI)."""
  if not sim.pushes or t - sim.pushes[-1].time > 1.0 or scene.ngeom >= scene.maxgeom:
    return
  p = sim.pushes[-1]
  direction = np.array([*p.direction, 0.0])
  tip = sim.d.xpos[sim.pelvis_id] - 0.15 * direction
  tail = tip - (0.2 + 0.4 * p.speed) * direction
  geom = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                      np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32))
  mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, tail, tip)
  scene.ngeom += 1


def font(size):
  try:
    return ImageFont.load_default(size=size)
  except TypeError:  # Pillow < 10.1
    return ImageFont.load_default()


def fit_font(draw, text, size, max_width, min_size=10):
  """Largest font <= size whose rendering of text fits max_width (down to min_size), and the text,
  shortened with an ellipsis if it still does not fit."""
  for s in range(size, min_size - 1, -1):
    f = font(s)
    if draw.textlength(text, font=f) <= max_width:
      return f, text
  while len(text) > 1 and draw.textlength(text + "...", font=f) > max_width:
    text = text[:-1]
  return f, text.rstrip() + "..."


def wrap_to_width(draw, text, f, max_width):
  """Word-wrap text so that every line fits max_width pixels."""
  lines, line = [], ""
  for word in text.split():
    trial = f"{line} {word}".strip()
    if line and draw.textlength(trial, font=f) > max_width:
      lines.append(line)
      line = word
    else:
      line = trial
  return "\n".join(lines + [line])


def overlay(img, sim, name, label, size, t, fell_at, speed=None):
  """Policy name, time, course step, commanded vs actual velocity, push and fall markers, and the playback
  speed (e.g. "1x", "0.5x") in the top-right corner when speed is given."""
  im = Image.fromarray(img)
  draw = ImageDraw.Draw(im, "RGBA")
  vel = sim.velocity()
  cmd = sim.command
  lines = [f"t {t:5.1f} s   {label}",
           f"cmd  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  yaw {cmd[2]:+.2f}",
           f"real vx {vel[0]:+.2f}  vy {vel[1]:+.2f}  yaw {vel[2]:+.2f}"]
  big, small = font(size + 4), font(size)
  draw.rectangle([0, 0, im.width, 3 * size + 2 * (size + 4) + 4], fill=(0, 0, 0, 140))
  speed_w = 0.0
  if speed is not None:
    text = f"{speed:g}x"
    speed_w = draw.textlength(text, font=big) + 16
    draw.text((im.width - 8 - draw.textlength(text, font=big), 4), text, font=big,
              fill=(255, 255, 255) if speed == 1 else (255, 210, 60))
  # Long names: smaller font, then an ellipsis, so they never run under the speed label or off the tile.
  name_font, name = fit_font(draw, name, size + 4, im.width - 16 - speed_w, min_size=max(10, size - 2))
  draw.text((8, 4), name, font=name_font, fill=(255, 255, 255))
  for i, line in enumerate(lines):
    line_font, line = fit_font(draw, line, size, im.width - 16, min_size=max(9, size - 4))
    draw.text((8, 10 + (size + 4) + i * (size + 3)), line, font=line_font, fill=(230, 230, 230))
  if sim.pushes and t - sim.pushes[-1].time < 1.0:
    p = sim.pushes[-1]
    draw.text((8, im.height - 2 * size - 8), f"push {p.speed:.1f} m/s {p.label}", font=big, fill=(255, 80, 80))
  if fell_at is not None:  # the episode would have ended here in training / h2_play
    draw.text((im.width - 9 * size, im.height - 2 * size - 8), f"FELL {fell_at:.1f} s",
              font=font(int(1.5 * size)), fill=(255, 40, 40))
  return np.asarray(im)


def make_strip(shots, names, times, path, width):
  """Grid of frames: one row per policy, one column per time, with labels."""
  tiles = [[Image.fromarray(img) for img in row] for row in shots]
  scale = width / tiles[0][0].width
  w, h = width, int(tiles[0][0].height * scale)
  label_w, label_h = 170, 28
  grid = Image.new("RGB", (label_w + w * len(times), label_h + h * len(tiles)), "white")
  draw = ImageDraw.Draw(grid)
  for j, t in enumerate(times):
    draw.text((label_w + j * w + w // 2 - 20, 6), f"t = {t:g} s", font=font(16), fill="black")
  for i, row in enumerate(tiles):
    for j, tile in enumerate(row):
      grid.paste(tile.resize((w, h), Image.LANCZOS), (label_w + j * w, label_h + i * h))
    text = wrap_to_width(draw, names[i].replace(" @ ", " @"), font(15), label_w - 10).replace(" @", "\n@ ")
    draw.multiline_text((6, label_h + i * h + h // 2 - 8 * (text.count("\n") + 1)), text, font=font(15), fill="black")
  grid.save(path, optimize=True)


def main():
  args = parse_args()
  course = load_course(args.course)
  duration = args.duration or course["duration"]
  sims, names = zip(*(make_sim(spec, args) for spec in args.policy))
  if args.names:
    names = [n.strip() for n in args.names.split(";" if ";" in args.names else ",")]
    if len(names) != len(sims):
      sys.exit(f"--names gives {len(names)} names for {len(sims)} policies: {names}. "
               "Names that contain commas must be separated by ';'.")
  dt = sims[0].dt
  n_steps = int(round(duration / dt))

  # Render every frame_every control steps and play at exactly the matching rate, so the video runs
  # at real time x --speed (a mismatch between capture stride and fps would speed it up or slow it down).
  frame_every = max(1, int(round(args.speed / (args.fps * dt))))
  fps = args.speed / (frame_every * dt)
  if abs(fps - args.fps) > 0.5:
    print(f"note: using {fps:.2f} fps (closest to --fps {args.fps:g} for dt {dt:g} s, speed {args.speed:g})")

  shots_at = {int(round(t / dt)): t for t in strip_times(args.strip)}
  shots = [[] for _ in sims]

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = sims[0].pelvis_id
  cam.distance, cam.azimuth, cam.elevation = args.camera
  renderers = [make_renderer(sim, args) for sim in sims]

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = course["name"] + (f"_{args.tag}" if args.tag else "")
  video_path = out_dir / f"{stem}.mp4"
  sep_w = 4
  frame_shape = (args.height, args.width * len(sims) + sep_w * (len(sims) - 1))
  writer = None if args.no_video else make_writer(video_path, frame_shape, fps, args)
  sep = np.full((args.height, sep_w, 3), 255, dtype=np.uint8)
  pushes = list(course["pushes"])
  fell_at = [None] * len(sims)
  print(f"course {course['name']}: {duration:.0f} s, {len(pushes)} pushes, {len(sims)} policies: {', '.join(names)}")
  print(f"video: {frame_shape[1]}x{frame_shape[0]} @ {fps:.2f} fps, crf {args.crf}, preset {args.preset}, "
        f"msaa {args.msaa}")
  if writer:
    writer.__enter__()
  try:
    for k in range(n_steps + 1):
      t = k * dt
      cmd, label = command_at(course, t)
      due = [q for q in pushes if q["t"] <= t + 1e-9]
      pushes = [q for q in pushes if q["t"] > t + 1e-9]

      if k % frame_every == 0 or k in shots_at:
        tiles = []
        for i, (sim, r) in enumerate(zip(sims, renderers)):
          r.update_scene(sim.d, camera=cam)
          add_push_arrow(r.scene, sim, t)
          img = r.render()
          if k in shots_at:
            shots[i].append(img.copy())
          tiles.append(overlay(img, sim, names[i], label, max(14, args.width // 40), t, fell_at[i], args.speed))
        if writer and k % frame_every == 0:
          writer.add_image(np.concatenate([x for tile in tiles for x in (tile, sep)][:-1], axis=1))

      if k == n_steps:
        break
      # After its termination condition a robot is simulated passively for --after_fall seconds (joint
      # targets held, policy off), so the video shows the fall; then the tile freezes.
      for i, sim in enumerate(sims):
        if fell_at[i] is not None:
          if sim.d.time < fell_at[i] + args.after_fall and sim.d.qpos[2] > 0.45:
            for _ in range(sim.n_substeps):
              mujoco.mj_step(sim.m, sim.d)
          continue
        sim.command = cmd.copy()
        for q in due:
          sim.push(q["speed"], sim.heading() + np.radians(q["dir_deg"]))
        sim.step()
        if sim.done and fell_at[i] is None:
          fell_at[i] = sim.d.time
  finally:
    if writer:
      writer.__exit__(None, None, None)
    for r in renderers:
      r.close()

  for name, sim, f in zip(names, sims, fell_at):
    n = max(sim.steps, 1)
    rms = np.sqrt(sim.err_sq / n)
    state = f"FELL at {f:.1f} s" if f is not None else "no fall"
    print(f"  {name}: {state}; rms err vx {rms[0]:.2f} vy {rms[1]:.2f} yaw {rms[2]:.2f}; "
          f"power {sim.energy / max(sim.d.time, 1e-9):.0f} W")
  if writer:
    size_mb = video_path.stat().st_size / 1e6 if video_path.exists() else 0.0
    print(f"video: {video_path} ({size_mb:.1f} MB)")
  if shots_at:
    strip_path = out_dir / f"{stem}_strip.png"
    make_strip(shots, names, sorted(shots_at.values()), strip_path, args.strip_width)
    print(f"photo strip: {strip_path}")


if __name__ == "__main__":
  main()
