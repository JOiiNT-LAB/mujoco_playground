"""Robustness-efficiency trade-off figure across experiments (E2 with effort terms, E3 without, E4 mechanism tests,
E5 = E2 reward with pose term x5).

Reads the cached final evaluations (results/eval_<exp>/final_max180min.csv, written by eval_compare.py) - no new
evaluations. One small point per seed, one large marker per policy group (seed mean), arrows from the E2 policy to
the E3 policy of the same algorithm (only the reward differs: without action_rate/dof_acc/energy).
  y: fall rate under the training pushes (push condition)
  x: mean power [W] (left) and rms joint-target change per step [rad] (right), both without pushes
Lower left = robust and efficient/smooth.

Usage (rlx env, from this folder):  python tradeoff_plot.py [--out results/tradeoff]
Writes tradeoff.{png,pdf} (E2 vs E3, main figure), tradeoff_e4.{png,pdf} (E2 references vs E4 mechanism tests) and
tradeoff_e5.{png,pdf} (E2 vs E5; empty until results/eval_e5 exists).
Seeds added later (e.g. E3 seed 2) are picked up after eval_compare has evaluated them.
"""

import argparse
import csv
import statistics
from pathlib import Path

from eval_compare import pyplot

HERE = Path(__file__).resolve().parent
COLORS = {"FastSAC": "#257de0", "FastTD3": "#f47230", "Brax PPO": "#00b894"}  # dataviz reference palette, slots 1-3
MARKERS = {"FastSAC": "o", "FastTD3": "s", "Brax PPO": "^"}
# (experiment, alg key in its runs file) -> (family, short label, filled marker, marker override)
GROUPS = [
  ("e2", "FastSAC", "FastSAC", "FastSAC", True, None),
  ("e2", "FastTD3", "FastTD3", "FastTD3", True, None),
  ("e2", "Brax PPO", "Brax PPO", "PPO", True, None),
  ("e2", "Brax PPO curriculum", "Brax PPO", "PPO + curriculum", True, "v"),
  ("e3", "FastSAC", "FastSAC", "FastSAC", False, None),
  ("e3", "FastTD3", "FastTD3", "FastTD3", False, None),
  ("e3", "Brax PPO", "Brax PPO", "PPO", False, None),
  ("e4", "FastSAC target entropy -29", "FastSAC", "entropy target -29", True, "P"),
  ("e4", "FastTD3 noise max 0.1", "FastTD3", "noise max 0.1", True, "X"),
  ("e4", "FastSAC half update ratio", "FastSAC", "half update ratio", True, "D"),
  ("e5", "FastSAC", "FastSAC", "FastSAC", True, None),
  ("e5", "FastTD3", "FastTD3", "FastTD3", True, None),
  ("e5", "Brax PPO curriculum", "Brax PPO", "PPO + curriculum (200M)", True, "v"),
]
X_METRICS = [("mean_power_w", "mean power, no pushes [W]"),
             ("rms_target_rate_rad", "rms joint-target change per step,\nno pushes [rad]")]


def load(exp):
  path = HERE / "results" / f"eval_{exp}" / "final_max180min.csv"
  out = {}
  if not path.exists():
    return out
  for r in csv.DictReader(open(path)):
    if r["final"] == "True":
      out.setdefault(r["alg"], {}).setdefault(r["seed"], {})[r["condition"]] = r
  return out


def points(data, alg, xm):
  pts = []
  for seed, conds in sorted(data.get(alg, {}).items()):
    if "nopush" in conds and "push" in conds:
      pts.append((float(conds["nopush"][xm]), float(conds["push"]["fall_rate"])))
  return pts


# Label offsets in points (dx, dy) per (experiment, alg); default right of the marker.
OFFSETS = {"tradeoff": {("e2", "FastSAC"): (-9, 0), ("e3", "Brax PPO"): (9, -10)},
           "tradeoff_e4": {("e2", "FastSAC"): (0, -14), ("e2", "FastTD3"): (0, 15),
                           ("e4", "FastSAC target entropy -29"): (-12, 13), ("e4", "FastSAC half update ratio"): (0, 14)},
           "tradeoff_e5": {("e5", "FastSAC"): (0, 14), ("e5", "FastTD3"): (0, 15), ("e2", "FastSAC"): (9, -6),
                           ("e5", "Brax PPO curriculum"): (10, -3)}}
FIGURES = {  # name -> (groups, arrows (from, to) by (exp, alg), arrow legend text, x axes start at 0)
  "tradeoff": ([g for g in GROUPS if g[0] in ("e2", "e3")],
               [(("e2", a), ("e3", a)) for a in ("FastSAC", "FastTD3", "Brax PPO")],
               "reward change (same algorithm)", True),
  "tradeoff_e4": ([g for g in GROUPS if g[0] == "e4" or (g[0] == "e2" and g[1] in ("FastSAC", "FastTD3"))],
                  [(("e2", "FastSAC"), ("e4", "FastSAC target entropy -29")),
                   (("e2", "FastTD3"), ("e4", "FastTD3 noise max 0.1")),
                   (("e2", "FastSAC"), ("e4", "FastSAC half update ratio"))],
                  "one algorithm setting changed (same reward)", False),
  "tradeoff_e5": ([g for g in GROUPS if g[0] == "e5" or (g[0] == "e2" and g[1] != "Brax PPO")],
                  [(("e2", a), ("e5", a)) for a in ("FastSAC", "FastTD3", "Brax PPO curriculum")],
                  "pose term x5 (same algorithm)", False),
}


def draw(plt, data, groups, arrows, arrow_text, xlim0, offsets, path):
  from matplotlib.lines import Line2D
  fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
  rows = []
  for ax, (xm, xlabel) in zip(axes, X_METRICS):
    means = {}
    for exp, alg, fam, label, filled, marker in groups:
      pts = points(data[exp], alg, xm)
      if not pts:
        continue
      c, m = COLORS[fam], marker or MARKERS[fam]
      face = c if filled else "white"
      xs, ys = zip(*pts)
      ax.scatter(xs, ys, s=14, marker=m, facecolors=face, edgecolors=c, linewidths=0.8, alpha=0.55, zorder=2)
      mx, my = statistics.mean(xs), statistics.mean(ys)
      means[(exp, alg)] = (mx, my)
      ax.scatter([mx], [my], s=90, marker=m, facecolors=face, edgecolors=c, linewidths=1.8, zorder=4)
      dx, dy = offsets.get((exp, alg), (9, 3))
      ax.annotate(f"{label} ({exp.upper()})", (mx, my), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                  color="0.2", ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="center", zorder=5)
      if xm == X_METRICS[0][0]:
        rows.append((exp, alg, len(pts), mx, my))
    for a, b in arrows:
      if a in means and b in means:
        ax.annotate("", xy=means[b], xytext=means[a], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color="0.55", lw=1.0, shrinkA=7, shrinkB=7))
    ax.set_xlabel(xlabel)
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.12, y=0.08)
    if xlim0:
      ax.set_xlim(0, None)
    ax.text(0.02, 0.03, "better: lower left", transform=ax.transAxes, fontsize=8, color="0.45")
  axes[0].set_ylabel("fall rate with training pushes")
  axes[0].set_ylim(0, None)
  fams = [f for f in COLORS if any(g[2] == f for g in groups)]
  handles = [Line2D([], [], ls="", marker=MARKERS[f], color=COLORS[f], markersize=7, label=f.replace("Brax ", ""))
             for f in fams]
  handles.append(Line2D([], [], ls="", marker="o", color="0.3", markersize=7, label="ppo03 with effort terms"))
  if any(not g[4] for g in groups):
    handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="0.3", markersize=7,
                          label="without effort terms"))
  handles.append(Line2D([], [], color="0.55", lw=1.0, marker=">", markersize=4, label=arrow_text))
  ns = sorted({n for *_, n, _, _ in rows})
  handles.append(Line2D([], [], ls="", marker="o", color="0.6", markersize=3,
                        label=f"small: seeds, large: seed mean (n = {', '.join(map(str, ns))})"))
  fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
  for ext in ("png", "pdf"):
    fig.savefig(f"{path}.{ext}", dpi=200)
  plt.close(fig)
  return rows


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", default="results/tradeoff")
  args = p.parse_args()
  plt = pyplot()
  data = {e: load(e) for e in ("e2", "e3", "e4", "e5")}
  out = HERE / args.out
  out.mkdir(parents=True, exist_ok=True)
  for name, (groups, arrows, arrow_text, xlim0) in FIGURES.items():
    rows = draw(plt, data, groups, arrows, arrow_text, xlim0, OFFSETS.get(name, {}), out / name)
    print(f"{name}: saved {out / name}.png and .pdf")
    for exp, alg, n, mx, my in rows:
      print(f"  {exp:4} {alg:28} n={n}  power {mx:4.0f} W  push fall {my:.3f}")


if __name__ == "__main__":
  main()
