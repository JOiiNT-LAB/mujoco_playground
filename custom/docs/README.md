# Docs index (H2: PPO vs FastSAC vs FastTD3)

| File | What it is | Use it for |
|---|---|---|
| `RESEARCH_TODO.md` | goal, rules, **status of every experiment** (runs, queues, result folders), training conditions, fairness, asymmetries, open TODO, decisions log | the methods section, the paper-alignment list, what is left |
| `SUMMARY_E2.md` | main comparison (E1/E2): setup, learning speed, final policies, extra checks, claim status | results section 5.1 |
| `SUMMARY_E3_E4.md` | E3 (no effort terms) and E4a/b/c (mechanism tests), predictions vs outcome | results 5.2 and 5.4 |
| `SUMMARY_E5.md` | E5 (pose ×5) and E5a (FastTD3 pose ×12.5), **overview table of all experiments**, video observations, arm-swing hypothesis | results 5.3 and 5.4, discussion |
| `commands.md` | how to train, run queues, evaluate, plot and make videos; code changes for fairness; reward configs | reproducing anything |
| `REPORT_OUTLINE.md` | report structure (up to 15 pages), course requirements, figure sources, presentation, open decisions | writing the report |
| `REPORT_DRAFT_CH1_2.md`, `REPORT_DRAFT.md` | report draft text: chapters 1–2 (introduction, background) and 3–4 (environment, implementations, protocol) | the .tex report |
| `REPORT_APPENDIX.md` | Appendix A draft: G1→H2, full reward tables, implementation details (time-outs, RL-X PPO, snapshots), why not training returns, evaluation conditions | the .tex appendix |
| `outline_project.md` | one-page project summary for the professor (the user's version) | email attachment |
| `backup_2026-12-10/` | all docs before the 2026-12-10 cleanup (full decisions log, the old commands file) | anything that was condensed |

Code and data (paths relative to `custom/` unless absolute):
- **Tools:** `h2_play.py`, `eval_compare.py`, `h2_video.py`, `tradeoff_plot.py`, `viewer.py`.
- **Configs:** reward configs `configs/h2_*.json`; runs files `configs/eval_*.json`; video courses `configs/courses/`.
- **Results:** `results/eval_<exp>/` (`report_max180min.md`, CSVs, plots), `results/tradeoff/`, `results/videos/`.
- **Frozen report assets:** `results/report_freeze_2026-12-11/` (read-only copy of all reports, plots, CSVs,
  runs files, trade-off figures and videos as of 2026-12-11, E5 with 3 seeds; `MANIFEST.md` lists seeds and
  checksums). Use these for the report; re-freeze with a new tag after new runs.
- **Brax PPO runs:** `logs/`.
- **RL-X runs:** `~/ros2_ws/src/RL/RL-X/experiments/runs/h2/`, with logs in `.../experiments/log/`.
- **Scripts:** training and queue scripts in `~/ros2_ws/src/RL/scripts/`.
- **H2 environment:** `mujoco_playground/_src/locomotion/h2/`. Read `joystick.md` and `model.md` there for the
  port from G1.
- **RL-X H2 adapter:** `RL-X/rl_x/environments/mujoco_playground/h2_joystick_flat_terrain/`. Its `README.md` is
  the integration notes from November 2026.
