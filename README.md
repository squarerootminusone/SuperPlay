# SuperPlay

[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](codebase_timeline.html)

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

## Additions over Play2Perfect

- **Differentiable engine & trainer:** policies learn through the simulator's gradients on
  [NablaEngine](https://github.com/squarerootminusone/NablaEngine) and
  [NablaPO](https://github.com/squarerootminusone/NablaPO), heavily extended for hands, tools, and assembly.
- **Simpler reward.**
- **Heavy and deformable objects.**
- **Hand self-contact:** the fingers can't pass through each other or the palm (Play2Perfect turns self-collision
  off). 93 frictionless hand-hand pairs, chosen where the visible meshes overlapped in recorded episodes, and contact
  shapes that enclose the meshes, padded 2 mm, for the object and table. On by default since 18 Dec 2026
  (`self_pairs`, `hand_shapes`, `hand_pad`, `reset_clear` in `configs/p2p_tools.toml`). In 60 min runs it
  costs about 15% more time per update, goals stay the same, and frames with the fingers more than 0.5 mm inside
  each other go from about half to none.
- **Game playing** (future).

## Layout

- `handplay/`: core simulation, tasks, scenes, evaluators, configs, and robot specs (Shadow, Sharpa, iiwa 14, Unitree G1).
- `configs/`: TOML training configs (with `base` inheritance) and evaluation protocols.
- `tools/`: reusable builders (`build_*`), parity/smoke checks (`check_*`), renderers (`render_*`), PhysicalAnalysis exporters (`export_*`), and training helpers.
- `clariden/`: active Clariden cluster environment & Slurm launcher templates (including `run_arms.sh`).
- `codebase_timeline.html`, `docs/timeline.json`, `notes/`, `figures/`.

## Contributing / Agent Hygiene

See [AGENTS.md](AGENTS.md). Do **not** commit one-off diagnostic/probe scripts, per-experiment `.sbatch` / `arms_*.txt` sweep manifests, raw benchmark/eval outputs (`results/`, `*.out`, `*.jsonl`, unreferenced `.npz` dumps), or duplicated `build_codebase_timeline.py` scripts.
