# SuperPlay

[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](https://htmlpreview.github.io/?https://github.com/squarerootminusone/SuperPlay/blob/main/codebase_timeline.html)

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/play2perfect-dark.svg"><img src="docs/assets/readme/play2perfect-light.svg" alt="Goals reached per episode against training time on Play2Perfect's tool play (NablaEngine m33). Our NablaEngine on 4 GH200s reaches 20.8 goals, the score of Play2Perfect's released policy after 7 days on one A6000 (about 4 days on a GH200), in 6.5 minutes and ends at 36.3 after 1.0 h; on 1 GH200 it reaches 20.8 in 29 minutes and ends at 24.6 after 1.0 h. Play2Perfect's own PPO from scratch stays at 0 for the same 1 h. Training throughput: 1.34 M samples per second on 4 GPUs, 3.68 times the 364k on one" width="880"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/speed-dark.svg"><img src="docs/assets/readme/speed-light.svg" alt="Physics steps per second with gradients on one GH200, at 1,024 and 4,096 worlds: our NablaEngine m33 2.15 M and 3.16 M; the original NablaEngine 1.0.5 0.99 M at 1,024; MuJoCo Warp with pull request 1535 342k and 753k; MuJoCo C with finite differences on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k, and over 7 minutes per call at 4,096" width="880"></picture></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on GH200; MuJoCo C in float64 on 288 CPU cores). Charts from [NablaEngine](https://github.com/squarerootminusone/NablaEngine).

### Current Training Throughput (`configs/p2p_tools*.toml`; GH200 with engine `m33`, B200 with `m31`)

| Hardware | Worlds | Sec / update | Throughput | Nsight GPU breakdown (engine / matmul / XLA / other) |
|---|---:|---:|---:|---|
| 1× GH200 | 1,024 | **0.090 s** | **364k samples/s** *(4 runs per node)* | 45.9 / 14.5 / 23.6 / 2.2 ms *(overlaps counted once)* |
| 1× GH200 | 2,048 | **0.131 s** | **501k samples/s** *(4 runs per node)* | — |
| 4× GH200 (`jax.pmap`) | 4×1,024 | **0.098 s** | **1.34M samples/s** | — |
| 4× GH200 (`jax.pmap`) | 4×2,048 | **0.139 s** | **1.88M samples/s** | — |
| 1× B200 | 4,096 | **0.223 s** | **588k samples/s** *(613k @ 16k)* | 133.6 / 17.6 / 60.7 / 3.8 ms |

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
