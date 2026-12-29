# SuperPlay

[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](https://htmlpreview.github.io/?https://github.com/squarerootminusone/SuperPlay/blob/main/docs/codebase_timeline.html)

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/play2perfect-dark.svg"><img src="docs/assets/readme/play2perfect-light.svg" alt="Goals reached per episode against training time on Play2Perfect's tool play (NablaEngine m33, simple hand shapes). NablaEngine (fork) on 4 GH200s reaches 20.8 goals, the score of Play2Perfect's released policy after 7 days on one A6000 (about 4 days on a GH200), in 6.5 minutes and ends at 36.3 after 1.0 h; on 1 GH200 it reaches 20.8 in 29 minutes and ends at 24.6 after 1.0 h. Play2Perfect's own PPO from scratch stays at 0 for the same 1 h. Training throughput with NablaEngine m45 and the exact hand shapes: 1.20 M samples per second on 4 GPUs, 3.9 times the 309k on one" width="880"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/speed-dark.svg"><img src="docs/assets/readme/speed-light.svg" alt="Physics steps per second with gradients on one GH200, at 1,024 and 4,096 worlds: NablaEngine (this fork, m38) 2.20 M and 3.23 M; MuJoCo Warp with pull request 1535 342k and 753k; MuJoCo C with finite differences on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k, and over 7 minutes per call at 4,096" width="880"></picture></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on GH200; MuJoCo C in float64 on 288 CPU cores). Charts from [NablaEngine](https://github.com/squarerootminusone/NablaEngine).

### Current Training Throughput (`configs/p2p_tools*.yaml`)

GH200: engine `m45` with the exact hand shapes and every setting at its default, measured on 29 December 2026.
The B200 row is older. The G1 with two hands takes 0.265 s per update at 1,024 worlds (247k samples/s, 64-step window).

| Hardware | Worlds | Sec / update | Throughput | Nsight GPU breakdown (engine / matmul / XLA / copies) |
|---|---:|---:|---:|---|
| 1× GH200 | 1,024 | **0.106 s** | **309k samples/s** *(4 runs per node)* | 64.1 / 13.9 / 23.3 / 1.7 ms *(overlaps counted once)* |
| 1× GH200 | 2,048 | **0.142 s** | **461k samples/s** *(4 runs per node)* | — |
| 1× GH200 | 4,096 | **0.283 s** | **464k samples/s** *(4 runs per node)* | — |
| 4× GH200 (`jax.pmap`) | 4×1,024 | **0.109 s** | **1.20M samples/s** | — |
| 4× GH200 (`jax.pmap`) | 4×2,048 | **0.150 s** | **1.75M samples/s** | — |
| 1× B200 *(engine `m31`, simple hand shapes)* | 4,096 | **0.223 s** | **588k samples/s** *(613k @ 16k)* | 133.6 / 17.6 / 60.7 / 3.8 ms |

## Additions over Play2Perfect

- **Differentiable engine & trainer:** policies learn through the simulator's gradients on
  [NablaEngine](https://github.com/squarerootminusone/NablaEngine) and
  [NablaPO](https://github.com/squarerootminusone/NablaPO), heavily extended for hands, tools, and assembly.
- **Simpler reward.**
- **Heavy and deformable objects.**
- **Hand self-contact:** the fingers can't pass through each other or the palm (Play2Perfect turns self-collision
  off). 93 frictionless hand-hand pairs, chosen where the visible meshes overlapped in recorded episodes. On by default
  since 18 Dec 2026 (`self_pairs`, `reset_clear` in `configs/p2p_tools.yaml`). In 60 min runs it cost about 15% more
  time per update, goals stayed the same, and frames with the fingers more than 0.5 mm inside each other went from about
  half to none.
- **Exact hand shapes:** the object and the table touch each hand link's own mesh as one smooth surface
  (`hand_shapes: exact`, the default since 28 Dec 2026; NablaEngine `m38`). Ball tasks still use simpler shapes that
  enclose the meshes.
- **Game playing** (future).

## Layout

- `handplay/`: core simulation, tasks, scenes, evaluators, configs, and robot specs (Shadow, Sharpa, iiwa 14, Unitree G1).
- `configs/`: YAML training configs (with `base` inheritance) and evaluation protocols.
- `tools/`: reusable builders (`build_*`), parity/smoke checks (`check_*`), renderers (`render_*`), PhysicalAnalysis exporters (`export_*`), and training helpers.
- `docs/codebase_timeline.html`, `docs/timeline.json`, `notes/`.

## Contributing / Agent Hygiene

See [AGENTS.md](AGENTS.md). Do **not** commit one-off diagnostic/probe scripts, per-experiment `.sbatch` / `arms_*.txt` sweep manifests, raw benchmark/eval outputs (`results/`, `*.out`, `*.jsonl`, unreferenced `.npz` dumps), or duplicated `build_codebase_timeline.py` scripts.
