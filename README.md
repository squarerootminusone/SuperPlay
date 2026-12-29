# SuperPlay

[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](https://htmlpreview.github.io/?https://github.com/squarerootminusone/SuperPlay/blob/main/docs/codebase_timeline.html)

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/play2perfect-dark.svg"><img src="docs/assets/readme/play2perfect-light.svg" alt="Goals reached per episode against training time on Play2Perfect's tool play (NablaEngine m33, simple hand shapes). NablaEngine (fork) on 4 GH200s reaches 20.8 goals, the score of Play2Perfect's released policy after 7 days on one A6000 (about 4 days on a GH200), in 6.5 minutes and ends at 36.3 after 1.0 h; on 1 GH200 it reaches 20.8 in 29 minutes and ends at 24.6 after 1.0 h. Play2Perfect's own PPO from scratch stays at 0 for the same 1 h. Training throughput with NablaEngine m45, exact hand shapes and scanned tools: 1.06 M samples per second on 4 GPUs, 3.8 times the 281k on one" width="880"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/speed-dark.svg"><img src="docs/assets/readme/speed-light.svg" alt="Physics steps per second with gradients on one GH200, at 1,024 and 4,096 worlds: NablaEngine (this fork, m38) 2.20 M and 3.23 M; MuJoCo Warp with pull request 1535 342k and 753k; MuJoCo C with finite differences on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k, and over 7 minutes per call at 4,096" width="880"></picture></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on GH200; MuJoCo C in float64 on 288 CPU cores). Charts from [NablaEngine](https://github.com/squarerootminusone/NablaEngine).

### Current Training Throughput (`configs/p2p_tools*.yaml`)

Engine `m45` with the exact hand shapes and 1,200 scanned real tools as exact surfaces, every setting at its default, measured
on 29 December 2026 (`p2p_tools_readme.yaml` with [this](https://huggingface.co/datasets/squarerootminusone/superplay-scanned-tools) `task.tool_file`). The G1 with two hands and 110 scanned tools takes 0.370 s
per update at 1,024 worlds (177k samples/s, 64-step window). Times with Play2Perfect's own box and capsule tools, the default:
[PERFORMANCE.md](PERFORMANCE.md).

| Hardware | Worlds | Sec / update | Throughput |
|---|---:|---:|---:|
| 1× GH200 | 1,024 | **0.117 s** | **281k samples/s** |
| 1× GH200 | 2,048 | **0.171 s** | **383k samples/s** |
| 4× GH200 (`jax.pmap`) | 4×1,024 | **0.124 s** | **1.06M samples/s** |
| 4× GH200 (`jax.pmap`) | 4×2,048 | **0.174 s** | **1.51M samples/s** |
| 1× B200 | 2,048 | **0.153 s** | **428k samples/s** |
| 1× B200 | 4,096 | **0.267 s** | **491k samples/s** |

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
- **Scanned real tools:** any number of tools as exact surfaces, a different one in each world (`task.tool_file`). The
  [1,200 tools](https://huggingface.co/datasets/squarerootminusone/superplay-scanned-tools) of the timings above are on Hugging Face;
  `tools/build_tool_bank.py` makes such a file from scans. Twelve tools come with this repository, for the G1
  (`task.g1_tools: real`, `task.g1_kinds: tool`).
- **Game playing** (future).

## Layout

- `handplay/`: core simulation, tasks, scenes, evaluators, configs, and robot specs (Shadow, Sharpa, iiwa 14, Unitree G1).
- `configs/`: YAML training configs (with `base` inheritance) and evaluation protocols.
- `tools/`: reusable builders (`build_*`), parity/smoke checks (`check_*`), renderers (`render_*`), PhysicalAnalysis exporters (`export_*`), and training helpers.
- `docs/codebase_timeline.html`, `docs/timeline.json`, `notes/`.

## Contributing / Agent Hygiene

See [AGENTS.md](AGENTS.md). Do **not** commit one-off diagnostic/probe scripts, per-experiment `.sbatch` / `arms_*.txt` sweep manifests, raw benchmark/eval outputs (`results/`, `*.out`, `*.jsonl`, unreferenced `.npz` dumps), or duplicated `build_codebase_timeline.py` scripts.
