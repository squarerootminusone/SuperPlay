# SuperPlay

[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](https://htmlpreview.github.io/?https://github.com/squarerootminusone/SuperPlay/blob/main/docs/codebase_timeline.html)

Dexterous tool play and assembly with one hand on a KUKA arm or two hands on a Unitree G1, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

<p align="center"><img src="docs/assets/readme/g1-throws-hammer.webp" alt="A Unitree G1 with two hands throws a hammer from one hand to the other and brings it to green targets on both sides" width="880"></p>

<p align="center"><img src="docs/assets/readme/kuka-tools.webp" alt="One hand on a KUKA arm turns a spatula and a spoon in its fingers to follow green targets" width="880"></p>

Trained policies at real speed: the G1 throws a hammer from hand to hand to reach the next target (green), and one hand on a
KUKA arm turns a spatula and a spoon in its fingers. The tools are scans of real ones, from
[TACO](https://github.com/Satorinal/TACO) and [DexToolBench](https://github.com/tylerlum/simtoolreal).

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/play2perfect-dark.svg"><img src="docs/assets/readme/play2perfect-light.svg" alt="Goals reached per episode against training time on Play2Perfect's tool play (NablaEngine m33, simple hand shapes). NablaEngine (fork) on 4 GH200s reaches 20.8 goals, the score of Play2Perfect's released policy after 7 days on one A6000 (about 4 days on a GH200), in 6.5 minutes and ends at 36.3 after 1.0 h; on 1 GH200 it reaches 20.8 in 29 minutes and ends at 24.6 after 1.0 h. Play2Perfect's own PPO from scratch stays at 0 for the same 1 h. Training throughput with NablaEngine m45, exact hand shapes and scanned tools: 1.06 M samples per second on 4 GPUs, 3.8 times the 281k on one" width="880"></picture></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/speed-dark.svg"><img src="docs/assets/readme/speed-light.svg" alt="Physics steps per second with gradients on one GH200, at 1,024 and 4,096 worlds: NablaEngine (this fork, m38) 2.20 M and 3.23 M; MuJoCo Warp with pull request 1535 342k and 753k; MuJoCo C with finite differences on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k, and over 7 minutes per call at 4,096" width="880"></picture></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on GH200; MuJoCo C in float64 on 288 CPU cores). Charts from [NablaEngine](https://github.com/squarerootminusone/NablaEngine).

### Training speed

One hand on the arm, with exact hand shapes and [1,200 scanned tools](https://huggingface.co/datasets/squarerootminusone/superplay-scanned-tools), engine `m45`.
Other setups, such as the G1 with two hands: [PERFORMANCE.md](PERFORMANCE.md).

| GPUs | Worlds | Time per update | Samples per second |
|---|---:|---:|---:|
| 1× GH200 | 1,024 | 0.117 s | 281k |
| 1× GH200 | 2,048 | 0.171 s | 383k |
| 4× GH200 | 4×1,024 | 0.124 s | 1.06M |
| 4× GH200 | 4×2,048 | 0.174 s | 1.51M |
| 1× B200 | 2,048 | 0.153 s | 428k |
| 1× B200 | 4,096 | 0.267 s | 491k |

## Additions over Play2Perfect

- **Differentiable engine and trainer:** policies learn through the simulator's gradients, on
  [NablaEngine](https://github.com/squarerootminusone/NablaEngine) and
  [NablaPO](https://github.com/squarerootminusone/NablaPO), heavily extended for hands, tools and assembly.
- **Simpler reward.**
- **Heavy and deformable objects.**
- **Hand self-contact:** the fingers can't pass through each other or the palm.
- **Scanned real tools:** [1,200 tools](https://huggingface.co/datasets/squarerootminusone/superplay-scanned-tools) in their real shapes, a different
  one in each world, instead of boxes and capsules.
- **Game playing** (future).

## Layout

- `handplay/`: the tasks: scenes, rewards, evaluation and robots (Sharpa and Shadow hands, KUKA iiwa 14, Unitree G1).
- `configs/`: training configs and evaluation protocols.
- `tools/`: scripts that build assets, check, render and export.
- `docs/`, `notes/`: the codebase timeline and notes.

Contributing: [AGENTS.md](AGENTS.md).
