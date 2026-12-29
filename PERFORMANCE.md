# SuperPlay Performance & Physics Settings Guide

Canonical guide for SuperPlay end-to-end training throughput, runtime flags, and task physics presets. **Supersedes `NABLA_SETTINGS.md` and `notes/perf_handoff_20261217.md`.**

Record durable E2E findings here in git (always with provenance: `SuperPlay` SHA, `NablaEngine` SHA, `NablaPO` SHA, `XLA_FLAGS`, `DK_*`, `remat`, GPU) — not in harness-private memory.

Related layer docs:
- Task E2E baselines & physics presets (this file): `SuperPlay/PERFORMANCE.md`
- Engine CUDA / FFI / `DK_*` / profiler usage: `NablaEngine/PERFORMANCE.md`
- JAX / XLA / Optax / multi-GPU learner: `NablaPO/PERFORMANCE.md`

---

## 1. Current E2E Training Throughput

### Scanned Tools (exact hands, tools as exact surfaces)
Measured on 29 December 2026 with `NablaEngine m45` (`main`, which keeps large surface tables in a file beside the library) and the [1,200 tools](https://huggingface.co/datasets/squarerootminusone/superplay-scanned-tools) as `task.tool_file`. Configs as in the next two tables, every setting at its default, JAX 0.12.2, new trainings, one run each. One hand plays with 1,200 tools, the G1 with the 110 original sizes and no balls or boxes.

| Setup | Hardware | Worlds | Sec / update | Throughput | Updates | Against Play2Perfect's tools |
|---|---|---:|---:|---:|---:|---|
| One hand | 1× GH200 | 1,024 | **0.117 s** | **281k samples/s** | 600 to 1,290 | 10% more time |
| One hand | 1× GH200 | 2,048 | **0.171 s** | **383k samples/s** | 170 to 940 | 20% more |
| One hand | 4× GH200 | 4×1,024 | **0.124 s** | **1.06M samples/s** | 170 to 490 | 14% more |
| One hand | 4× GH200 | 4×2,048 | **0.174 s** | **1.51M samples/s** | 170 to 390 | 16% more |
| One hand | 1× B200 | 2,048 | **0.153 s** | **428k samples/s** | 170 to 690 | — |
| One hand | 1× B200 | 4,096 | **0.267 s** | **491k samples/s** | 170 to 410 | — |
| G1 | 1× GH200 | 1,024 | **0.370 s** | **177k samples/s** | 170 to 410 | 14% more than its mix of tools, balls and boxes |
| G1 | 1× GH200 | 2,048 | **0.588 s** | **223k samples/s** | 170 to 280 | 15% more |

The first row starts at update 600 because two other programs were compiling on the same GPUs until then.

### Play2Perfect's Own Tools (`configs/p2p_tools*.yaml`, 36 dofs, 32-step window)
Every setting at its default on `main` of 29 December 2026: `NablaEngine m45`, exact hand shapes, `remat: true`, `task.engine_knobs: DK_DEFER_BOX=1`, JAX 0.12.2. New trainings with `p2p_tools_readme.yaml`, one run each, mean over updates 170 to 890 (to 510 at 4,096 worlds, to 690 at 4×2,048). The B200 row is older. The Nsight times are the mean of 3 updates shortly after update 120; they took 116 ms each under the profiler, and the GPU idled 13 of them.

| Hardware | Worlds | Sec / update | Throughput | Nsight GPU breakdown (engine / matmul / XLA / copies) |
|---|---:|---:|---:|---|
| 1× GH200 | 1,024 | **0.106 s** | **309k samples/s** *(4 runs per node)* | 64.1 / 13.9 / 23.3 / 1.7 ms *(overlaps counted once)* |
| 1× GH200 | 2,048 | **0.142 s** | **461k samples/s** *(4 runs per node)* | — |
| 1× GH200 | 4,096 | **0.283 s** | **464k samples/s** *(4 runs per node)* | — |
| 4× GH200 (`jax.pmap`) | 4×1,024 | **0.109 s** | **1.20M samples/s** | — |
| 4× GH200 (`jax.pmap`) | 4×2,048 | **0.150 s** | **1.75M samples/s** | — |
| 1× B200 *(engine `m31`, simple hand shapes)* | 4,096 | **0.223 s** | **588k samples/s** *(613k @ 16k)* | 133.6 / 17.6 / 60.7 / 3.8 ms |

- **Against the rows of 28 December** (`m38`, `remat: false`, 0.102 s at 1,024 worlds): about the same speed. That setup (its four `DK_*` settings, JAX 0.12.0.1), run again over the same updates, takes 104.8 ms; today's defaults take 106.2.
- **More worlds on one GPU:** 2,048 worlds give 1.5 times the samples per second of 1,024. 4,096 give no more than 2,048.
- **Four GPUs:** 4×1,024 worlds give 3.9 times one GPU's samples per second.

### G1 Two-Hand Manipulation (64 dofs, 64-step window, 1× GH200)
`main` of 29 December 2026 (`NablaEngine m45`, defaults, `g1_play.yaml`, new trainings, 4 runs per node):

| Worlds | Sec / update | Throughput | Updates |
|---:|---:|---:|---|
| 1,024 | **0.324 s** | **202k samples/s** | 170 to 410 |
| 2,048 | **0.512 s** | **256k samples/s** | 170 to 280 |

`g1_play.yaml` changed on that day: elbows-down start, contacts between the two sides, twisting friction, one critic head per kind of object and more. The recipe before took 0.265 s and 0.425 s (0.267 s and 0.426 s with the scanned tools).

The older comparison below continues trained policies with other hands at 1,024 worlds, so its times can't be compared with these.

Measured on `NablaEngine m39` (named contact table for remat + single-split kinematics) vs an early `feat/surface-pairs` snapshot (`9e1eba7`), with `remat: true` and an older NablaPO fork (see provenance note in `NablaEngine/PERFORMANCE.md`; moving G1 onto `NablaPO main` saves an additional ~20–30 ms/update):

| Hands | Before (`9e1eba7`) | `m39` (contact table saved + kin split) | Speedup |
|---|---:|---:|---:|
| Dex5-S | 562 ms | 389 ms | 1.44× |
| Sharpa (W01) | 547 ms | 376 ms | 1.46× |
| Sharpa (W02) | 460 ms | 326 ms | 1.41× |
| Dex5-1 | 460 ms | 329 ms | 1.40× |

---

## 2. Current Runtime Environment & Sweep Settings (`m38+`)

### Engine (`DK_*`) — Do NOT Copy Legacy `m28` Env Blocks
Knobs like `DK_CONTACT_ROLL=1`, `DK_CCD_DOUBLE=1`, `DK_CY_POOL=1`, `DK_DEFER_CYL=1`, `DK_IW_HOIST=1`, `DK_FOREST_CHOL_WIDE=1`, `DK_FOREST_CCD_COOP=1`, and `DK_FOREST_FREE_GYRO=1` were **removed** in `m31+` and baked in as permanent defaults. Setting `DK_CONTACT_ROLL=1` now raises `ValueError` inside `nablaengine.config.frozen()`. Check `NablaEngine/docs/configuration.md` for live knobs.

Don't copy speed switches from old runs. A task carries its own in its YAML file, `task.engine_knobs`; the one-hand tasks and `g1_play.yaml` have `DK_DEFER_BOX=1` (`configs/_p2p_arm.yaml`: 113.7 to 106.2 ms per update with one hand, 286.5 to 265.0 on the G1 with its recipe of then). `DK_CCD_NT=2` and `DK_RF_DIV_OOL=1`, which older run scripts export, do nothing for one hand and nothing reliable for the G1. For a new task, find the settings with the engine's script (guide: `NablaEngine/docs/speed.md`) and write its last line into the config:

```bash
python ../NablaEngine/scripts/profile/tune.py -- -m nablapo.cli.train configs/NEW.yaml --out {out} --set run.updates=400
```

`DK_ADJ_GEOM_POOL=1` is the engine's default since `m44`; with an older engine set it too. Without it the contact gradients of the exact shapes are compiled into `k_adjoint`, which then takes about 100 ms of an update instead of 9.

One hand, exact shapes, 1,024 worlds, 1× GH200, `main` of the three repositories on 28 December 2026 (`SuperPlay d271efa`, `NablaEngine m43`, `NablaPO 6ee5a96`), one run each, mean ms per update over updates 170 to 410 (170 to 250 in the first row, 170 to 400 for `p2p_tools.yaml` with `remat: false`):

| Config | JAX | `DK_*` | `remat: false` | `remat: true` |
|---|---|---|---:|---:|
| `p2p_tools_readme.yaml` | 0.12.2 | none (pool off) | 268.9 | — |
| `p2p_tools_readme.yaml` | 0.12.2 | `DK_ADJ_GEOM_POOL=1`, `m44`'s default | 150.2 | — |
| `p2p_tools_readme.yaml` | 0.12.2 | the pool and the three above | 140.0 | **107.0** |
| `p2p_tools_readme.yaml` | 0.12.0.1 | the pool and the three above | 111.9 | **105.7** |
| `p2p_tools.yaml` | 0.12.2 | the pool and the three above | 143.8 | **103.6** |

### XLA & Learner Runtime
```bash
export XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE,+CUSTOM_CALL --xla_gpu_command_buffer_scheduling_mode=CONCURRENT --xla_gpu_graph_min_graph_size=1"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
export NABLAPO_HOST_AHEAD=1
```

- **World count on GH200 (`configs/_learner.yaml`):** `learner.num_envs: 1024` is the L1/shared-memory sweet spot on 132 SMs (≤1,056 worlds = 8 worlds/SM, leaving the rest of SM SRAM as L1 for exact hand distance grids, saving 0.11–0.15 ms/step).
- **Rematerialization (`configs/_learner_nm.yaml`):** `learner.window.remat: true` with `task.remat_names: true` (the default since 28 December 2026). Without it XLA stores every intermediate value for the backward with a kernel of its own, 9,476 kernels per update instead of 957, and an update of the one-hand tasks is slower on every setup measured (table above).
- **Unroll:** keep `learner.window.unroll: 1` with `CONCURRENT` CUDA graphs (`unroll=2 + CONCURRENT` deadlocks even on JAX `0.12.2`).
- **Sweeps / seeds (CUDA MPS):** packing 2 trainings/GH200 gives `+23%` aggregate work (`157 ms` each vs `96.6 ms` solo, 35 GB); 3 trainings/GH200 gives `+31%` (`221 ms` each, 52 GB), bit-identical (measured on P2P 1,024 worlds; shrinks as scenes grow).
- **Stall watchdog:** external job runners should monitor `log.jsonl` growth (e.g. kill & resume after 300 s stall) in case a CUDA graph hangs right after `compiled the update`; if that occurs, drop `CONCURRENT` first.

---

## 3. Physics & Contact Regime Matrix

| Task / Physics Regime | `timestep` (train / play) | `cone` / `impratio` | `obj_solimp` / `obj_solref` / `obj_solmix` | Extra Task / Engine Flags |
|---|---|---|---|---|
| **Slow dexterous manipulation** (`< 1 m/s`, P2P 1,200 tools) | `6.67 ms` / `3.33 ms` | `elliptic` / `5` | `0,0.97,0.002,0.5,2` / `0.02,1` / `10000` | `hand_shapes: exact`, `adj_clamp_kv: 1`, no static `hand_margin` |
| **Fast impacts / catching — primitives** (`2–4 m/s`, ball / sphere / capsule) | `3.33 ms` / `3.33 ms` *(cleanest grads: `2.50 ms`)* | `elliptic` / `5` | `0,0.97,0.003,0.5,2` / `0.02,1` / `10000` | `adj_clamp_kv: 1`, `critic_extra: objvel` |
| **Fast throwing / release** (saturated arm & wrist torques) | Match catch (`3.33` or `2.50 ms`) | `elliptic` / `5` | `0,0.97,0.002..0.003,0.5,2` / `0.02,1` / `10000` | `adj_clamp_kv: 1`, `arm_torque: real`, `arm_damping_ratio: 0.8`, `arm_damping_joints: 4` |
| **Tight-clearance assembly** (`<= 1 mm` peg-in-hole) | `2.00–3.33 ms` / same | `elliptic` / `5–10` | Narrow (`width <= 0.001`) or default | `nativeccd: true` |
| **Soft / deformable objects & fingertips** | `2.00–3.33 ms` | `elliptic` / `5` | `dent_law` (`p > 1`), `obj_condim: 4` | `DK_ANCHOR`, `DK_ANCHOR_SPIN` |
| **MuJoCo C parity & exact gradcheck** | Target `timestep` | Match model | Match model | `DK_FP64=1`, `jax_enable_x64=True`, `nativeccd: true` |

### YAML Snippets & Sizing Rules

Slow manipulation (`configs/p2p_tools.yaml` family):
```yaml
task:
  timestep: 0.006666666666666667       # 6.67 ms train (3 substeps per 50 Hz ctrl step)
  play_timestep: 0.0033333333333333335 # 3.33 ms eval/record
  cone: elliptic
  impratio: 5.0
  obj_solimp: "0,0.97,0.002,0.5,2"     # 2 mm soft onset (1–2 mm safe; never >= 5 mm)
  obj_solref: "0.02,1"
  obj_solmix: 10000.0                  # object onset wins without overwriting mu_tip=1.0
  adj_clamp_kv: 1
```

Fast primitive catch/throw (`configs/_throw_base.yaml` family — 0.0% tunneling at 2–4 m/s, 1.2% `ball_vz` grad error at 3.33 ms, 0.4% at 2.50 ms):
```yaml
task:
  timestep: 0.0033333333333333335      # 3.33 ms fast default (or 0.0025 for cleanest grads)
  play_timestep: 0.0
  cone: elliptic
  impratio: 5.0
  obj_solimp: "0,0.97,0.003,0.5,2"     # 3 mm beats 2 mm on balls (2–3x fewer jumps)
  obj_solref: "0.02,1"
  obj_solmix: 10000.0
  adj_clamp_kv: 1
  critic_extra: objvel
```

Sizing formulas for a new scene with impact speed `v_max` and thinnest colliding link `t_min`:
1. **Anti-tunneling timestep:** $h \le 0.6\, t_{\min} / v_{\max}$ (Sharpa + tennis ball at 4 m/s: `3.33 ms` = 0% tunneling; `6.67 ms` tunnels).
2. **Soft-onset width (`obj_solimp: "0,0.97,width,0.5,2"`):** `~0.25–0.5 * v_impact * h`, capped by grasp stiffness (`1–2 mm` precision tools, `3 mm` balls, `<= 1 mm` tight assembly).
3. **Always pair with `obj_solmix: 10000.0`:** overrides hand `solimp` without `priority=1` clobbering fingertip `mu_tip=1.0`.

---

## 4. Known Physics Anti-Patterns — Do Not Use

| Setting | Why It Fails (Measured Evidence) | Use Instead |
|---|---|---|
| `cone: pyramidal` + `impratio: 1` | Divides `invw` on all 4 pyramid rows (10× softer normal + friction): 2–3× slower learning, -22% goals. | `cone: elliptic` + `impratio: 5` |
| Backward saltation / switch-time adjoint patches (`jump`, `jump_exact`) | `p99 |grad|` explodes to `2e5–8e6` at grazing fingertips (~50% sign agreement), hurts RL (`0.94 → 0.72`), 1.5× slower. | Smooth forward onset (`dmin=0`, `width=1–3 mm`, `p=2`) + appropriate `h` |
| `obj_solimp` `width >= 5 mm` on grasps | Softens grasp too much (drops `0.31 → 0.51`, goals `-14%`). | `width = 1–2 mm` (tools) or `3 mm` (balls) |
| Static `10–20 mm` `hand_margin` / `pair_margin` on convex meshes | Disables fast discrete path, floods `k_ccd` (`20–50%+` slower), risks `MAXCON` drops. | `margin = 0` + smaller `h` (`2.5–3.33 ms`) |
| `contact_surrogate: true` for onset fixes | Only smooths cone-zone switches inside active contacts; refuses `elliptic` and `margin`. | `elliptic` + `dmin=0` soft onset |
| `adj_clamp_kv: 0` with real torque limits | Leaves `-kv * lambda` in adjoint at saturated `forcerange` (up to `170%` grad error). | `adj_clamp_kv: 1` |
| `arm_damping_ratio: 0.8` on all 7 iiwa joints | Wrist joint 7 rattles above 8 Hz. | `arm_damping_joints: 4` (joints 5–7 keep P2P damping) |
