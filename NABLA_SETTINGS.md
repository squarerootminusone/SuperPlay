> [!WARNING]
> **SUPERSEDED (28 Dec 2026):** Do not copy Section 2's legacy `m28` `DK_*` environment block — those knobs (`DK_CONTACT_ROLL=1`, `DK_CCD_DOUBLE=1`, `DK_CY_POOL=1`, etc.) were removed as permanent defaults in `m31+`, and setting `DK_CONTACT_ROLL=1` raises `ValueError` in `nablaengine.config.frozen()`.
>
> Use the canonical living docs instead:
> - **SuperPlay physics presets & E2E baselines:** [`PERFORMANCE.md`](PERFORMANCE.md)
> - **Engine CUDA / FFI / `DK_*`:** `NablaEngine/PERFORMANCE.md`
> - **JAX / XLA / learner:** `NablaPO/PERFORMANCE.md`

# NablaEngine & Play2Perfect — Global Physics & Training Settings Guide

Practical presets and rules of thumb across all `NablaEngine` (`m28+`) and `play2perfect-*` tasks. Every recommendation below is backed by Clariden GH200 measurements (`kinkfix*`, `softonset3`, `contact-gradient-memo`, and `throw-base` job `4258301`).

---

## 1. Quick-Pick Regime Matrix

| Task / Physics Regime | `timestep` (train / play) | `cone` / `impratio` | `obj_solimp` / `obj_solref` / `obj_solmix` | Extra Engine Flags | GH200 Speed (`B=1024`, 32-step) |
|---|---|---|---|---|---|
| **Slow dexterous manipulation** (`< 1 m/s`, P2P 1,200 convex/cyl tools) | `6.67 ms` / `3.33 ms` | `elliptic` / `5` *(legacy P2P: `pyramidal` / `10`)* | `0,0.97,0.002,0.5,2` / `0.02,1` / `10000` | `DK_SPEC_PRED=0`, no static `hand_margin` | `~190 ms` |
| **Fast impacts / catching — spheres & capsules** (`2–4 m/s` ball catch) | **`3.33 ms` / `3.33 ms`** *(cleanest grads: `2.50 ms`)* | `elliptic` / `5` | **`0,0.97,0.003,0.5,2`** / `0.02,1` / `10000` | `DK_SPEC_PRED=0`, `adj_clamp_kv=1` | **`76.8 ms`** (`3.33 ms`) / **`102.8 ms`** (`2.50 ms`) |
| **Fast throwing / release** (saturated arm & wrist torques) | Match catch (`3.33` or `2.50 ms`) | `elliptic` / `5` | `0,0.97,0.002..0.003,0.5,2` / `0.02,1` / `10000` | **`adj_clamp_kv=1`**, `arm_torque=real`, `arm_damping_joints=4` | `77–103 ms` |
| **Fast impacts — convex/mesh at `6.67 ms`** *(only if `3.33 ms` is wall-clock bound)* | `6.67 ms` / `6.67 ms` | `elliptic` / `5` | `0,0.97,0.002,0.5,2` / `0.02,1` / `10000` | Opt-in `DK_SPEC_PRED=1` + `pair_gap` *(needs vel-gated OBB + no dup adj walk first)* | TBD |
| **Tight-clearance assembly** (`<= 1 mm` peg-in-hole) | `2.00–3.33 ms` / same | `elliptic` / `5–10` | Narrow (`width <= 0.001`) or hard (`dmin=0.9`) | `DK_CCD_DOUBLE=1`, `nativeccd=true` | Scene-dependent |
| **Soft / deformable objects & fingertips** (squash ball, foam, no-slip) | `2.00–3.33 ms` | `elliptic` / `5` | `dent_law` (`p > 1`), `obj_condim=4` | `DK_ANCHOR`, `DK_ANCHOR_SPIN`, `DK_FP64=0` | Scene-dependent |
| **MuJoCo C parity & exact gradcheck** | Target `timestep` | Match model | Match model | `DK_FP64=1`, `jax_enable_x64=True`, `nativeccd=true`, `DK_SORT_CONTACTS=1` | Eval only |

---

## 2. Universal GH200 / `NablaEngine m28` Baseline Environment

Always start from these switches (the cluster environment scripts and launchers are kept outside this repository):

```bash
# Engine speed & accuracy switches (NablaEngine m28 / ne-7fee353+)
export DK_FP64=0
export DK_CCD_DOUBLE=1          # float64 GJK/EPA inside float32 build (prevents tie jitter)
export DK_FOREST_FREE_GYRO=1
export DK_FOREST_CCD_COOP=1
export DK_FOREST_CHOL_WIDE=1
export DK_FFI_CMDBUF=1          # CUDA graph / command buffer recording
export DK_IW_HOIST=1            # cache per-world invweight0 once per step
export DK_CY_POOL=1             # pooled cylinder dual pass (works with elliptic in m28+)
export DK_CCD_NT=2
export DK_DEFER_CYL=1
export DK_CONTACT_ROLL=1
export DK_DEFER_BOX=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
```

Universal learner / task switches:
- `learner.window.remat=true`, `task.remat_names=true`, `%XLA=cbw` (CUDA graphs, independent kernels side by side)
  - If a run stops right after `compiled the update` with the GPU at 0%, first drop
    `--xla_gpu_command_buffer_scheduling_mode=CONCURRENT`: a test with the window's loop unrolled hung that way at 2,048 worlds.
  - The launcher (`run_arms.sh`, not in this repository) monitors log growth (`STALL_SEC=300`, `MAX_RESTARTS=2`) and kills/resumes stalled arms automatically (`STALL_SEC=0` disables).
  - For sweeps/seeds, opt-in CUDA MPS (`MPS_PER_GPU=2` or `3` in `run_arms.sh`, default `1` = off) packs 2–3 trainings per GH200 (`+23–31%` aggregate work/GPU, bit-identical).
  - `learner.window.unroll` (default `1`): leave at `1` with `--xla_gpu_command_buffer_scheduling_mode=CONCURRENT`; `unroll=2 + CONCURRENT` deadlocks even on `JAX 0.12.2` (`m33` from scratch, 3/3 runs hung within 17 s), and dropping `CONCURRENT` costs `+8 ms/update`.
- `task.adj_clamp_kv=1` (exact adjoint at saturated actuator torque limits)
- `task.iterations=10`
- `task.quat_sign="continuous"`
- `task.arm_torque="real"`, `task.arm_damping_ratio=0.8`, `task.arm_damping_joints=4` (keeps joints 5–7 at P2P damping so wrist joint 7 does not rattle > 8 Hz)

> **Clariden `/capstor` fallback:** If `/iopsstor` hangs in `squashfs-mount` / `cl_sync_io_wait`, use `ROOT=/capstor/scratch/cscs/paulmist/p2p-cap28`, `ENVSH=env-cap28.sh`, and `UENV_REPO=/capstor/scratch/cscs/paulmist/ne-implicit/.uenv`.

---

## 3. Detailed Recipes by Regime

### A. Slow / Quasi-Static Dexterous Manipulation (`< 1 m/s`, P2P Tools)

Use when objects move slowly in-hand (`< 1 m/s`) and you have many heterogeneous convex/cylinder meshes (`objects="p2p"`).

```yaml
task:
  timestep: 0.006666666666666667        # 6.67 ms train (3 substeps per 50 Hz ctrl step)
  play_timestep: 0.0033333333333333335  # 3.33 ms eval/record (halves grasp chatter)
  cone: elliptic
  impratio: 5.0
  obj_solimp: "0,0.97,0.002,0.5,2"      # 2 mm soft onset (1-2 mm safe; never >= 5 mm)
  obj_solref: "0.02,1"
  obj_solmix: 10000.0                   # object onset wins without overwriting mu_tip=1.0
  adj_clamp_kv: 1
```

- **Why:** In Clariden P2P runs, `elliptic + impratio=5` (`kf7_ell_i5`) and `dmin=0, 2 mm, tc=20 ms` (`kf4_on2tc`) both cut drops and rattle (`j95`: `27.4 N → 6.7–9.9 N`) while matching/beating baseline goals (`23–24` vs `20–22`).
- **Keep `DK_SPEC_PRED=0`:** Issue #6 onset error is negligible at `< 1 m/s`, and speculative margins on convex/mesh tools flood `k_ccd` (`20–50%+` slowdown).

### B. Fast Impacts & Catching — Primitives (`2–4 m/s`, Ball / Sphere / Capsule)

Use for ball catching, tossing, juggling, or any `2–4 m/s` primitive impact into a dexterous hand.

```yaml
task:
  timestep: 0.0033333333333333335   # 3.33 ms (fast default: 76.8 ms / 32-step @ B=1024)
  # timestep = 0.0025               # 2.50 ms (cleanest grads: 102.8 ms / 32-step @ B=1024)
  play_timestep: 0.0                # match training timestep (no train/play shift)
  cone: elliptic
  impratio: 5.0
  obj_solimp: "0,0.97,0.003,0.5,2"  # 3 mm beats 2 mm on balls: 2-3x fewer jumps, 0% speed cost
  obj_solref: "0.02,1"
  obj_solmix: 10000.0
  adj_clamp_kv: 1
  critic_extra: objvel              # ball velocity in critic is critical for pre-contact interception
```

**Measured Clariden GH200 comparison (`job 4258301`, iiwa 14 + Sharpa + 67 mm tennis ball, `DK_SPEC_PRED=0`):**
- P2P default (`pyr, imp=10, hard, 6.67 ms`): `60–100%` tunneling at 2–4 m/s, `2461%` `ball_vz` grad error, `20.2%` arm-ctrl grad error.
- Soft onset at `6.67 ms` (`ell, imp=5, w=2 mm`): still `7–8.6%` tunneling and `283%` `ball_vz` grad error.
- **`ell, imp=5, w=3 mm` at `3.33 ms`**: **0.0% tunneling** at 2/3/4 m/s (`min_dz >= +10.1 mm`), **1.2%** `ball_vz` grad error (5 jumps), **0.0–0.3%** arm-ctrl grad error, **`76.8 ms`** at `B=1024` (**2.5× faster** than P2P's `~190 ms`), **`119.8 ms`** at `B=2048`.
- **`ell, imp=5, w=3 mm` at `2.50 ms`**: **0.0% tunneling**, **0.4%** `ball_vz` / **2.1%** `palm_dist` grad error (4 jumps), **`102.8 ms`** at `B=1024` (**1.9× faster** than P2P). MuJoCo C `f64` parity after 8-step catch: `1.49 mm` max ball pos error (`0.90 mm` at `3.33 ms`).
- **Training recipe note:** Contact-onset gradients are solved by the config above; the main learning bottleneck for catching is **zero pre-contact gradient when missing the ball**. Use `critic_extra="objvel"` (or `"p2p"`), intercept shaping, and a ball-in-hand / short-toss curriculum.

### C. High-Speed Throwing / Release

- **Physics:** Contact separation (`f_n -> 0`) is already continuous (no issue #6 jump at release). Use the same `elliptic + impratio=5 + dmin=0 (2–3 mm)` stack as catching — **elliptic** is important so lateral release spin/direction is isotropic instead of axis-biased by a 4-facet pyramid.
- **Actuation & gradients:**
  - Keep `adj_clamp_kv=1`, the default (prevents up to `170%` gradient error when arm/wrist/finger torques hit `forcerange`).
  - Keep `arm_torque="real"` and `arm_damping_ratio=0.8` with `arm_damping_joints=4`.
  - Standard P2P `d_arm=0.003` is intentionally slow for fine tool placement; for throwing swings, increase `d_arm` / `arm_d` (e.g. `0.015–0.04` rad/step) and test `arm_ff` (velocity feedforward, `0.5–1.0`) to reduce servo lag during fast swings.

### D. Fast Impacts — Convex / Mesh Objects (Only When `3.33 ms` Is Too Slow)

- A single sphere has no convex `k_ccd` stragglers, so `2.5–3.33 ms` with `DK_SPEC_PRED=0` is already 2× faster than P2P.
- Only if you later need **`6.67 ms` catching of fast convex meshes**, enable the opt-in speculative contact branch (`NablaEngine-specpred`, branch `feat/spec-pred`, `DK_SPEC_PRED=1` + `pair_gap = pair_margin` on object–hand/table pairs only) **after** doing two mandatory optimizations:
  1. Remove the duplicate `spec_pred_vv` ancestor walk inside `adj_contact_one` (avoids `sm_90a` 128-reg spill).
  2. Velocity-gate broadphase / OBB cull (`h * v_rel`) so non-approaching convex pairs do not flood `k_ccd`.

### E. Tight-Clearance Assembly (`<= 1 mm` clearance)

- Avoid `width >= 2–3 mm` (can make tight socket walls feel mushy); keep `width <= 0.0005–0.001` or default `solimp`.
- Use `timestep = 0.002–0.00333`, `cone = "elliptic"`, `impratio = 5–10`, `DK_CCD_DOUBLE = 1`, and `nativeccd = true` (matches MuJoCo C on cylinder/box pairs).

---

## 4. Sizing Formulas for New Objects / Speeds

When designing a new scene with impact speed `v_max` and thinnest colliding link thickness `t_min`:

1. **Anti-tunneling timestep:**
   $$h \le \frac{0.6 \, t_{\min}}{v_{\max}}$$
   - For Sharpa hand + tennis ball (`v_max = 4 m/s`), `h = 3.33 ms` (`13.3 mm/step`) gives `0%` tunneling; `h = 6.67 ms` (`26.7 mm/step`) tunnels.
2. **Soft-onset width (`obj_solimp = "0,0.97,width,0.5,2"`):**
   - Pick `width` in `1–3 mm` so the contact ramps smoothly over `~0.25–0.5 * v_impact * h`, capped by grasp stiffness:
     - **Tools / precision grasps:** `1–2 mm` (`0.001`–`0.002`)
     - **Balls / fast catch (`r >= 25 mm`):** `3 mm` (`0.003`)
     - **Tight clearance (`<= 1 mm` gap):** `<= 1 mm` (`0.0005`–`0.001`)
3. **Always pair `obj_solimp` / `obj_solref` with `obj_solmix = 10000`:** Ensures the object's contact impedance overrides the hand's default `solimp` without using `priority=1` (which would wipe out fingertip `mu_tip=1.0`).

---

## 5. Known Anti-Patterns — Do Not Use

| Setting | Why It Fails (Measured Evidence) | Use Instead |
|---|---|---|
| `cone="pyramidal"` + `impratio=1` | Divides `invw` on **all 4 pyramid rows**, making both normal and friction 10× softer. Causes 2–3× slower early learning (`kf5_noisy_i1o1`), `-22%` goals (`kf_imp1`), and higher grip force to fight slip. | `cone="elliptic"` + `impratio=5` (decouples tangential `R_t = R_n / impratio` from normal). |
| Backward saltation / switch-time adjoint patches (`jump`, `jump_exact`, issue #6 family) | `p99 \|grad\|` explodes to `2e5–8e6` at grazing fingertip contacts; ~50% sign agreement (coin flip); hurts RL (`0.94 → 0.72`) and slows training `1.5×`. | Smooth forward onset (`dmin=0`, `width=1–3 mm`, `p=2`) + appropriate `h`. |
| `obj_solimp` `width >= 5 mm` on grasps | Softens grasp too much (`softonset3`: drops jump `0.31 → 0.51`, goals `-14%`). | `width = 1–2 mm` (tools) or `3 mm` (balls). |
| Static `10–20 mm` `hand_margin` / `pair_margin` on convex meshes | Disables fast discrete box/mesh path, floods `k_ccd` (`20–50%+` slower), and risks `MAXCON` silent contact drops. | `margin = 0` + smaller `h` (`2.5–3.33 ms`) for primitives; velocity-gated margin only if ever needed for convex catching. |
| `contact_surrogate=True` for onset fixes | Only smooths cone-zone switches inside active contacts; does not fix `d=0` onset and refuses `elliptic` and `margin`. | `elliptic` + `dmin=0` soft onset. |
| `adj_clamp_kv=0` with real torque limits | Leaves `-kv * lambda` in the adjoint when actuator hits `forcerange` → up to `170%` gradient error on saturated servos. | `adj_clamp_kv=1`. |
| `arm_damping_ratio=0.8` on all 7 iiwa joints | Joint 7 rattles above 8 Hz. | `arm_damping_joints=4` (joints 5–7 keep P2P damping). |
