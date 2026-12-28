> [!WARNING]
> **SUPERSEDED (28 Dec 2026):** Historical `m13`/`m17` profiling snapshot from 17–18 Dec 2026 (references removed flags like `DK_CONTACT_ROLL`, `DK_CY_POOL`, `DK_IW_HOIST`, and deleted `bptt/clariden/` paths).
>
> Use the canonical living docs instead:
> - **Engine CUDA / FFI / profiler:** `NablaEngine/PERFORMANCE.md`
> - **JAX / XLA / learner:** `NablaPO/PERFORMANCE.md`
> - **SuperPlay E2E baselines & physics presets:** [`../PERFORMANCE.md`](../PERFORMANCE.md)

# Handoff: NablaEngine speed on the Play2Perfect setup (17 Dec 2026)

This note is for a thread that picks up the speed work on our Play2Perfect (P2P) port. It covers the setup, the engine,
the two profiles that exist, what the kernel-level numbers say and where everything lives. All numbers are from
Clariden (GH200, one GPU per run).

## The setup we train

The default is `bptt/configs/p2p_tools.toml` on local `main` of `play2perfect-repro` (no git remote; other threads
commit there too). Its header lists every change with its date. In short:

- A KUKA iiwa 14 with a Sharpa hand turns and moves one of Play2Perfect's 1,200 procedural tools (hammers,
  screwdrivers, markers, spatulas, erasers, brushes; 7 to 539 g) through a chain of goals, up to 50 per 120 s episode.
  A goal counts within 2 cm and 15 degrees. Score: goals per episode on `configs/eval_p2pchain_2cm.toml`, and the
  share of episodes with at least one goal.
- Round handles are capsules since 17 Dec (`task.obj_capsule = true`), as Play2Perfect's Isaac Lab import does.
  Every world has its own tool, so the engine runs per-world geometry, mass and inertia
  (`task.invweight = "per_world_mass"`).
- The arm is position-servoed. Its targets move at most 0.21 to 0.70 rad/s per joint (`task.arm_d`, fitted from the
  goals), with 80% velocity feed-forward (`task.arm_ff`), damping ratio 0.8 on joints 1 to 4, and the real iiwa's
  torque limits. The table, arm base and start pose are Play2Perfect's.
- Learner: NablaPO (backprop through the simulator over 32-step windows, a critic, a target-regression step), 1,024
  training worlds, 4,096 collector worlds, 150 Hz physics with 10 solver iterations. Actor is a one-frame MLP.
- Not in the default: Play2Perfect's action and observation delays and tool-pose noise (`task.delay_*`,
  `task.noise_obj_*`). Training with them changes which speed limit wins (see the damping study).

The user decides any change to this default. Options are fine as long as they are off by default.

## The engine

NablaEngine lives in `squarerootminusone/NablaEngine` (public). Engine changes go there as `feat/<name>` branches,
never as patch files in this repo. Its status board is https://paulm.ist/NablaEngine/; any thread that changes or
benchmarks the engine keeps it current (edit `parity/report/status.py` on its `main`, publish with
`bash tools/publish_status.sh`; `parity/report/README.md` says which section to touch).

The P2P default runs m17 (`b964795`, "Up to 4,095 constraint rows per world", full validate 523/524) since the evening
of 17 Dec. Environment: `bptt/clariden/env-m17.sh`, which sets the speed switches `DK_FFI_CMDBUF=1 DK_IW_HOIST=1
DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1` (bitwise the same results, faster). Arms on it also need
`learner.window.remat=true|task.remat_names=true|%XLA=cbw`. Earlier: m15 `f158abe`, m13 `6111678`. Every job logs
the engine commit from `$HP_ENGINE/ENGINE_COMMIT`. Main has no single engine switch: each launcher names its env file.
There is no Lyra m17 env yet.

The engine's kernels: `k_pre` and `k_pre_a` (forward, before the contact solve), `k_post` (forward, after it),
`k_adjoint` (the backward pass), `k_ccd` (collision detection) and `k_cyp_job` (cylinder pairs). The critic and
actor matmuls are XLA's (cuBLAS `nvjet`, CUTLASS `Kernel2`, `sm80_xmma ... ffma`).

## Profile 1: Nsight Systems and Compute on m13, cylinder handles (this thread)

The default as of 17 Dec afternoon, before capsules and m17, updates 30 to 33. Scripts:
`damping/clariden/prof/` on branch `damping` of worktree `play2perfect-damping` (`prof.sbatch`, `wrap.sh`,
`arms.txt`, `arms_ncu.txt`, `analyze.py`, `ncu_sum.py`). Outputs on Clariden in
`/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/runs/prof/` (`sys.sqlite`, `sys_prof.json`, `ncu_<kernel>.ncu-rep`
and `.csv`, `ncu_sum.json`).

System level, 4 updates in 1,419 ms under tracing (about 0.31 s per update without it):

- The GPU is busy 87% of the time. 81,185 kernels, 99% inside CUDA graphs, median 1.8 us. The CPU runs ahead of the
  GPU (graph launch latency p50 45 ms), so the GPU sets the pace.
- The engine takes about 70% of GPU time: `k_adjoint` 368 ms, `k_cyp_job` 186, `k_post` 148, `k_ccd` 66, `k_pre_a`
  56, `k_pre` 30.
- DRAM read and write about 4% each of peak, tensor pipes 3%. Peak memory 34 GB.
- With CUDA graphs off (`DK_FFI_CMDBUF=0`) the steady state is the same, but compile takes 28 s instead of 5 s.

Per kernel (Nsight Compute, `--set full`, one launch each, picked by launch count because the NVTX filter matched
nothing):

| Kernel | Time per launch | Registers | Occupancy max / achieved | SM busy | DRAM | L2 hit | Biggest stall |
|---|---|---|---|---|---|---|---|
| k_cyp_job | 1.88 ms | 255 | 12.5 / 8.8% | 7% | 1.4% | 98% | no instruction (71%) |
| k_post | 452 us | 168 | 18.8 / 13.7% | 25% | 1.0% | 83% | no instruction (26%), wait (24%) |
| k_ccd | 202 us | 255 | 12.5 / 4.4% | 4.5% | 0.5% | 97% | wait (46%) |
| k_pre_a | 163 us | 128 | 25 / 15.8% | 19% | 3.5% | 88% | no instruction (28%) |
| k_adjoint | 126 us | 255 | 12.5 / 11.9% | 29% | 1.2% | 88% | long scoreboard (28%) |
| k_pre | 85 us | 128 | 25 / 23.2% | 42% | 2.0% | 91% | long scoreboard (21%) |
| Kernel2 (CUTLASS SIMT sgemm) | 62 us | 202 | 12.5 / 12.5% | 78% | 3.4% | 88% | none dominant |
| nvjet (cuBLAS) | 56 us | 168 | 18.8 / 14.7% | 85% | 23% | 85% | long scoreboard (47%) |

What these numbers say:

- The engine kernels are not limited by memory bandwidth: DRAM 0.5 to 3.5%, L2 hit rates 83 to 98%.
- They are limited by latency with too few warps. The engine launches blocks of 32 threads with up to 255 registers
  per thread, which caps an SM at 8 warps (12.5%). Each scheduler then holds 1 to 2 warps, of which 0.1 to 0.3 are
  ready, so it issues an instruction on 9 to 35% of cycles.
- `k_cyp_job` waits on instruction fetch 71% of the time (17 cycles per instruction), the usual sign of a large,
  branchy kernel missing the instruction cache.
- `k_ccd` reaches a third of its low maximum occupancy; Nsight flags uneven work across blocks.
- The critic matmuls run in fp32 on the ordinary cores, not the tensor cores.

## Profile 2: Nsight Systems on m17, capsule handles (another thread)

`bptt/clariden/prof17.sbatch` and `prof17.txt` on main (commit c34e8c2), updates 60 to 63, output
`/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/prof17/default_m17_nsys.txt` (stage breakdown by
`nsys_breakdown_t.py`). This is the current default.

- Window 878 ms for 4 updates, against 1,419 ms in profile 1.
- The actor step takes 597 ms of it: `k_adjoint` 170 ms, `k_post` 95, `k_pre` 70, XLA fusions 131, matmuls 73.
- `k_cyp_job` and `k_ccd` no longer appear among the top kernels. Capsules took the cylinder-pair path out, and the
  earlier capsule bench measured collision at 0.18 against 0.84 ms per launch. So profile 1's two worst kernels are
  mostly gone from the default; `k_adjoint`, `k_post` and `k_pre` are what is left.
- The forward matmuls are `sm80_xmma_gemm_f32f32 ... ffma`, fp32 on the ordinary cores as in profile 1.

## Open directions (not tried)

- Run Nsight Compute on the m17 capsule default (`k_adjoint`, `k_post`, `k_pre` and the top matmuls) before
  changing anything: profile 1's per-kernel table is for m13 and cylinders. `wrap.sh` with `NCU_K`, `NCU_S`
  (launches to skip, 30 updates times launches per update) and `NCU_N` does it; `ncu_sum.py DIR` summarises.
- Fewer registers or larger blocks for `k_adjoint`, `k_post`, `k_pre` (`__launch_bounds__`, `-maxrregcount`, or
  splitting state), and check for spills. That is an engine change: a `feat/` branch in NablaEngine, validated
  bitwise against MuJoCo C as its board requires.
- TF32 for the actor and critic matmuls is a learner precision change, so it needs the user's say and a training
  check, not only a speed check.

## Running jobs and conventions

- Slurm only through `cbatch`, `ccontrol`, `ccancel` (cluster name `CSCS`); update a job's ETA with
  `ccontrol update <id> --eta ...` when it moves. Never submit unasked. No compute on the Mac.
- Track runs in Cockpit (project "Play2Perfect reproduction").
- Round sm is queued as of 17 Dec, 23:38 (this thread): four speed limits (fitted, fitted x 1.3, 0.5 and 1.0 rad/s),
  each with Play2Perfect's tool masses and with real ones (`task.obj_mass=real`, new option, ranges from retail listings, main 5ed87c0), seed 0 on 2 nodes,
  9,200 updates on m17. Check job 4216442 passed, trainings 4216520 (P2P masses) and 4216521 (real, `configs/p2p_tools_realmass.toml`), outputs
  `/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/runs/sm`. Its `log.jsonl` files give clean seconds per update on
  m17 for both mass settings.

## Results of 18 Dec (GPU utilization thread)

Clariden, one GH200 per run, m17, root `/iopsstor/scratch/cscs/paulmist/p2p-util-20261218`, scripts
`bptt/clariden/util/` (util.sbatch with phase files; speed.py, gaps.py, analyze.py, ncu_sum.py), Cockpit "GPU
utilization of the m17 default at 2,048 worlds".

- Trainings launched through `timing/nabla_runs.sh` (learner `nm`) run **2,048 worlds**: its NM preset sets
  `learner.num_envs=2048`, which overrides `p2p_tools.toml`'s 1,024. Profile 2 (prof17) forced 1,024. Profile 1's
  launches (grid 2,048) were actor launches. Not every round runs 2,048: the absabl rounds (e.g. the v1_* reward runs)
  ran 1,024. On m17, four runs per node: 1,024 worlds 0.163-0.172 s per update (~197k samples/s), 2,048 worlds
  0.257-0.263 s (~252k samples/s).
- At 2,048 worlds the update is GPU-bound: without stage timers, GPU work fills ~96% of a clean update (0.25-0.26 s).
  The stage timers of nsys mode (`NABLAPO_STAGE_TIMERS=1`) add the idle that profile 2 showed.
- Per update (2,048 worlds): engine 162 ms (k_adjoint 94, k_post 37, k_pre 31), XLA fusions 60 ms (~14,000 kernels,
  12.5 ms of them under 2 us each), matmuls 27 ms (fp32 SIMT; Muon's Newton-Schulz at precision "highest" is the
  likely owner: the actor and critic layers already run bf16x).
- Seconds per update (5 min each): four runs per node 0.260-0.263, alone 0.251; NUMA binding (`BIND_NUMA=1` in
  nabla_runs.sh) 0.257; host one update ahead (`NABLAPO_HOST_AHEAD=1`, learner patch
  `bptt/nablapo_patches/host_ahead.patch`, copy `NablaPO-util`) 0.258. Together worth 1-4%.
- XLA: the default (remat with named residuals) 0.253 s beats no remat (0.271 s, 13.6 GB) and remat without named
  residuals (0.316 s). The largest per-step fusions are the observation builder (`loop_concatenate_fusion.5`, 141 dims
  in bf16 and f32, 287 us per step for 289k numbers: recomputed shared terms) and two qpos transposes (94 us each).
- Register caps (NablaEngine `feat/sm90-forest-adj-cap` 0edde97: `DK_SM90_FOREST_ADJ_N=N`; existing
  `DK_FOREST_POST_CAP=1`): bitwise equal to the uncapped build on the tool scene (`bptt/tools/bitcheck.py`, with
  `XLA_FLAGS=--xla_gpu_deterministic_ops=true`; without it two plain runs already differ) but at most 4% faster
  (k_adjoint 168: 0.252, 128: 0.256, k_adjoint+k_post 128: 0.247, against 0.257).
- Why: k_adjoint (4.1 ms per launch, 1.94 waves) waits for instructions 71-78% of the time. Its SASS is 403 KB, 139 KB
  of it hot, above the ~128 KB instruction cache; the stalls are spread over the whole code (capacity, not one loop).
  k_pre 34% (242 KB), k_post 12% (384 KB). The lever is a smaller hot k_adjoint (rolled loops, `__noinline__` rare
  pair VJPs, a split by phase), checked with bitcheck.py and the parity chain. NablaEngine board: Open directions.

## Results of 18 Dec, part 2: observation builder and k_adjoint code size (1,024 worlds, Clariden)

- `task.obs_barrier=true` (optimization_barrier on the shared poses and on the observation pieces before the join) is bitwise equal to the default (deterministic XLA ops: observations, states, rewards, gradient). It gives no measurable gain at 1,024 worlds. The 141-entry concat fusion takes only 2.0 ms per update there (62 µs x 32). Total XLA fusion time fell by 1 ms of ~200 ms. Benches: 0.1644 / 0.1700 s per update with it, 0.1633 / 0.1645 without. Left off.
- Code size per routine (`clariden/util/codesize.sbatch`: an engine build with `-lineinfo` whose build directory is kept, joined per instruction with Nsight Compute). The box-box dual derivative (`bb_box_box_t<D1>`, 64 KB) and the capsule-box candidate search (`cb_segs_t`, 49 KB) were fully unrolled. Together they took ~20% of k_adjoint's executed instructions and ~30% of its instruction-fetch stalls.
- NablaEngine `feat/adj-code-size` (8e69b61), `DK_CONTACT_ROLL`, off by default; the default is bitwise equal to main:
  - `=1` rolls those loops and keeps the box clip out of line in the adjoint's D1 copies only. k_adjoint 403 → 357 KB. Bitwise equal to the default. 0.1607 / 0.1622 s per update vs 0.1640 / 0.1646 (-1.8%).
  - `=2` does the same for every copy (k_pre 242 → 203 KB too). 0.1585 / 0.1576 vs 0.1628 / 0.1649 (-3.6%). One k_adjoint launch takes 1.23 ms instead of 1.38, and fetch stalls drop from 62.5% to 54.2% of samples. But forward rounding changes from the first step (3 of 37,888 qpos entries, 4e-11). nvcc's default `-fmad=true` lets an inlining change move FMA fusion in plain-float code. Only the D1 / RF code, which rounds explicitly, can shrink without changing bits.
- Parity chain (validate and gradcheck, w16) running for the default and for `=1`.
