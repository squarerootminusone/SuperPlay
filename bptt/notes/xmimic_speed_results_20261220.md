# XMimic / XSoma simulation speed ideas on the P2P default: what carries over, and what we measured

20 Dec 2026. Follows `xmimic_speed_memo_20261220.md`. Scope: the simulator side of a P2P update (NablaEngine and the
XLA work around it) at the default's 1,024 worlds on one GH200. World models are out (20 Dec decision).

## What XMimic and XSoma do to the simulator, and whether it applies here

I read both repositories (xmimic 3705195, xsoma 4f97e61). Most of their speed is world-model imagination. The parts
that touch the physics, and where each lands on our stack:

| their change | what it does | here |
|---|---|---|
| `--nabla_defs SPLIT_POST_MINB=16` (H200) | `k_post` fitted to 16 worlds per SM; 1.82 -> 1.72 ms per step at 4,096 worlds | Our sm_90 build already fits `k_pre` to 16 per SM (`SPLIT_PRE_MINB=16`). For `k_post` the forest engine drops its sm_90 cap (ptxas miscompile); at 1,024 worlds `k_post` uses 7.8 of its 12 slots, so a cap cannot help the window, only the 4,096-world collector (about 10 ms of 190). The 18 Dec cap tests gave at most 4% at 2,048 worlds. Not pursued. |
| `--nabla_defer 0` (`CV_DEFER=0`) | mesh pairs inside `k_pre`, two launches per substep instead of four | P2P has no deferred pairs (capsule handles, no meshes, `DK_DEFER_BOX=0`), so the build already runs two launches per substep. |
| `--nabla_hull 1` | start tables for the plane-versus-mesh hull walk | No colliding meshes in P2P (a G1 item). |
| `cull.py` | a box test after MuJoCo Warp's bounding-sphere broad phase | NablaEngine already does it where it pays: `collide_pair` runs an exact OBB separation test before every box-box and capsule-box narrow phase, and capsule-capsule is about as cheap as the test. |
| CUDA MPS, a second process per GPU (`run_best.sh`) | fills a GPU the first process leaves idle | Tested below. |
| `xmdev.cpp` | XLA's cost model told an L40S's memory bandwidth: more fusion, same bits | Tested below (the 42 ms of XLA fusions per update). |
| fused CUDA imagination, lean tail (`xmk.cpp`, `tailgen.py`, `lean.py`) | world-model step and reward as generated kernels | The analogue is memo step 4 (our observation, reward and delay glue as generated kernels). It changes rounding and is the largest job; deferred until the measurements below say how much XLA time is left. |

The one engine lever their occupancy reasoning points at: at 1,024 worlds on 132 SMs every SM holds about 7.8 worlds,
while the one-warp `k_pre` has room for 16 (128 registers). NablaEngine's latency mode already has a two-warp `k_pre`
(warp 0 kinematics and smooth dynamics, warp 1 collision, contact Jacobians and rows; documented as the same bits), but
it was built for a few worlds per SM: no occupancy target, so ptxas takes the registers it wants. NablaEngine
`feat/xmimic-speed` (b11bb94) splits the latency mode in its halves and adds the target:

- `DK_PRE2W=1`: the two-warp `k_pre` alone (one-warp `k_adjoint`).
- `DK_PRE2W_MINB=n`: `__launch_bounds__(64, n)` on it; `n = 8` gives the same 128 registers as today's sm_90 cap and
  puts 1,024 worlds in one wave with the collision warp in the slots the one-warp kernel leaves empty.
- `DK_ADJ2W=1`: the two-warp `k_adjoint` alone. `k_adjoint` is already full at 1,024 worlds (255 registers, 8 per SM),
  so this needs two waves unless capped, and the 18 Dec work found it bound by instruction fetch.

## Measurements

Clariden debug job 4240089 (one node, all four GPUs, 33 min), root `/iopsstor/scratch/cscs/paulmist/p2p-xspeed-20261220`,
run `runs/x1`; scripts `bptt/clariden/xspeed/` (code copy 67b2256), copies in `bptt/results/xspeed/x1`. Engine
`feat/xmimic-speed` b11bb94 with env-m18.sh's switches; learner NablaPO-mem; `p2p_tools.toml` at 1,024 worlds.

### Bitwise checks

`tools/bitcheck.py` with deterministic XLA ops: 150 forward steps, then a 16-step window's gradient, 1,024 worlds.

| variant | against main's build |
|---|---|
| m18, the P2P default's engine (ne-bbb7741) | bitwise equal (so m24 / main computes P2P exactly as the default) |
| two-warp `k_adjoint` (`DK_ADJ2W=1`) | bitwise equal |
| XLA told an L40S's memory bandwidth (`libxmdev.so`; the hook took: memory clock 2,619 -> 9,001 MHz, bus 6,144 -> 384 bits) | bitwise equal |
| a run under MPS beside another (twice, base and two-warp) | bitwise equal to the same build alone |
| main again | bitwise equal |
| two-warp `k_pre`, fitted to 8 worlds per SM / without the target / with the two-warp adjoint | different from the first step on (after 150 steps 56% of the positions differ, the gradient up to 1.5) |

The two-warp `k_pre` is deterministic (its runs repeat each other exactly) but not bitwise main. Its documented "same
bits" do not hold on this scene: in the one-warp collision, contacts enter the world's table through `atomicAdd` from
divergent lanes, so another compilation of the same code can change their order, and with them the solver's row order;
`-fmad=true` contraction in the plain-float smooth phase is the other route (18 Dec, `DK_CONTACT_ROLL=2`).

### Seconds per update

Six minutes each, four runs at a time, two of each:

| variant | s per update |
|---|---|
| main (knobs off) | 0.1936, 0.1940, 0.1939, 0.1935 |
| two-warp `k_pre`, 8 worlds per SM | 0.1938, 0.1933 |
| XLA told an L40S's bandwidth | 0.1961, 0.2002 |

Eight minutes, GPU 0 and 1 one run each, GPU 2 and 3 two runs each under one MPS daemon:

| packing | s per update per run | updates per second per GPU |
|---|---|---|
| one run (main / two-warp `k_pre`) | 0.1937 / 0.1929 | 5.16 |
| two runs under MPS (main, both) | 0.3249, 0.3250 | 6.15 (1.19x) |
| two runs under MPS (two-warp `k_pre`) | 0.3277, 0.3281 | 6.10 |

The two runs under MPS compute the same losses as the run alone (actor loss at update 1,460 identical to the last
digit), as the bitcheck says.

### Where an update goes now (Nsight Systems, updates 30-33)

GPU time per update, main, 1,024 worlds (193 ms busy; nsys adds idle):

| part | ms per update | one launch |
|---|---|---|
| `k_adjoint` | 50.7 | 1,583 us, 32 per update, 255 registers, 8 per SM |
| `k_pre` | 40.0 | 386 us, 103 per update, 128 registers |
| `k_post` | 31.7 | 306 us, 103 per update, 168 registers |
| matmuls (top 15 kernels) | 17.5 | |
| everything else (XLA fusions, small kernels) | 54 | 17,762 kernels per update in all |

`k_pre` was 17.5 ms per update in the 17 Dec profile (m17, before the 93 hand self pairs and the padded hand shapes),
so most of the 27 ms the self pairs added sit in `k_pre`. The two-warp `k_pre` takes the same 385-386 us per launch as
the one-warp kernel, with and without the occupancy target, so putting the collision on its own warp beside the smooth
dynamics hides nothing: one of the two branches is far longer than the other. The two-warp `k_adjoint` is 12% slower
per launch (1,769 us: two warps per world at 255 registers fit 4 worlds per SM, two waves for 1,024).
