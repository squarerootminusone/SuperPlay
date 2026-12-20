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

(filled in from job o-xspeed)
