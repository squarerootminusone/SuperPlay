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

## Round 2: what the self pairs cost, and packing (job 4240381, 25 min)

Run `runs/x2`. Nsight Systems, updates 30-33, ms of GPU time per update, 1,024 worlds:

| build | busy | `k_adjoint` | `k_pre` | `k_post` | rest |
|---|---|---|---|---|---|
| main | 193.0 | 50.7 (1,583 us) | 40.0 (386 us) | 31.7 | 70.7 |
| main without the self pairs (`task.self_pairs=`) | 161.9 | 39.0 (1,219 us) | 23.4 (226 us) | 28.7 | 70.8 |
| main, box pairs in the split forward's `k_ccd` (`DK_DEFER_BOX=1`) | 165.0 | 50.2 | 5.8 + `k_pre_a` 3.8 + `k_ccd` 3.1 | 31.5 | 70.6 |

The self pairs add 31 ms per update: 16.6 in `k_pre`, 11.7 in `k_adjoint` (more contact rows to replay), 3 in
`k_post`. With the box pairs deferred, the forward's collision stage takes 12.7 ms instead of 40: `k_ccd` gives each
warp pairs of one class from 32 worlds, so the narrow phases no longer diverge inside a world's warp. `DK_DEFER_BOX=1`
sorts the contacts into canonical order, though, and is not bitwise main (round 4).

Nsight Compute, one `k_pre` launch near update 30, source level (`srcfun.py`): 1.74 ms with the self pairs against
0.94 ms without (Nsight Compute's clocks), 76% of the warp samples waiting for instructions (67% without). Of the
samples the self pairs add, box narrow phase and its `RF` arithmetic take most: capsule-box `cb_segs_t` 14%, box-box
`bb_box_box_t` 8% and its clip `bb_clip` 6%, the explicitly rounded operators (`RF` `/`, `*`, `+`, `-`) 20%,
`collide_pair` 5%, `obb_separated` 4%, `add_contact` 3%. Capsule-capsule adds 1%.

Packing, 8 min, 1,024 worlds, updates per second per GPU (one run alone: 0.1939 s per update, 5.16):

| runs per GPU | s per update per run | updates per second per GPU |
|---|---|---|
| 2, no MPS (time slicing) | 0.408, 0.418 | 4.84 (0.94x) |
| 2 under MPS (round 1) | 0.325 | 6.15 (1.19x) |
| 3 under MPS | 0.4724 | 6.35 (1.23x) |
| 4 under MPS | 0.6212 | 6.44 (1.25x) |

Under MPS every run's loss at update 770 equals the run alone's (-216.7108); the two time-sliced runs end elsewhere
(-222.27, -219.71: XLA's ordinary atomics without deterministic ops). 11.2 GB per run, so four fit in 96 GB.

## Round 3: the forward's contact code in less machine code (job 4240517)

Engine 78d228b: `DK_CONTACT_ROLL=3` rolls the loops of the forward's `RF` copies of the box-box and capsule-box code
and calls the box clip out of line (the adjoint's `D1` copies are rolled already at `1`); `DK_RF_DIV_OOL=1` also
calls `RF` division out of line. `RF` rounds every operation explicitly (`__fmul_rn` and so on), so these change no
arithmetic. Bitcheck against main (env-m18.sh's `DK_CONTACT_ROLL=1`):

| variant | against main |
|---|---|
| main at 78d228b | bitwise equal to round 1's main (b11bb94) |
| `DK_CONTACT_ROLL=3` | different from the first steps on |
| `DK_CONTACT_ROLL=3`, `DK_RF_DIV_OOL=1` | different |
| `DK_CONTACT_ROLL=2` (every copy, plain float too) | different, and bit for bit the same as `3` |

So the 18 Dec result for `2` ("changes forward rounding") did not come from FMA contraction in plain-float code but
from the `RF` copies, whose arithmetic cannot change. What changes is the order of the contact table: `box_pair` is a
function call, the lanes of a warp leave it in an order its branches decide, and `sink_flush` appends their contacts
with `atomicAdd` in that order. Any edit of the box code permutes the contacts, and with them the solver's rows, the
order of every sum over contacts. The mid-phase already sorts for the same reason (`midphase.py`: "the lanes' order of
arrival depends on the compiled code around collide_pair").

What the smaller code buys (Nsight Systems, updates 30-33, where the four runs' states still agree to 3 digits):

| build | busy | `k_adjoint` | `k_pre` | `k_post` |
|---|---|---|---|---|
| main | 193.5 | 50.8 (1,589 us) | 40.2 (388 us) | 31.6 |
| `DK_CONTACT_ROLL=3` | 185.1 | 50.0 (1,562 us) | 32.9 (318 us) | 31.5 |
| `DK_CONTACT_ROLL=3`, `DK_RF_DIV_OOL=1` | 184.4 | 49.1 (1,536 us) | 32.7 (316 us) | 31.7 |
| `DK_CONTACT_ROLL=2` | 184.4 | 49.0 (1,530 us) | 32.7 (316 us) | 31.6 |

`k_pre` takes 18% less per launch with the `RF` contact code rolled: its instruction-fetch stalls, not its arithmetic,
set its time. 6-minute benches (0.1934 main, 0.1935 `3`, 0.1893 `3` + division, 0.1917 `2` s per update) cannot show
this: their trajectories part after a few updates and by update 1,850 they train on different states (actor losses
-348, -366, -339), which moves the per-update work by as much as the change.

## Round 4: one contact order for every layout (job 4240536, 16 min)

Engine 6d6d32e adds `DK_SORT_CONTACTS=1`: the fused forward runs the split forward's `sort_contacts`, so its contact
table is in canonical (pair, slot) order whatever order the lanes arrive in. Bitcheck, deterministic XLA ops, 1,024
worlds, 150 steps and a 16-step window's gradient, everything against `sort`:

| variant | against `sort` |
|---|---|
| `sort` again | bitwise equal |
| `sort` + `DK_CONTACT_ROLL=3` | bitwise equal |
| `sort` + `DK_CONTACT_ROLL=3` + `DK_RF_DIV_OOL=1` | bitwise equal |
| `DK_DEFER_BOX=1` (box pairs in the split forward's `k_ccd`, sorted there) | bitwise equal |
| `DK_DEFER_BOX=1` + `DK_CONTACT_ROLL=3` | bitwise equal |
| main (unsorted) | different (the same size of difference as rounds 1 and 3) |

So the contact order was the only thing that made these variants differ, and in canonical order the forward's
contact code can change layout, or move to another kernel, without changing a bit.

Seconds per update, 6 min, four at once. The three sorted runs train on identical states (actor loss -24.6719 at
update 100, -154.9712 at 500, -244.7595 at 1,000 in all three), so these speeds compare like with like:

| build | s per update | against `sort` |
|---|---|---|
| main (unsorted, its own trajectory) | 0.1940 | |
| `DK_SORT_CONTACTS=1` | 0.1958 | 1 |
| `DK_SORT_CONTACTS=1` + `DK_CONTACT_ROLL=3` | 0.1865 | 0.952 |
| `DK_DEFER_BOX=1` | 0.1723 | 0.880 |

Nsight Systems, updates 30-33, ms per update:

| build | busy | `k_adjoint` | forward collision stage | `k_post` |
|---|---|---|---|---|
| main | 193.5 | 50.8 | `k_pre` 40.2 | 31.6 |
| sort | 194.7 | 50.9 | `k_pre` 41.1 (the sort: +9 us per launch) | 31.8 |
| sort + roll 3 | 184.6 | 48.7 | `k_pre` 33.3 | 31.7 |
| defer box | 165.7 | 51.4 | `k_pre_a` 3.8 + `k_ccd` 3.1 + `k_pre` 5.8 | 31.4 |
| defer box + roll 3 | 164.3 | 48.8 | 3.8 + 3.3 + 5.9 | 31.6 |

The split forward gives the box pairs to `k_ccd`, where each warp takes pairs of one class from 32 worlds, so the box
narrow phases no longer serialise inside a world's warp and `k_pre` no longer carries their code. It removes most of
what the self pairs added to `k_pre` (round 2).

## Validation set: the parity chain (job 4240591, 26 min)

The chain's quarter subset (147 scenes, validate: one step and a free run against MuJoCo C, float64, 16 worlds per
scene from step 3) on 6d6d32e with `DK_SORT_CONTACTS=1 DK_CONTACT_ROLL=3 DK_RF_DIV_OOL=1`, parity code of 3a46bfd,
out dir `nablaengine-parity/out/6d6d32e403b5-fp1-w16-q4-sortroll3`, against the reference `3a46bfdd7d99-fp1-w16-q4`:

- 138 of 147 pass, as the reference; every one of the 147 verdicts is the same (138 match, 6 differ, 2 within solver
  tolerance, 1 within collision tolerance).
- `parity/bitcmp.py`: 117 scenes bit for bit identical, 30 different. The 30 are the scenes where several lanes add
  contacts in one substep (pushed and gripped boxes, stacks, doors, ramps and steps), where the sort reorders the
  solver's rows; `s6_ramp_slide_cube`'s positions move by 1e-16.

## What to take from this

The XMimic/XSoma ideas that carry over unchanged give little here: their two-warp kernels are slower or not bitwise
on this scene, their bandwidth trick slows XLA's program by 1-3%, their box cull is already in our broad phase,
`SPLIT_POST_MINB` changes nothing at 1,024 worlds, and the sorts a rank median would remove cost 0.5 ms per update.
MPS packing is the one that works as is: 1.19x the updates per GPU with two runs, 1.25x with four, bitwise each.

The engine gain sits in the forward's contact code, and it is blocked by one fact: main's contact table is in the
order the lanes arrive at `add_contact`, which the compiled box code decides. Every edit of that code (rolling it,
moving it to `k_ccd`) permutes the solver's rows, so it cannot pass bitcheck against main. In canonical order it
can: `DK_DEFER_BOX=1` is 12% faster than the sorted fused forward and bitwise equal to it, and the rolled `RF` code
saves a further 1.4 ms per update in `k_adjoint`. Taking it means one change of P2P's numbers, the row order, against
today's default; after that, collision code changes stay bitwise.

## Adopted: the P2P default on env-m18d.sh (20 Dec, Paul)

`bptt/clariden/env-m18d.sh` (SuperPlay main 440d7dc) = env-m18.sh + `DK_DEFER_BOX=1` on the same engine (m18 bbb7741).
Its build is bitwise equal to the validated one (6d6d32e with `DK_DEFER_BOX=1`, the sorted forward). Reference runs,
Clariden debug job 4240817, `runs/ref1/ref`, 1 h, 1,024 worlds; goals per episode and share of episodes with at least
one goal are the mean of the last 10 training evals (`refsum.py`):

| run | updates in 1 h | updates per s | goals per episode | share >= 1 goal |
|---|---|---|---|---|
| default (noisy), seed 0 | 21,450 | 5.96 | 18.5 | 0.80 |
| default (noisy), seed 1 | 20,290 | 5.64 | 18.8 | 0.85 |
| clean, seed 0 | 21,150 | 5.88 | 16.9 | 0.84 |
| clean, seed 1 | 21,660 | 6.02 | 16.8 | 0.89 |

Against the same day's env-m18 baseline of another round (JEPA, `p2p-obj-20261214/runs/absabl/jp_base_s0/s1`, the
same config), over the evals up to update 20,000: 18.7 and 18.6 goals per episode here, 18.8 and 19.2 there; share
0.81 and 0.85 here, 0.84 and 0.84 there. Learning per update is unchanged within seed spread; the hour holds about 8%
more updates (5.80 against 5.35 per second on average; evals every 500 updates and four runs per node dilute the 12%
of the 6-minute bench).

## Merged as NablaEngine m26 (21 Dec, Paul)

m26 = 15a5ef7 on main: m25 + `DK_SORT_CONTACTS`, `DK_CONTACT_ROLL=3`, `DK_RF_DIV_OOL`, `parity/bitcmp.py` (the two-warp
switches stay on `feat/xmimic-speed`). Checks, Clariden debug:

- P2P (job 4245890, `runs/m26`): m26 with env-m18d.sh's switches, and with `DK_CONTACT_ROLL=3` and `DK_RF_DIV_OOL=1`
  added, bitwise equal to env-m18d.sh (the reference runs' build); m26 with env-m18.sh's switches (no defer) bitwise
  equal to m18. 6-minute bench, identical trajectories: env-m18d.sh 0.1722 s per update, m26 with the same switches
  0.1745, + roll 3 0.1727, + roll 3 + RF division 0.1711.
- Parity chain quarter subset, switches off, parity code of 97bc2fc (m25's reference): validate 138/147, every scene bit
  for bit as m25; gradcheck 130/147, 146 scenes identical, every verdict the same. The one that differs
  (`s38_twohands_binoculars_bowl_clutter2_artic_hf`) matches a 19 Dec main run (93cf95e) to 15 digits, so it varies
  between runs, not with this merge.

P2P's default engine is `bptt/clariden/env-m26.sh` (SuperPlay main 57ab062): m26 with env-m25d.sh's switches plus
`DK_CONTACT_ROLL=3 DK_RF_DIV_OOL=1`, bitwise equal to the reference runs' build. Since 5f9398f (another session) the
default config has `hand_pad = 0`, so the reference runs above are of the previous config.
