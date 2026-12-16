# Memo: contact switches and the BPTT gradient in the hand task (12–13 Dec 2026)

## Claim

In the Shadow-hand cube task, the gradient at a contact switch cannot be fixed by finer timing or by switch-time terms.

- Making the timestep finer makes the motion much more accurate, but the gradient only a little.
- Terms that model the contact onset (switch time, saltation) point the right way no more often than a coin flip, even when the switch time is known almost exactly.
- The likely reason: at first touch the contact force comes from the servo pushing the finger in, not from the closing speed. The force jump is therefore not a smooth function of when the contact happens, which is what backprop through the step assumes.

A caveat on the wording "the gradient is random". The plain gradient as a whole is not random: it has the sign of the measured return change in 85–91% of perturbations, with about 30% relative error. What behaves like noise is the extra piece every contact-time correction adds.

## Evidence

The check is `tools/swcheck.py`. For a trained policy (run a180_b16_s0, 180° goals, look-ahead H=16, 256 envs, from step t0=40), it perturbs the actions along a random direction and measures the return at 21 points over ±σ. It then compares the BPTT gradient against the least-squares slope.

- "err" = median relative error.
- "sign" = share of envs where the gradient has the slope's sign.

### Finer timesteps help the motion a lot, the gradient little

| Physics step | Trajectory error vs 32× reference, 1 control step (object pos median) | Gradient err at σ = 0.001 / 0.01 / 0.1 | Sign at σ = 0.01 |
|---|---|---|---|
| 2 ms (as trained) | 0.138 | 0.39 / 0.30 / 0.33 | 0.89 |
| 0.5 ms (refine 4) | 0.030 (4.5× better) | 0.34 / 0.22 / 0.30 | 0.89 |

The trajectory column comes from `tools/fidelity.py` (job xcheck6), whose refine 2/4/8/16 series converges at first order: 0.065, 0.030, 0.013, 0.004. Training with refine 4 was not faster per update (round a1/xcheck).

### Contact-time corrections make the gradient worse

Results from xcheck10 and xcheck3–9 (`tools/corrsign.py` for the sign of the correction):

| Gradient | p99 of abs(gradient) | err at σ = 0.01 | Correction sign vs measured residual |
|---|---|---|---|
| plain | 17 | 0.30 | – |
| switch-time term (`task.jump`), switch dated by the gap line, the local 2nd-order model, or 8×/64× re-simulation (`jump_local`, `jump_fine`) | 2e5–8e6 | 0.65–0.68 | about 0.5, also with exact timing |
| exact saltation, onsets only (`jump_exact`) | 2.2e6 | 0.80 | 0.46–0.55 |
| same with `jump_fine=64` | 4.2e4 | 0.65 | 0.46–0.55 |
| capped switch term (check tag jf64_loc_s01) | 19.6 | 0.32 | (harmless, no gain) |
| soft contact onset (`obj_solimp=0,0.95,0.001,0.5,2`) | 17.9 | 0.19 | – |

- **Timing accuracy is not the bottleneck.** `tools/ctime.py` dates switches to 0.8% of a substep with an 8-step re-simulation. With that exact timing the correction is still a coin flip.
- **Most jumps are knock-on switches.** 85–89% of a return jump comes from switches caused by an earlier switch (the jump-cause scan, see the supermimic-ew notes).
- **22% of the switches seen at coarse resolution are spurious.**

### Why: the onset force is set by the actuators, not by the closing speed

`tools/onsetprobe.py` (run a2a s0) measured this directly.

- **Force at first touch:** slow fingertip onsets still carry 0.08–0.39 N.
- **Damping explains 6–10% of it.** The force-to-closing-speed ratio runs from 4.6 to 74 N s/m between fast and slow onsets.
- **The force follows the approach acceleration** (Spearman 0.72), meaning the servo pushing in.
- **Consequence:** the saltation jump λ⁺/ġ has no bound at grazing contacts. A term built on "force from closing speed" points the wrong way about half the time.

### Training results (5-min runs, 9–30 seeds, Clariden debug)

None of these trains faster per update than plain:

- Adaptive substeps (`task.adapt`) and event-split substeps (`task.split`). Split makes the gradient worse (err 0.52–0.54) and trains far worse.
- The switch-time term, capped or not.
- Exact saltation: 0.72 vs 0.94 final success over 12 seeds, and 1.5× slower per update.
- Soft onset: ahead per update in its own physics but 0.930 vs 0.937 in default physics. As a two-phase surrogate it is level with plain (0.938 vs 0.941).

The one small positive is a looser per-sample gradient clip (`learner.targets.clip=10`): 0.88 vs 0.84 final, 27 seeds.

## Code pointers

- **Worktree:** `~/Documents/source/play2perfect-adapt`, branch `contact-adapt` (HEAD 7f00f88). All paths below are under `bptt/`.
- **Task options** in `handplay/task.py`: `adapt`, `jump`, `jump_local`, `jump_fine`, `jump_exact` (commit 891e6df), `jump_value`, `jump_onset`, `split`, `obj_solimp`, `refine`. The implementation is in `handplay/env.py` (`HandTask._one_hs` for the split time).
- **Engine:** patch 0101 adds a per-world step scale (`DK_HSCALE=1`). It lives on the supermimic-adapt `contact-adapt` branch and is needed by adapt/jump/split.
- **Tools:**
  - `tools/swcheck.py`: gradient vs measured slope.
  - `tools/corrsign.py`: correction sign vs residual.
  - `tools/fidelity.py`: record/replay/compare, trajectory vs a refined reference. One model per process.
  - `tools/ctime.py`: switch dating accuracy.
  - `tools/onsetprobe.py`: force at touch vs closing speed.
  - `tools/hscheck.py`, `tools/splitcheck.py`: checks of the step-scale and split machinery.
  - `tools/seedtable.py`: per-seed training tables.
- **Literature and engine surveys:** `notes/contact_time_literature.md`, `notes/contact_time_engines.md`. MuJoCo 4.0 has experimental speculative time-of-impact.
- **Clariden root:** `/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212`.
  - Gradient checks: `runs/xcheck*`, with logs in `logs/hp-xcheck*.out`. The JSON lines carry err/sign per σ.
  - Training rounds: `runs/a1` … `runs/a20`.
  - Job scripts: `clariden/xcheck.sbatch`, `mixed.sbatch`, `twophase.sbatch`, and `arms_a*.txt`.
- **Cockpit:** box "Contact switches in policy training…" under SuperMimic dynamics, findings 8–11.

## Open questions

- An onset model that uses the actuator push instead of the closing speed has not been built. The probe supports the idea; whether it gives a usable jump term is untested.
- A larger physics step goes the other way: fewer, cruder contact events per control step. The timing-study job of 13 Dec (`play2perfect-timing`, Clariden `nabla_p7`) trains 5 × 4 ms, 4 × 5 ms and Isaac's 2 × 8.33 ms at 60 Hz for 20 minutes each, with 1,024 envs and the bigger networks.
