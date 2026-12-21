# World-scaling diagnostic and experiments (branch `world-scale`, 21 Dec 2026)

Files added in this branch:
- `bptt/tools/bcrit.py` + `bptt/clariden/bcrit.sbatch`: offline gradient noise scale ($B_{\text{crit}}$), pairwise
  half-batch cosine across disjoint world sizes ($256, 512, 1024, 2048$) for `cot_clip` $\in \{3, 6, 12, \infty\}$
  (both action-target regression and direct BPTT), plus antithetic $K$-perturbation intra/inter variance decomposition.
- `bptt/nablapo_patches/wscale.patch` + `bptt/clariden/env-m26-wscale.sh`: adds `learner.window.antithetic_k`,
  `learner.targets.avg_steps`, and `learner.window.noise_range` to `NablaPO-mem` (all off by default, bitwise equal).
- `bptt/clariden/wscale_a.txt`: 1 h Round A on unpatched `env-m26.sh` (1,024 baseline vs naive 2,048 vs properly scaled
  2,048 vs scaled 2,048 + `cot_clip=8`).
- `bptt/clariden/wscale_b.txt`: 1 h Round B on `env-m26-wscale.sh` (`antithetic_k=2`, `antithetic_k=2 + avg_steps=1 +
  clip=8`, `4,096 + antithetic_k=4 + avg_steps=1 + clip=8`, and `antithetic_k=2 + noise_range=[0.04, 0.25]`).
- `bptt/clariden/env-agp.sh` + `bptt/clariden/agpcheck.sbatch`: bitwise parity (`bitcheck.py`), `cuobjdump` register /
  stack-spill audit, and 6-min 1,024 vs. 2,048 world speed bench for `NablaEngine` branch `feat/adj-geom-pool`
  (`DK_ADJ_GEOM_POOL=1`).

## Clariden sequence

0. (Engine side) Sync `NablaEngine` branch `feat/adj-geom-pool` into `$R2/engines/ne-adjpool` and run the 25-min debug
   check (bitcheck + `cuobjdump` regs + 1k/2k speed scaling):
   ```bash
   cbatch --export=ALL,CODE=code-wscale,AGP_ENGINE=ne-adjpool bptt/clariden/agpcheck.sbatch
   ```

1. Sync this branch into `$R2/code-wscale` and build the patched learner copy (login node):
   ```bash
   R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
   cp -a $R2/NablaPO-mem $R2/NablaPO-wscale
   (cd $R2/NablaPO-wscale && patch -p1 < $R2/code-wscale/bptt/nablapo_patches/wscale.patch)
   ```

2. Run the offline $B_{\text{crit}}$ diagnostic on existing checkpoints (~5-10 min on debug partition):
   ```bash
   cbatch --export=ALL,CODE=code-wscale,ENVSH=env-m26.sh,RUNS="kinkfix6/kf7_pyr_i3_s0 kinkfix6/kf6_base_noisy_s0",UPDATES="2000 -1" \
     bptt/clariden/bcrit.sbatch
   ```

3. Run Round A (unpatched `env-m26.sh`, 1 h, 4 GPUs) to separate config throttling from intrinsic $B_{\text{crit}}$:
   ```bash
   cbatch --time=01:30:00 --export=ALL,CODE=code-wscale,ENVSH=env-m26.sh,RUNDIR=wscale_a,ARMS_FILE=clariden/wscale_a.txt \
     bptt/clariden/kinkfix.sbatch
   ```

4. Run Round B (`env-m26-wscale.sh`, 1 h, 4 GPUs) for antithetic smoothing + heterogeneous noise (check bitcheck first
   with `PRECHECK=clariden/precheck_bit.sh` or directly on a debug node):
   ```bash
   cbatch --time=01:30:00 --export=ALL,CODE=code-wscale,ENVSH=env-m26-wscale.sh,RUNDIR=wscale_b,ARMS_FILE=clariden/wscale_b.txt \
     bptt/clariden/kinkfix.sbatch
   ```
