#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# What would an implicit contact step cost (20 Dec)? (a) nsys (no stage timers) of updates 30-33 of the training default
# (2,048 worlds, as the kinkfix runs) at 10 solver iterations, 1, 30, and at 3.33 ms steps: time per kernel per update
# (k_pre / k_pre_a before the contact solve, k_ccd collision, k_post the solve and after, k_adjoint the backward pass).
# (b) on the CPUs, the SuperDex replay with exactly 1-8 Newton iterations per step at 20 and 6.67 ms against 50.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m17.sh; O=$R2/runs/icost; mkdir -p $O
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "cd $CODE/bptt && for w in 2 3 4; do
    $R2/sdx/venv/bin/python -u tools/sdx_hand.py $R2/runs/handtree/handtree.npz $O/sdx_w\$w --windows \$w --threads 48 --sweep > $O/sdx_w\$w.log 2>&1 & done; wait" < /dev/null > /dev/null 2>&1 &
C='run.updates=1000000|eval.every=1000000|learner.window.remat=true|task.remat_names=true|%XLA=cbw|run.seed=0'
ARMS="0 ic_base nm $C nsysq 12
1 ic_it1 nm $C|task.iterations=1 nsysq 12
2 ic_it30 nm $C|task.iterations=30 nsysq 12
3 ic_dt3 nm $C|task.timestep=0.0033333333333333335 nsysq 14"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none PROF_START=30 PROF_N=4 NSYS=$NSYS RUN=$O bash $CODE/timing/nabla_runs.sh
   cd $O && for n in ic_base ic_it1 ic_it30 ic_dt3; do $NSYS export --type sqlite --force-overwrite true -o \$n.sqlite \$n.nsys-rep > /dev/null 2>&1 && python $CODE/bptt/clariden/util/analyze.py \$n.sqlite > \${n}_prof.json 2> \${n}_prof.err; done" < /dev/null 2>&1 | grep -v skybox
wait
python3 - <<PY
import json, glob, os
O = "$O"
for n in ["ic_base", "ic_it1", "ic_it30", "ic_dt3"]:
    upd = []
    try:
        for l in open(f"{O}/{n}/log.jsonl"):
            r = json.loads(l)
            if "update" in r and "wall_s" in r: upd.append((r["update"], r["wall_s"]))
    except Exception as e: print(n, "log", e)
    u = [x for x in upd if 10 <= x[0] <= 30]
    rate = (u[-1][1] - u[0][1]) / max(u[-1][0] - u[0][0], 1) if len(u) > 1 else float("nan")
    try: p = json.load(open(f"{O}/{n}_prof.json"))
    except Exception as e: print(n, "prof", e); continue
    def find(d):
        if isinstance(d, dict):
            if "top_kernels" in d: return d
            for v in d.values():
                r = find(v)
                if r: return r
    t = find(p)
    ks = {k["name"]: k["ms"] / 4 for k in t["top_kernels"]}
    eng = {k: v for k, v in ks.items() if k.startswith("k_")}
    print(f"== {n}: {rate:.3f} s per update (updates 10-30, log); engine kernels ms per update: "
          + ", ".join(f"{k} {v:.1f}" for k, v in sorted(eng.items(), key=lambda x: -x[1]))
          + f" | engine {sum(eng.values()):.1f}, top-15 others {sum(v for k, v in ks.items() if not k.startswith('k_')):.1f}")
PY
for w in 2 3 4; do echo "== SuperDex window $w"; grep -a "Newton" $O/sdx_w$w.log | cut -c1-230; done
echo "ICOST_DONE $(date +%T)"
