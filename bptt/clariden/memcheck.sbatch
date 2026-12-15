#!/bin/bash
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:20:00
#SBATCH --job-name=o-memcheck
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Before the learner round (absabl_d.txt): the recurrent actor (tools/memcheck.py), 1 min of absabl_c.txt's absarm_vg02_s0
# on the patched learner against the same run of abscheck3 on the installed one, and short trainings of the four arms
# (warmup cut to 15 updates so that the adaptive rate acts). Exit 1 if any part fails.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/code-mem; ENVF=$CODE/bptt/clariden/env-mem.sh
O=$R2/runs/memcheck-$SLURM_JOB_ID; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
ARMS=$(grep -v '^#' $CODE/bptt/clariden/absabl_d.txt | sed 's/bench 120/bench 2/; s/eval.every=100/eval.every=50|learner.schedule.warmup_steps=15/')
SAME="3 $(grep absarm_vg02_s0 $CODE/bptt/clariden/absabl_c.txt | cut -d' ' -f2- | sed 's/bench 120/bench 1/')"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $ENVF && export DK_FP64=0 && cd \$HP_CODE
  python -c 'import nablapo, handplay; print(\"learner\", nablapo.__file__, \"task\", handplay.__file__)'
  CUDA_VISIBLE_DEVICES=0 python tools/memcheck.py configs/p2p_tools.toml task.memory=1024 task.obs_objvel=true > $O/memcheck.log 2>&1 &
  CONFIG=configs/p2p_tools.toml ARMS='$SAME' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $CODE/timing/nabla_runs.sh
  wait
  CONFIG=configs/p2p_tools.toml ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $CODE/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox
bad=0
grep '^{"check"' $O/memcheck.log; grep -q '"mem_ok": true' $O/memcheck.log || { bad=1; tail -12 $O/memcheck.log | cut -c1-600; }
python3 - $O $R2/runs/abscheck3 <<'PY' || bad=1
import json, sys
o, ref = sys.argv[1:]
L = lambda p: {d["update"]: d for d in map(json.loads, open(p)) if "dq_rms" in d}
a, b = L(f"{o}/absarm_vg02_s0/log.jsonl"), L(f"{ref}/absarm_vg02_s0/log.jsonl")
for u in (0, 10, 30, 50):
    if u in a and u in b:
        print("same arm, update", u, "patched", a[u]["actor_loss"], a[u]["critic_loss"], "installed", b[u]["actor_loss"], b[u]["critic_loss"])
ok = abs(a[0]["actor_loss"] / b[0]["actor_loss"] - 1) < 1e-4 and abs(a[50]["actor_loss"] / b[50]["actor_loss"] - 1) < 0.05
for n in ("adapt_s0", "lstm_s0", "lstm_crit2_s0", "lstm_adapt_s0"):
    try:
        d = L(f"{o}/{n}/log.jsonl")
    except OSError as e:
        print(n, e); ok = False; continue
    t = d[max(d)]
    print(n, "updates", max(d), "update_s", round(t["update_s"], 3), "loss", round(t["actor_loss"], 2), "reward", [round(d[u]["rew_mean"], 3) for u in sorted(d)][::3],
          "dq", [x["dq_rms"][-1] for x in d.values()][::3], "lr_mult", [round(x.get("lr_mult", 1), 3) for x in d.values()][::3], "mem_gb", [x["gpu_mem_gb"]["peak_bytes_in_use"] for x in d.values() if "gpu_mem_gb" in x][-1:])
sys.exit(0 if ok else 1)
PY
for n in $(echo "$ARMS" | awk '{print $2}'); do
  [ -s $O/$n/DONE ] || { bad=1; tail -6 $O/$n.log | cut -c1-700; }
  grep -h '"eval"' $O/$n.log | tail -1 | cut -c1-300
done
echo "MEMCHECK_DONE bad=$bad $(date +%T)"; exit $bad
