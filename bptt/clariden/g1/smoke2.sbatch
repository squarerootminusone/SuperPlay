#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:30:00
#SBATCH --job-name=g1-smoke2
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Before G1 round 2, from codes/$CODE: GPUs 0-1 clips of round 1's seed 1 and tools-only runs with the reward terms
# (tools/g1rollouts.py rollout -> out/rollouts2); GPU 2 the warm-start path (clariden/g1/warmarm.sh, 4 minutes of
# training); GPU 3 the from-scratch arm on goal bank v2 for 4 minutes.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh
RUN=$R/runs/smoke2; O=$R/out/rollouts2; mkdir -p $RUN $O
SRC=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/runs/absabl/nl10_clean_s0
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $CODE/timing/nabla_runs.sh $SNAP/
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
A="learner.num_envs=1024|eval.every=500|learner.window.remat=true|task.remat_names=true|%XLA=cbw|run.seed=0"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
  "source $ENVF && export DK_FP64=0 RUN=$RUN SNAP=$SNAP SRC=$SRC HOURS=0.07 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE &&
   for x in '0 g1_s1' '1 g1_tools_s0'; do set -- \$x;
     ( CUDA_VISIBLE_DEVICES=\$1 python tools/g1rollouts.py rollout $R/runs/round1/\$2 $O/\$2 > $O/\$2.log 2>&1;
       echo \"rollout \$2 rc=\$? \$(grep '^ROLLOUT' $O/\$2.log | cut -c1-600)\"; grep -m3 -E 'Traceback|Error' $O/\$2.log ) & done;
   ( bash clariden/g1/warmarm.sh 2 0 ) &
   ( CONFIG=configs/g1_play.toml ARMS='3 v2_smoke nm $A bench 4' TASK_OVERRIDE=' ' PREBUILD_SCENES=none bash $SNAP/nabla_runs.sh ) &
   wait" < /dev/null 2>&1 | grep -v skybox
for n in g1warm_s0 v2_smoke; do
  echo "== $n"; grep -m3 -E "Traceback|Error|resumed from|g1_bank" $RUN/$n.log | cut -c1-300
  python3 - <<PY
import json, glob
L = [json.loads(l) for l in open("$RUN/$n/log.jsonl") if l.startswith("{")]
u = [l for l in L if "update_s" in l]
print("updates", u[-1]["update"] if u else None, "update_s median",
      sorted(x["update_s"] for x in u[5:])[len(u[5:]) // 2] if len(u) > 6 else None,
      "first", [(x["update"], round(x.get("rew/reward", 0), 3)) for x in u[:3]], "last", [(x["update"], round(x.get("rew/reward", 0), 3)) for x in u[-2:]])
for f in glob.glob("$RUN/$n/eval_*.json"):
    r = json.load(open(f))["results"]; print(f.split("/")[-1], {k: (round(v["goals_per_episode"], 2), round(v["lifted"], 2)) for k, v in r.items()})
PY
done
cat $RUN/g1warm_s0/warm.json 2>/dev/null | head -40
echo "SMOKE2_DONE $(date +%T)"
