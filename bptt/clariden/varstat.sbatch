#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Scores of the 1 h reward-variant runs (var_a/b/c.txt): training eval (mean of the last 10 evaluations), first 20 s of the
# 256 recorded starts (stat56.py), and the missing turn's axis at stalls (stallaxis.py).
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; Q=$R2/runs/absabl_rec
N="${NAMES:-v1_base_s0 v1_base_s1 v1_rot_s0 v1_rot_s1 v1_nearrot_s0 v1_nearrot_s1 v1_sph6_s0 v1_sph6_s1 v1_sph12_s0 v1_sph12_s1}"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for n in $N; do python3 - $R2/runs/absabl/$n <<'PY'
import json, sys, os
d = sys.argv[1]
try:
    e = json.load(open(d + "/eval_p2pchain_2cm.json"))["results"]; ks = sorted(e, key=int)[-10:]
    m = lambda k: sum(e[x][k] for x in ks) / len(ks)
    L = json.loads(open(d + "/log.jsonl").read().strip().split("\n")[-1])
    print(os.path.basename(d), "last", ks[-1], "goals %.2f share>=1 %.3f upd/s %.2f" % (m("goals_per_episode"), m("share_1_goal"), L["update"] / L["wall_s"]), "DONE" if os.path.exists(d + "/DONE") else "NOT DONE")
except Exception as x:
    print(os.path.basename(d), "no eval", x)
PY
done
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE &&
  python tools/stat56.py $Q $N 2>&1 | grep -E '^==|stalls';
  python tools/stallaxis.py \$(for n in $N; do echo $Q/\$n; done) | python3 -c '
import sys, json
for l in sys.stdin:
    d = json.loads(l); s = d[\"stalls_last3s\"]
    print(d[\"dir\"], \"attempts\", d[\"attempts\"], d[\"share\"], \"| stalls\", s[\"n\"], \"angle\", s[\"angle\"], \"long\", s[\"long_share\"], \">0.7\", s[\"long_share>0.7\"], \"farthest\", s[\"farthest_cm\"])'" < /dev/null 2>&1 | grep -v skybox
echo "VARSTAT_DONE $(date +%T)"
