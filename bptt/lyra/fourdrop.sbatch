#!/bin/bash
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:08:00
#SBATCH --job-name=fourdrop
#SBATCH --output=/scratch/misterka/p2p-check-20261217/logs/%x-%j.out
# When the policies of the 4 h runs drop the tool (tools/droptime.py), and the training signal in their logs.
C=$(readlink -f /scratch/misterka/p2p-check-20261217/code_four); source $C/bptt/lyra/env-m15.sh; cd $HP_CODE
Q=$R/runs/four_rec; python tools/droptime.py $Q/h4_base_s0 $Q/h4_base_s1 $Q/h4_near_s0 $Q/h4_near_s1
python - <<'P'
import json, numpy as np
for n in ("base_s0", "base_s1", "near_s0", "near_s1"):
    L = [json.loads(x) for x in open(f"/scratch/misterka/p2p-check-20261217/runs/four/h4_{n}/log.jsonl") if '"update_s"' in x]
    if n == "base_s0": print(sorted(L[-1])); print(json.dumps(L[-1])[:2500])
    for lo, hi in ((900, 1100), (4500, 5500), (34000, 36000)):
        S = [r for r in L if lo <= r["update"] < hi]
        m = lambda k: np.round(np.mean([r[k] for r in S if k in r], 0), 5).tolist()
        print(n, lo, {k: m(k) for k in L[-1] if k in ("grad_norm", "clip_stats", "critic_loss", "critic_fit", "rew_mean", "term_rate", "dq_env_q") or k.startswith("rew/")})
P
echo DONE
