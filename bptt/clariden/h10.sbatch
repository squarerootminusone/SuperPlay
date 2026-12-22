#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# 10 h of the P2P default (GPUs 0-1, h10_def.txt, configs/p2p_tools.toml) and of the noisy config (GPUs 2-3, h10_noisy.txt,
# configs/p2p_tools_noisy.toml) on one node, NablaEngine m17: two timing/nabla_runs.sh at once, each with its own config.
# CODE: the code copy (R3/codes/<commit> of main), fixed at submission. Outputs R3/runs/${OUT:-h10}.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; RUN=$R3/runs/${OUT:-h10}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for pair in h10_def.txt:configs/p2p_tools.toml h10_noisy.txt:configs/p2p_tools_noisy.toml; do
  F=${pair%%:*}; CF=${pair##*:}
  ARMS=$(grep -v '^#' $C/bptt/clariden/$F | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
  [ -n "$ARMS" ] || continue
  echo "$ARMS" | awk -v c=$CF '{print "arm", $1, $2, c}'
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT &&
     CONFIG=$CF ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox &
done
wait
for d in $RUN/h10_*/; do echo "$(basename $d) DONE=$(cat $d/DONE 2>/dev/null) $(tail -1 $d/log.jsonl 2>/dev/null | cut -c1-160)"; done
echo "H10_DONE $(date +%T)"
