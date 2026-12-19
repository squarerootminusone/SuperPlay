#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# 1 h tests (why_a.txt or why_b.txt, ARMSF) on the P2P default (configs/p2p_tools.toml), 4 arms on one node,
# NablaEngine m17; then tools/dropwhy.py on each arm's last checkpoint.
# CODE: the code copy (R3/codes/<commit> of main), fixed at submission. Outputs R3/runs/${OUT:-h10}.
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; RUN=$R3/runs/${OUT:-why}; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
for pair in ${ARMSF:?}:configs/p2p_tools.toml; do
  F=${pair%%:*}; CF=${pair##*:}
  ARMS=$(grep -v '^#' $C/bptt/clariden/$F | while read -r g n rest; do [ -e $RUN/$n/DONE ] || echo "$g $n $rest"; done)
  [ -n "$ARMS" ] || continue
  echo "$ARMS" | awk -v c=$CF '{print "arm", $1, $2, c}'
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT &&
     CONFIG=$CF ARMS='$ARMS' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$RUN bash $C/timing/nabla_runs.sh" < /dev/null 2>&1 | grep -v skybox &
done
wait
for d in $RUN/w_*/; do echo "$(basename $d) DONE=$(cat $d/DONE 2>/dev/null) $(tail -1 $d/log.jsonl 2>/dev/null | cut -c1-160)"; done
echo "WHY_TRAIN_DONE $(date +%T)"
[ -n "${NOEVAL:-}" ] && exit 0                 # NOEVAL=1: training only (smoke runs)
# each arm's last checkpoint through tools/dropwhy.py (its own config), one per GPU
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE
  grep -v '^#' $C/bptt/clariden/$ARMSF | { while read -r g n rest; do
    CUDA_VISIBLE_DEVICES=\$g python tools/dropwhy.py $RUN/\$n $RUN/\$n/dropwhy > $RUN/\$n/dropwhy.log 2>&1 < /dev/null &
  done; wait; }" < /dev/null 2>&1 | grep -v skybox
for d in $RUN/w_*/; do echo "== $(basename $d)"; grep -a '^DROPWHY' $d/dropwhy.log | cut -c1-3000; grep -a -A8 Traceback $d/dropwhy.log | tail -8; done
echo "WHY_EVAL_DONE $(date +%T)"
