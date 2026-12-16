#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# Play2Perfect's play protocol on both learners: the final NablaMimic policies of the 10 h runs (tools on GPU 0, mix on
# GPU 1) with configs/eval_p2pchain_{2,1}cm.toml, and the released Isaac play policy (chaineval_is.txt, GPUs 2-3) with
# the tolerance pinned. NablaMimic results: RUN/eval_p2pchain_*.json in each run; Isaac: R2/runs/chaineval.
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
R=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213
RUN=$R2/runs/chaineval; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $R2/code/COMMIT)"
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP
cp $R/repro/timing/isaac_runs.sh $R2/code/bptt/clariden/chaineval_is.txt $SNAP/
nm() {  # nm GPU RUNDIR...
  local g=$1; shift
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none \
    uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    source $R2/env.sh && export DK_FP64=0 && cd \$HP_CODE
    for d in $*; do for t in 2 1; do
      echo \"== \$d \${t}cm \$(date +%T)\"
      CUDA_VISIBLE_DEVICES=$g python tools/evalrun.py \$d --protocol configs/eval_p2pchain_\${t}cm.toml --set task.obj_kp_reward=fixed
    done; done" < /dev/null
}
nm 0 $R2/runs/both10h/tools_10h_s0 $R2/runs/both10h/tools_10h_s1 > $RUN/nm_tools.out 2>&1 &
A=$!
nm 1 $R2/runs/mix10h/mix_10h_s0 $R2/runs/mix10h/mix_10h_s1 > $RUN/nm_mix.out 2>&1 &
B=$!
[ "${SKIP_ISAAC:-0}" = 1 ] && ISAAC_ARMS="" || ISAAC_ARMS="$(cat $SNAP/chaineval_is.txt)"   # SKIP_ISAAC=1: NablaMimic only
ARMS="$ISAAC_ARMS" CLUSTER=clariden ROOT=$R P2P_ROOT=/iopsstor/scratch/cscs/paulmist/p2p-20261209 RUN=$RUN \
  NSYS=none PLAY_EPOCHS=100000000 P2P_LOG_SHARES=1 bash $SNAP/isaac_runs.sh > $RUN/isaac.out 2>&1 &
C=$!
wait $A; echo "nm tools rc=$? $(date +%T)"
wait $B; echo "nm mix rc=$? $(date +%T)"
wait $C; echo "isaac rc=$? $(date +%T)"
