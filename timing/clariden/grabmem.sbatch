#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/logs/%x-%j.out
# Memory and speed of GRAB mesh objects (grab-play code at R/grab-code, floating Shadow hand) against the cube: ARMS_FILE,
# TAG. GPU memory of every GPU is sampled every 2 s into RUN/mem.txt (JAX preallocation is off in nabla_env.sh, so
# nvidia-smi shows what the engine and XLA hold); an arm's peak is the largest sample on its GPU while it ran.
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213
RUN=$R/runs/$TAG; mkdir -p $RUN
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) tag=$TAG grab-code=$(cat $R/grab-code/COMMIT)"
( while sleep 2; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; done ) > $RUN/mem.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
export ARMS=$(cat $ARMS_FILE)
SNAP=$RUN/scripts-$SLURM_JOB_ID; mkdir -p $SNAP; cp $R/repro/timing/*.sh $SNAP/
srun --nodes=1 --ntasks=1 --cpu-bind=none uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 \
  --view=default -- bash -c "source $R/repro/timing/clariden/nabla_env.sh && export HP_CODE=$R/grab-code/bptt PYTHONPATH=$R/grab-code/bptt:\$PYTHONPATH && cd \$HP_CODE && python -c \"import handplay; print(\x27handplay from\x27, handplay.__file__)\"  && && \
  TASK_OVERRIDE='task.goal_angle_min=180 task.goal_angle_max=180' PREBUILD_SCENES=none RUN=$RUN bash $SNAP/nabla_runs.sh"
echo "JOB_DONE $(date +%T)"
