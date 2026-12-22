#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# The L-peg socket task (configs/p2p_lpeg.toml) with a clearance curriculum, one arm per GPU, 1,024 worlds, m17.
# ARMS file bptt/clariden/socket/<ARMS>.txt, lines "<gpu> <name> <clearances, mm, comma separated> <minutes per phase,
# comma separated> [key=value ...]": phase k trains at clearance k (task.socket_clear) for its minutes; phase k+1 resumes
# phase k's last checkpoint (nablapo-train --resume latest) with only socket_clear changed in config.resolved.toml, so the
# policy, critic, optimizer and normalisers carry over. One clearance = no curriculum. run.hours counts all phases.
# CODE: the code copy. Output: runs/<OUT>/<name> (one run folder through all phases) and <name>.p<k>.log.
set -uo pipefail
U=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218; C=${CODE:?}; R=$U/runs/${OUT:?}; mkdir -p $R
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) arms=${ARMS:?}"
( while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ';')"; done ) > $R/smi.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
  export XLA_FLAGS='--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1'
  cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT
  COMMON='learner.window.remat=true task.remat_names=true run.log_every=10 run.ckpt_every=200 eval.every=250 run.updates=1000000'
  A=\$(grep -v '^#' $C/bptt/clariden/socket/$ARMS.txt)
  for g in \$(awk 'NF {print \$1}' <<< \"\$A\" | sort -u); do
    ( awk -v g=\$g 'NF && \$1 == g' <<< \"\$A\" | while read -r gg nm cl mins sets; do
        export CUDA_VISIBLE_DEVICES=\$g; out=$R/\$nm; tot=0; k=0
        IFS=, read -ra CL <<< \"\$cl\"; IFS=, read -ra MN <<< \"\$mins\"
        for i in \${!CL[@]}; do
          c=\$(python -c \"print(\${CL[\$i]} / 1000)\"); tot=\$(python -c \"print(\$tot + \${MN[\$i]})\"); h=\$(python -c \"print(\$tot / 60)\")
          lim=\$(python -c \"print(int(\${MN[\$i]} * 60 + 900))\"); t0=\$SECONDS
          if [ \$i = 0 ]; then
            timeout --kill-after=30 \$lim nablapo-train configs/p2p_lpeg.toml --out \$out --set run.hours=\$h task.socket_clear=\$c \$COMMON \$sets > \$out.p\$i.log 2>&1 < /dev/null
          else
            sed -i \"s/^socket_clear = .*/socket_clear = \$c/\" \$out/config.resolved.toml; rm -f \$out/DONE
            grep -m1 '^socket_clear' \$out/config.resolved.toml
            timeout --kill-after=30 \$lim nablapo-train --out \$out --resume latest --set run.hours=\$h > \$out.p\$i.log 2>&1 < /dev/null
          fi
          echo \"arm \$nm phase \$i clear \${CL[\$i]} mm rc=\$? \$((SECONDS - t0)) s \$(date +%T) \$(grep -m1 'compiled the update' \$out.p\$i.log)\"
          grep -m3 -E 'Traceback|Error|error:' \$out.p\$i.log | cut -c1-300
        done
      done ) &
  done; wait
" < /dev/null 2>&1 | grep -v skybox
echo "CURRICULUM_DONE $(date +%T)"
