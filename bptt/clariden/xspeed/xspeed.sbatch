#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-xspeed-20261220/logs/%x-%j.out
# Speed ideas from XMimic / XSoma on the P2P default (bptt/notes/xmimic_speed_memo_20261220.md), one node, 1,024 worlds.
# Engine: NablaEngine feat/xmimic-speed (ENGINE, its kernel cache ENGCACHE) with env-m18.sh's speed switches (ENVF: another
# env file of bptt/clariden, e.g. env-m18d.sh); learner
# NablaPO-mem (env-m18.sh's). Phases run one after another; each file is bptt/clariden/xspeed/<phase>.txt:
#   bit*   lines "<gpu> <name> [VAR=VALUE ...]": tools/bitcheck.py per line (chains per <gpu> token in parallel, in order
#          within one), then every result compared with the phase's first line
#   other  timing/nabla_runs.sh arms (PROF_START=30 PROF_N=4, NSYS=util/wrap.sh)
#   A phase whose name contains "mps" runs under a CUDA MPS control daemon (all four GPUs visible, pipe /tmp/p2pmps/pipe):
#   the lines that name that pipe (CUDA_MPS_PIPE_DIRECTORY) are its clients, the others run without MPS. <gpu> tokens
#   index.tag (2.a, 2.b) put two chains on one GPU side by side.
# Before the phases: libxmdev.so (xmdev.cpp, XLA's device description as a launch setting) into ROOT/xmdev.
# After them: sqlite export + util/analyze.py of every nsys report, util/speed.py.
set -uo pipefail
PHASES=${PHASES//:/ }  # (phases joined by ':' at submission)
ROOT=/iopsstor/scratch/cscs/paulmist/p2p-xspeed-20261220; C=${CODE:?}; RUN=$ROOT/runs/${OUT:?}; mkdir -p $RUN
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214
P=$C/bptt/clariden/xspeed; U=$C/bptt/clariden/util
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) engine=${ENGINE:?} phases=$PHASES"
( while sleep 5; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,memory.used --format=csv,noheader,nounits | tr '\n' ';')"; done ) > $RUN/smi.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
mkdir -p $ROOT/xmdev && [ -s $ROOT/xmdev/libxmdev.so ] || g++ -O2 -shared -fPIC -o $ROOT/xmdev/libxmdev.so $P/xmdev.cpp -ldl
ls -l $ROOT/xmdev/libxmdev.so
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/${ENVF:-env-m18.sh} && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
  export HP_ENGINE=$ENGINE DK_CACHE_DIR=${ENGCACHE:?} JAX_COMPILATION_CACHE_DIR=$ROOT/cache/jax NABLAPO_JAX_CACHE=$ROOT/cache/jax
  export PYTHONPATH=$R2/NablaPO-mem/src:\$HP_ENGINE/src:\$HP_CODE
  cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT && env | grep -E '^DK_' | sort | tr '\n' ' '; echo
  mps_on() { mkdir -p /tmp/p2pmps/pipe /tmp/p2pmps/log; CUDA_MPS_PIPE_DIRECTORY=/tmp/p2pmps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/p2pmps/log nvidia-cuda-mps-control -d && echo \"mps daemon up \$(date +%T)\"; }
  mps_off() { echo get_server_list | CUDA_MPS_PIPE_DIRECTORY=/tmp/p2pmps/pipe nvidia-cuda-mps-control; echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/p2pmps/pipe nvidia-cuda-mps-control; sleep 2; tail -3 /tmp/p2pmps/log/control.log; echo \"mps daemon down \$(date +%T)\"; }
  for ph in $PHASES; do
    echo \"phase \$ph start \$(date +%T)\"
    case \$ph in *mps*) mps_on;; esac
    if [ \${ph#bit} != \$ph ]; then
      mkdir -p $RUN/\$ph; A=\$(grep -v '^#' $P/\$ph.txt)
      for g in \$(awk 'NF {print \$1}' <<< \"\$A\" | sort -u); do
        ( awk -v g=\$g 'NF && \$1 == g' <<< \"\$A\" | while read -r gg nm rest; do
            env CUDA_VISIBLE_DEVICES=\${gg%%.*} \$rest python tools/bitcheck.py ${CFG:-configs/p2p_tools.toml} --out $RUN/\$ph/\$nm.npz > $RUN/\$ph/\$nm.log 2>&1 < /dev/null
            echo \"bit \$nm rc=\$? \$(date +%T) \$(tail -1 $RUN/\$ph/\$nm.log | cut -c1-300)\"; grep -m3 -E 'xmdev|Traceback|Error' $RUN/\$ph/\$nm.log | cut -c1-300; done ) &
      done; wait
      first=\$(awk 'NF {print \$2; exit}' <<< \"\$A\")
      for nm in \$(awk 'NF {print \$2}' <<< \"\$A\" | tail -n +2); do echo \"== \$first vs \$nm\"; python tools/bitcheck.py --compare $RUN/\$ph/\$first.npz $RUN/\$ph/\$nm.npz; done
    else
      CONFIG=${CFG:-configs/p2p_tools.toml} ARMS=\"\$(grep -v '^#' $P/\$ph.txt)\" TASK_OVERRIDE=' ' PREBUILD_SCENES=none \
        PROF_START=30 PROF_N=4 NSYS=$U/wrap.sh RUN=$RUN/\$ph bash $C/timing/nabla_runs.sh
      grep -h -m3 xmdev $RUN/\$ph/*.log 2>/dev/null | sort -u | head -4
    fi
    case \$ph in *mps*) mps_off;; esac
  done
  for so in \$DK_CACHE_DIR/*.so; do echo \"== \$so\"; cuobjdump -res-usage \$so 2>&1 | grep -A1 -E 'k_(adjoint|post|pre|pre_a|ccd)[^a-z_]' ; done > $RUN/resusage.txt
  cd $RUN && for r in \$(ls */*.nsys-rep 2>/dev/null); do n=\${r%.nsys-rep}; $NSYS export --type sqlite --force-overwrite true -o \$n.sqlite \$r > /dev/null 2>&1 &&
    python $U/analyze.py \$n.sqlite > \${n}_prof.json 2> \${n}_prof.err; echo \"\$n analysed\"; done
  for r in */*.ncu-rep; do [ -s \$r ] || continue; n=\${r%.ncu-rep}; ncu --import \$r --csv --page details > \$n.csv 2>&1; ncu --import \$r --csv --page raw > \${n}_raw.csv 2>&1
    case \$r in */src_*) ncu --import \$r --csv --page source --print-source sass > \${n}_sass.csv 2>&1; ncu --import \$r --csv --page source --print-source cuda > \${n}_cuda.csv 2>&1;; esac; echo \"\$n exported\"; done
" < /dev/null 2>&1 | grep -v skybox
python3 $U/speed.py $RUN
echo "XSPEED_DONE $(date +%T)"
