#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# GPU utilization of the P2P default (p2p_tools.toml through timing/nabla_runs.sh, learner nm = 2,048 worlds, m17 with its
# speed switches). Phases run one after another on one node; each is a nabla_runs.sh call with its own arms file
# (bptt/clariden/util/<PHASES item>.txt) and run folder runs/<OUT>/<phase>:
#   <name>.txt          arms as nabla_runs.sh lines; a phase name ending in _bind runs with BIND_NUMA=1 on <name minus _bind>.txt
# CODE: the code copy (codes/<commit>), fixed at submission. Learner: NablaPO-util (NablaPO-mem + host_ahead.patch, off
# unless NABLAPO_HOST_AHEAD=1). Before the phases: register, stack and spill counts of the engine's kernels (cuobjdump).
# ENGINE / ENGCACHE (optional): another engine checkout and its kernel cache in place of env-m17.sh's. A phase whose
# file name starts with "bit" holds lines "<gpu> <name> [VAR=VALUE ...] [-- task.x=v ...]": tools/bitcheck.py runs per line (in parallel
# per GPU, in order on one GPU), then every result is compared with the phase's first line.
# A phase whose file name starts with "sock" holds lines "<gpu> <name> [socketcheck.py arguments]": tools/socketcheck.py
# on the config CFG per line (the L-peg socket scene). CFG (optional): the config of every phase (default
# configs/p2p_tools.toml).
# After them: sqlite export + analyze.py + gaps.py of every nsys report, CSV export + ncu_sum.py of every ncu report.
set -uo pipefail
U=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218; C=${CODE:?}; RUN=$U/runs/${OUT:?}; mkdir -p $RUN
P=$C/bptt/clariden/util
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) phases=${PHASES:?}"
( while sleep 5; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,memory.used --format=csv,noheader,nounits | tr '\n' ';')"; done ) > $RUN/smi.txt &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
  [ -n \"${ENGINE:-}\" ] && export HP_ENGINE=${ENGINE:-} DK_CACHE_DIR=${ENGCACHE:-}
  export PYTHONPATH=$U/NablaPO-util/src:\$HP_ENGINE/src:\$HP_CODE
  cd \$HP_CODE && head -1 \$HP_ENGINE/ENGINE_COMMIT && python -c 'import nablapo.core.trainer as t; print(\"learner\", t.__file__, \"ahead\" , hasattr(t, \"_AHEAD\"))'
  [ -s $RUN/resusage.txt ] || for so in \$DK_CACHE_DIR/*.so; do echo \"== \$so\"; cuobjdump -res-usage \$so 2>&1 | grep -A1 -E 'k_(adjoint|post|pre|pre_a|ccd)[^a-z_]' ; done > $RUN/resusage.txt
  for ph in $PHASES; do
    f=\${ph%_bind}; b=0; [ \$f != \$ph ] && b=1
    echo \"phase \$ph start \$(date +%T)\"
    if [ \${f#sock} != \$f ]; then
      mkdir -p $RUN/\$ph; A=\$(grep -v '^#' $P/\$f.txt)
      for g in \$(awk 'NF {print \$1}' <<< \"\$A\" | sort -u); do
        ( awk -v g=\$g 'NF && \$1 == g' <<< \"\$A\" | while read -r gg nm rest; do
            CUDA_VISIBLE_DEVICES=\$g python tools/socketcheck.py ${CFG:-configs/p2p_tools.toml} --out $RUN/\$ph/\$nm \$rest > $RUN/\$ph/\$nm.log 2>&1 < /dev/null
            echo \"sock \$nm rc=\$? \$(date +%T)\"; grep -E '^\\{' $RUN/\$ph/\$nm.log | cut -c1-900; grep -m3 -E 'Traceback|Error' $RUN/\$ph/\$nm.log | cut -c1-300; done ) &
      done; wait
      continue
    fi
    if [ \${f#bit} != \$f ]; then
      mkdir -p $RUN/\$ph; A=\$(grep -v '^#' $P/\$f.txt)
      for g in \$(awk 'NF {print \$1}' <<< \"\$A\" | sort -u); do
        ( awk -v g=\$g 'NF && \$1 == g' <<< \"\$A\" | while read -r gg nm rest; do
            rest=\" \$rest \"; envs=\${rest%% -- *}; sets=; [ \"\$envs\" != \"\$rest\" ] && sets=\"--set \${rest#* -- }\"
            env CUDA_VISIBLE_DEVICES=\$g \$envs python tools/bitcheck.py ${CFG:-configs/p2p_tools.toml} --out $RUN/\$ph/\$nm.npz \$sets > $RUN/\$ph/\$nm.log 2>&1 < /dev/null
            echo \"bit \$nm rc=\$? \$(date +%T) \$(tail -1 $RUN/\$ph/\$nm.log | cut -c1-300)\"; done ) &
      done; wait
      first=\$(awk 'NF {print \$2; exit}' <<< \"\$A\")
      for nm in \$(awk 'NF {print \$2}' <<< \"\$A\" | tail -n +2); do echo \"== \$first vs \$nm\"; python tools/bitcheck.py --compare $RUN/\$ph/\$first.npz $RUN/\$ph/\$nm.npz; done
      continue
    fi
    CONFIG=${CFG:-configs/p2p_tools.toml} ARMS=\"\$(grep -v '^#' $P/\$f.txt)\" TASK_OVERRIDE=' ' PREBUILD_SCENES=none BIND_NUMA=\$b \
      PROF_START=30 PROF_N=4 NSYS=$P/wrap.sh RUN=$RUN/\$ph bash $C/timing/nabla_runs.sh
  done
  for so in \$DK_CACHE_DIR/*.so; do echo \"== \$so\"; cuobjdump -res-usage \$so 2>&1 | grep -A1 -E 'k_(adjoint|post|pre|pre_a|ccd)[^a-z_]' ; done > $RUN/resusage_end.txt
  cd $RUN && for r in \$(ls */*.nsys-rep 2>/dev/null); do n=\${r%.nsys-rep}; $NSYS export --type sqlite --force-overwrite true -o \$n.sqlite \$r > /dev/null 2>&1 &&
    python $P/analyze.py \$n.sqlite > \${n}_prof.json 2> \${n}_prof.err; python $P/gaps.py \$n.sqlite > \${n}_gaps.json 2> \${n}_gaps.err; echo \"\$n analysed\"; done
  for r in */*.ncu-rep; do [ -s \$r ] || continue; n=\${r%.ncu-rep}; ncu --import \$r --csv --page details > \$n.csv 2>&1; ncu --import \$r --csv --page raw > \${n}_raw.csv 2>&1
    case \$r in */src_*) ncu --import \$r --csv --page source --print-source sass > \${n}_sass.csv 2>&1; ncu --import \$r --csv --page source --print-source cuda > \${n}_cuda.csv 2>&1;; esac; echo \"\$n exported\"; done
  for d in */; do ls \$d/ncu_*.csv > /dev/null 2>&1 && python $P/ncu_sum.py \$d > \$d/ncu_sum.json 2>&1; done
" < /dev/null 2>&1 | grep -v skybox
python3 $P/speed.py $RUN
echo "UTIL_DONE $(date +%T)"
