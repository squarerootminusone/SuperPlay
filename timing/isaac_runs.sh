#!/bin/bash
# isaac_runs.sh: short timed runs of the original Play2Perfect (Isaac Lab + SAPG), one process per GPU.
#   CLUSTER=lyra|clariden, ROOT (this timing root), P2P_ROOT (the Isaac repro root with upstream/ and the image),
#   RUN (output folder), NSYS (nsys binary), ARMS (lines "<gpu> <name> <play|ft> <P2P_OPT or -> <nsys 0|1> [hydra overrides joined by |]"; the arms
#   of one GPU run one after another). Each run prints P2PTIMING lines (per epoch, stage times) into RUN/<name>.log;
#   with nsys a report RUN/<name>.nsys-rep over epochs PROF_START..PROF_START+PROF_N-1, after which the run ends.
set -uo pipefail
CODE=$ROOT/repro
P2P_UP=$P2P_ROOT/upstream
PLAY_EPOCHS=${PLAY_EPOCHS:-40}; FT_EPOCHS=${FT_EPOCHS:-40}
PROF_START=${PROF_START:-30}; PROF_N=${PROF_N:-3}
mkdir -p $RUN

isaac_exec() {  # isaac_exec GPU LOG cmd...  (inside the Isaac Lab image, cwd = upstream)
  local g=$1 log=$2; shift 2
  if [ "$CLUSTER" = lyra ]; then
    local t=${SLURM_TMPDIR:-/tmp}/p2p-$SLURM_JOB_ID-$g; mkdir -p $t/{home,kit_cache,kit_data,kit_logs}
    CUDA_VISIBLE_DEVICES=$g apptainer exec --nv --cleanenv --writable-tmpfs --home $t/home -B $P2P_ROOT -B $ROOT -B /ssoft \
      -B $t/kit_cache:/isaac-sim/kit/cache -B $t/kit_data:/isaac-sim/kit/data -B $t/kit_logs:/isaac-sim/kit/logs \
      --env OMNI_KIT_ACCEPT_EULA=YES,ACCEPT_EULA=Y,PRIVACY_CONSENT=N,WANDB_MODE=disabled,CUDA_VISIBLE_DEVICES=$g \
      --env PYTHONUSERBASE=$P2P_ROOT/pyuser --env PYTHONPATH=$P2P_ROOT/pyfirst:$P2P_UP/rl_games:$P2P_UP \
      --env HF_HOME=$P2P_ROOT/hf --env P2P_TIMERS=1,P2P_PROF_START=$PROF_START,P2P_PROF_N=$PROF_N \
      --env P2P_OPT="$OPT" --env NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
      --pwd $P2P_UP $P2P_ROOT/img/isaac-lab-2.3.2.sif "$@" > $log 2>&1 < /dev/null
  else
    CUDA_VISIBLE_DEVICES=$g P2P_TIMERS=1 P2P_PROF_START=$PROF_START P2P_PROF_N=$PROF_N P2P_OPT="$OPT" \
      NSYS_NVTX_PROFILER_REGISTER_ONLY=0 srun --overlap --ntasks=1 --cpus-per-task=288 --cpu-bind=none \
      --environment=$CODE/timing/clariden/isaac_time.toml taskset -c $((72 * g))-$((72 * g + 71)) "$@" > $log 2>&1 < /dev/null
  fi
}

arm() {  # arm GPU NAME STAGE OPT NSYS [EXTRA]
  local g=$1 nm=$2 st=$3 nsys=$5 ex=${6:--}; OPT=$4; [ "$OPT" = - ] && OPT=""
  local a
  if [ $st = play ]; then
    a=(--task Isaacsimenvs-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless env.scene.num_envs=24576
       agent.params.config.expl_coef_block_size=4096 agent.params.config.max_epochs=$PLAY_EPOCHS)
  else
    a=(--task Isaacsimenvs-PreciseAssembly-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless
       --checkpoint $P2P_UP/pretrained_policy/model.pth --checkpoint_load_mode weights env.scene.num_envs=12288
       env.precise_assembly.problem=${FT_PROBLEM:-tight_insertion} agent.params.config.expl_coef_block_size=2048
       agent.params.config.max_epochs=$FT_EPOCHS)
  fi
  a+=(agent.params.seed=42 agent.params.config.save_frequency=1000000 agent.params.config.save_best_after=100000000
      hydra.run.dir=$RUN/hydra_$nm)
  [ "$ex" != - ] && { IFS="|" read -ra xs <<< "$ex"; a+=("${xs[@]}"); }
  local pre=()
  [ "$nsys" = 1 ] && pre=($NSYS profile -o $RUN/$nm --force-overwrite=true --trace=cuda,nvtx --sample=none
                          --cpuctxsw=none --capture-range=nvtx --nvtx-capture=PROFILE --capture-range-end=stop-shutdown
                          --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0)
  local t0=$SECONDS
  echo "arm $nm gpu $g start $(date +%T) opt=[$OPT] nsys=$nsys extra=[$ex]"
  isaac_exec $g $RUN/$nm.log "${pre[@]}" /isaac-sim/python.sh -u $CODE/timing/isaac_timed.py "${a[@]}"
  echo "arm $nm gpu $g rc=$? $((SECONDS - t0)) s $(date +%T) epochs_timed=$(grep -c '^P2PTIMING {' $RUN/$nm.log)"
  grep -m1 -E "Traceback|Error" $RUN/$nm.log | cut -c1-300
}

for g in $(awk '!/^#/ && NF {print $1}' <<< "$ARMS" | sort -u); do
  ( awk -v g=$g '!/^#/ && NF && $1 == g' <<< "$ARMS" | while read -r gg nm st opt ns ex; do arm $gg $nm $st $opt $ns "${ex:--}"; done ) &
  sleep 30
done
wait
echo "ISAAC_RUNS_DONE $(date +%T)"
