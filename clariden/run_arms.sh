#!/bin/bash
# run_arms.sh: short timed runs of the Play2Perfect play task on NablaEngine (Sharpa hand on the KUKA arm, arm links
# touching the table, 180 deg goals), one chain per GPU. Source the cluster's nabla_env.sh first; cwd = $HP_CODE.
#   RUN   output folder; NSYS nsys binary; CONFIG config file (default configs/bptt.toml)
#   ARMS  lines "<gpu> <name> <learner nm|ref> <changes or -> <mode nsys|timers|plain> <minutes>"
#         learner nm  = NablaMimic's recipe (round-1 arm "nablamimic"): 2,048 windows of 32 steps (64 in the recipe;
#                       32 is the default since 14 Dec 2026), replay collector
#                       (4,096 envs, 1,000 steps), Muon/muP, bf16 actor, action targets with step 0.03
#         learner ref = this repo's best BPTT learner (configs/bptt.toml + layer norm, 1,024 windows of 16 steps)
#         shnm / shref = the same two learners with the Shadow hand in place of the Sharpa (SHADOW below)
#         changes     = tokens joined by '|': "%VAR=VALUE" sets an environment variable, anything else is a --set
#         mode nsys   = stage timers + an nsys report over updates PROF_START..+PROF_N-1 (the run ends there)
#              nsysq  = the nsys report without stage timers (no waits between stages: the true host/GPU overlap)
#              timers = stage timers only; plain = neither (the true update time, no waits between stages)
#   BIND_NUMA=1   runs each arm on the CPU cores and memory of its GPU's Grace (numactl, NUMA node = GPU index)
#   MPS_PER_GPU=N opt-in CUDA MPS sharing: run up to N arms per GPU concurrently (1 = off, default; 2-3 for sweeps)
#   STALL_SEC=S   log-stall watchdog timeout after compile (default 300 s; 0 disables; MAX_RESTARTS=2 resumes latest)
set -uo pipefail
mkdir -p $RUN
TASK="task.arm=iiwa14 task.hand=sharpa task.arm_x=-0.9 task.arm_table=true task.goal_angle_min=180 task.goal_angle_max=180"
TASK=${TASK_OVERRIDE:-$TASK}  # e.g. the floating hand of the grab-play code: "task.goal_angle_min=180 task.goal_angle_max=180"
COMMON="learner.window.remat=false eval.every=1000000 run.ckpt_every=1000000 run.log_every=10 run.updates=1000000"
NM="learner.num_envs=2048 learner.window.horizon=32 learner.window.act_noise=0.1 learner.window.cot_clip=3.0 learner.targets.step_rms=0.03 learner.targets.batch=16384 learner.collector.replay_steps=1000 learner.collector.envs=4096 learner.collector.noise=0.1 sampler.start=uniform learner.optim.muon_rms=0.1 learner.optim.mup_scale=true learner.actor.init=mup learner.actor.out_scale=0.0 learner.actor.norm=ln1p learner.critic.init=mup learner.critic.out_scale=0.0 learner.critic.norm=ln1p learner.actor.precision=bf16x learner.schedule.warmup_steps=100"
REF="learner.actor.norm=ln1p learner.critic.norm=ln1p"
# scenes: the default is Play2Perfect's Sharpa hand; "shadow" = Menagerie's Shadow hand on the same arm (runs on sm_90)
SHADOW="task.hand=shadow task.arm_x=-1.1"
# physics step: 3 x 6.67 ms per 20 ms control step is the default since 14 Dec 2026 (learned fastest per minute on the
# cube, phases 7/9); an arm overrides it with task.timestep=..., e.g. 0.002 for the engine's original 10 x 2 ms
PHYS=${PHYS:-task.timestep=0.006666666666666667}
xla_preset() {  # named XLA flag sets (a token "%XLA=<name>")
  case $1 in
    at4) echo "--xla_gpu_autotune_level=4";;
    nocb) echo "--xla_gpu_enable_command_buffer=";;
    lhs) echo "--xla_gpu_enable_latency_hiding_scheduler=true";;
    opt) echo "--xla_gpu_autotune_level=4 --xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_enable_while_loop_double_buffering=true";;
    cbw) echo "--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_scheduling_mode=CONCURRENT";;  # CUDA graphs over loops too, independent kernels side by side
    cbwdump) echo "$(xla_preset cbw) --xla_dump_to=$RUN/xla_dump --xla_dump_hlo_as_text --xla_dump_hlo_module_re=.*actor_step.*";;  # cbw + the actor step's HLO
    *) echo "";;
  esac
}
PROF_START=${PROF_START:-60}; PROF_N=${PROF_N:-4}
MPS_PER_GPU=${MPS_PER_GPU:-1}
STALL_SEC=${STALL_SEC:-300}; STALL_COMPILE_SEC=${STALL_COMPILE_SEC:-900}
MAX_RESTARTS=${MAX_RESTARTS:-2}; WATCH_POLL=${WATCH_POLL:-15}
MPS_BASE=${MPS_BASE:-/tmp/p2p-mps-$$}
MPS_GPUS=()

cleanup_mps() {
  local g
  for g in ${MPS_GPUS[@]+"${MPS_GPUS[@]}"}; do
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_BASE-$g" nvidia-cuda-mps-control > /dev/null 2>&1 || true
  done
  [ ${#MPS_GPUS[@]} -gt 0 ] && rm -rf "$MPS_BASE"-* 2>/dev/null || true
}
trap cleanup_mps EXIT INT TERM

_log_bytes() {  # total bytes of stdout log + log.jsonl (tracks progress even if stdout is buffered)
  local logf=$1 out=$2 a=0 b=0
  [ -f "$logf" ] && a=$(wc -c < "$logf" 2>/dev/null || echo 0)
  [ -f "$out/log.jsonl" ] && b=$(wc -c < "$out/log.jsonl" 2>/dev/null || echo 0)
  echo $((a + b))
}

_run_monitored() {  # _run_monitored GPU NAME OUT LOGF MODE CMD...  -> returns 199 on stall
  local g=$1 nm=$2 out=$3 logf=$4 mode=$5; shift 5
  if [ "$STALL_SEC" -le 0 ] || [[ "$mode" == nsys* ]] || [[ "$mode" == ncu_* ]]; then
    "$@" >> "$logf" 2>&1 < /dev/null
    return $?
  fi
  "$@" >> "$logf" 2>&1 < /dev/null &
  local pid=$! last_sz=$(_log_bytes "$logf" "$out") last_t=$SECONDS cur_sz lim
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$WATCH_POLL"
    kill -0 "$pid" 2>/dev/null || break
    cur_sz=$(_log_bytes "$logf" "$out")
    if [ "$cur_sz" != "$last_sz" ]; then
      last_sz=$cur_sz; last_t=$SECONDS
      continue
    fi
    if [ -f "$out/DONE" ] || [ -f "$out/HALTED" ] || [ -f "$out/DIVERGED" ]; then
      continue
    fi
    if grep -q "compiled the update" "$logf" 2>/dev/null; then lim=$STALL_SEC; else lim=$STALL_COMPILE_SEC; fi
    if [ $((SECONDS - last_t)) -ge "$lim" ]; then
      echo "WATCHDOG: arm $nm gpu $g stalled for $((SECONDS - last_t)) s (limit ${lim} s, $(date +%T)); killing pid $pid"
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 199
    fi
  done
  wait "$pid"
}

arm() {  # arm GPU NAME LEARNER CHANGES MODE MIN
  local g=$1 nm=$2 lr=$3 ch=$4 mode=$5 min=$6
  local sets=() envs=() unsets=() tok
  case $lr in nm) sets+=($NM);; ref) sets+=($REF);; shnm) sets+=($SHADOW $NM);; shref) sets+=($SHADOW $REF);; esac
  sets+=($PHYS)
  if [ "$ch" != - ]; then
    IFS='|' read -ra toks <<< "$ch"
    for tok in "${toks[@]}"; do
      case $tok in
        %XLA=*) envs+=("XLA_FLAGS=$(xla_preset ${tok#%XLA=})");;
        %-*) unsets+=(-u "${tok#%-}");;
        %*) envs+=("${tok#%}");;
        *) sets+=("$tok");;
      esac
    done
  fi
  local pre=()
  case $mode in
    nsys|nsysq) envs+=(NABLAPO_PROF_START=$PROF_START NABLAPO_PROF_N=$PROF_N NSYS_NVTX_PROFILER_REGISTER_ONLY=0)
          [ $mode = nsys ] && envs+=(NABLAPO_STAGE_TIMERS=1)
          pre=($NSYS profile -o $RUN/$nm --force-overwrite=true --trace=cuda,nvtx --sample=none --cpuctxsw=none
               --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture=PROFILE --capture-range-end=stop-shutdown
               --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0);;
    ncu_*) # Nsight Compute of one launch of k_adjoint (ncu_adj) or k_pre (ncu_pre) after NCU_SKIP launches of it, with
           # source lines (-lineinfo: its own engine build) and per-line stall sampling
           local kn=${mode#ncu_}; [ $kn = adj ] && kn=k_adjoint || kn=k_$kn
           envs+=(DK_NVCC_EXTRA=-lineinfo)
           pre=(ncu --target-processes all --kernel-name-base function -k "regex:^${kn}\$" --launch-skip ${NCU_SKIP:-400}
                --launch-count 1 --set full --import-source yes --graph-profiling node -o $RUN/$nm -f);;
    timers) envs+=(NABLAPO_STAGE_TIMERS=1);;
    plain) case $lr in *nm) sets+=(eval.every=50);; *) sets+=(eval.every=200);; esac;;  # success curve (eval time is
  esac                                                                                   # not training time)
  local out=$RUN/$nm t0=$SECONDS bind=() dev_envs=()
  [ "${BIND_NUMA:-0}" = 1 ] && bind=(numactl --cpunodebind=$g --membind=$g)
  if [ -n "${MPS_PIPE:-}" ]; then
    dev_envs=(CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG")
  else
    dev_envs=(CUDA_VISIBLE_DEVICES=$g)
  fi
  local to_s=$(python -c "print(int($min * 90 + 900))") hrs=$(python -c "print($min / 60)")
  local attempt=0 rc=0
  while true; do
    if { [ "$attempt" -gt 0 ] || [ "${RESUME:-0}" = 1 ]; } && ls "$out"/ckpt/full_*.npz > /dev/null 2>&1; then
      echo "arm $nm gpu $g resume (attempt $attempt) $(date +%T) from $(ls "$out"/ckpt/full_*.npz | tail -1)"
      _run_monitored "$g" "$nm" "$out" "$out.log" "$mode" \
        ${bind[@]+"${bind[@]}"} env ${unsets[@]+"${unsets[@]}"} "${dev_envs[@]}" ${envs[@]+"${envs[@]}"} \
        timeout --kill-after=30 "$to_s" \
        nablapo-train --out "$out" --resume latest --set run.hours="$hrs"
      rc=$?
    else
      rm -rf "$out"; : > "$out.log"
      echo "arm $nm gpu $g start (attempt $attempt) $(date +%T) learner=$lr changes=[$ch] mode=$mode min=$min${MPS_PIPE:+ mps=1}"
      _run_monitored "$g" "$nm" "$out" "$out.log" "$mode" \
        ${bind[@]+"${bind[@]}"} env ${unsets[@]+"${unsets[@]}"} "${dev_envs[@]}" ${envs[@]+"${envs[@]}"} \
        timeout --kill-after=30 "$to_s" \
        ${pre[@]+"${pre[@]}"} nablapo-train ${CONFIG:-configs/bptt.toml} --out "$out" \
        --set run.hours="$hrs" $TASK $COMMON ${sets[@]+"${sets[@]}"}
      rc=$?
    fi
    if [ "$rc" -eq 199 ] && [ "$attempt" -lt "$MAX_RESTARTS" ]; then
      attempt=$((attempt + 1))
      echo "arm $nm gpu $g restarting after stall ($attempt/$MAX_RESTARTS) $(date +%T)"
      continue
    fi
    break
  done
  echo "arm $nm gpu $g rc=$rc $((SECONDS - t0)) s $(date +%T) $(grep -m1 'compiled the update' "$out.log")"
  grep -m2 -E "Traceback|Error|error:" "$out.log" | cut -c1-300
}

if [ "${PREBUILD_SCENES:-sharpa}" != "none" ]; then
for sc in ${PREBUILD_SCENES:-sharpa}; do  # build the engine's CUDA library per scene once, before the parallel chains
  t0=$SECONDS; X=""; [ $sc = shadow ] && X=$SHADOW
  CUDA_VISIBLE_DEVICES=0 python tools/check_handplay_smoke.py configs/bptt.toml --out $RUN/prebuild_$sc --checks geom \
    --set learner.window.remat=false $TASK $X > $RUN/prebuild_$sc.log 2>&1 < /dev/null
  echo "prebuild $sc rc=$? $((SECONDS - t0)) s"; grep -m2 -E "Traceback|Error" $RUN/prebuild_$sc.log | cut -c1-300
done
fi
for g in $(awk '!/^#/ && NF {print $1}' <<< "$ARMS" | sort -u); do
  n_g=$(awk -v g="$g" '!/^#/ && NF && $1 == g {c++} END {print c+0}' <<< "$ARMS")
  slots=$MPS_PER_GPU; [ "$slots" -gt "$n_g" ] && slots=$n_g
  if [ "$slots" -gt 1 ]; then
    mkdir -p "$MPS_BASE-$g" "$MPS_BASE-log-$g"
    if CUDA_VISIBLE_DEVICES=$g CUDA_MPS_PIPE_DIRECTORY="$MPS_BASE-$g" CUDA_MPS_LOG_DIRECTORY="$MPS_BASE-log-$g" \
        nvidia-cuda-mps-control -d; then
      MPS_GPUS+=("$g")
      echo "MPS started on gpu $g ($slots concurrent slots, $n_g arms)"
      for ((s=0; s<slots; s++)); do
        ( MPS_PIPE="$MPS_BASE-$g" MPS_LOG="$MPS_BASE-log-$g"
          awk -v g="$g" -v k="$slots" -v s="$s" '!/^#/ && NF && $1 == g { if ((i++ % k) == s) print }' <<< "$ARMS" \
            | while read -r gg nm lr ch mode min; do arm "$gg" "$nm" "$lr" "$ch" "$mode" "$min"; done ) &
      done
      continue
    else
      echo "WARNING: failed to start MPS on gpu $g; falling back to serial queue"
    fi
  fi
  ( awk -v g="$g" '!/^#/ && NF && $1 == g' <<< "$ARMS" | while read -r gg nm lr ch mode min; do arm "$gg" "$nm" "$lr" "$ch" "$mode" "$min"; done ) &
done
wait
echo "NABLA_RUNS_DONE $(date +%T)"
