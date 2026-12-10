#!/bin/bash
# speedtest.sh TAG: why is an update slower here than on Lyra's GPU? Times the engine (tools/smoke.py speed: forward
# at 1,024 and 4,096 environments, backward through a 16-step window) and a 50 s training under several settings.
#   base     the environment of the ablations (env.sh)
#   hold     the engine's own sm_90 defaults (without DK_FOREST_FREE_GYRO / DK_FOREST_CCD_COOP)
#   wide     base + DK_FOREST_CHOL_WIDE=1 (the wide Cholesky solve and Newton factor reuse for 36 to 48 DoF)
#   unroll   base + DK_FOREST_HESS_UNROLL=1
#   fast     base + both
#   nodouble base without DK_CCD_DOUBLE
#   orig     base on the unpatched engine (NablaEngine_orig)
# Settings that change the build are also checked against MuJoCo C and for gradients.
T=$HP_ROOT/runs/${1:-speedtest}; mkdir -p $T
S="--set learner.window.remat=false"
cond() {  # cond NAME GPU CHECKS [VAR=VALUE ...]
  local name=$1 gpu=$2 checks=$3; shift 3
  ( export CUDA_VISIBLE_DEVICES=$gpu
    for kv in "$@"; do case $kv in -*) unset ${kv#-};; *) export "$kv";; esac; done
    $BIND python tools/smoke.py configs/bptt.toml --out $T/$name --checks $checks $S > $T/$name.log 2>&1 < /dev/null
    echo "== $name gpu $gpu $(date +%T)"
    grep -v cuda_timer $T/$name.log | grep '"check": "\(speed\|build\|grad\)"\|Error\|error' | cut -c1-700
    grep -v cuda_timer $T/$name.log | grep '"check": "mujoco"' | cut -c1-560 )
}
train() {  # train NAME GPU [VAR=VALUE ...]
  local name=$1 gpu=$2; shift 2
  ( export CUDA_VISIBLE_DEVICES=$gpu
    for kv in "$@"; do export "$kv"; done
    nablapo-train configs/bptt.toml --out $T/train_$name --set run.hours=0.014 run.updates=100000 \
      learner.window.remat=false eval.every=1000000 run.ckpt_every=1000000 run.log_every=10 \
      task.goal_angle_min=90 task.goal_angle_max=90 > $T/train_$name.log 2>&1 < /dev/null
    python - $T/train_$name/log.jsonl $name <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"update"')]
us = [r["update_s"] for r in rows[len(rows) // 3:]]
print("== train %s: %d logged, median update %.1f ms" % (sys.argv[2], len(rows), 1e3 * st.median(us)))
PY
  )
}
echo "--- node $(hostname) $(date +%T)"; lscpu | grep -i "model name" | head -1
nvidia-smi --query-gpu=index,name,power.limit,temperature.gpu,clocks.max.sm --format=csv,noheader
echo "--- 1 machine timings without the engine (GPU 0 alone)"
CUDA_VISIBLE_DEVICES=0 python tools/gpubench.py 2>&1 | grep -v cuda_timer | tail -1
echo "--- 2 base, GPU 0 alone"
cond base_solo 0 speed
echo "--- 3 base on four GPUs at once (as in the ablation rounds), and bound to each GPU's own CPU"
for g in 0 1; do cond base_par$g $g speed & done
for g in 2 3; do ( BIND="taskset -c $((g * 72))-$((g * 72 + 71))"; cond base_bound$g $g speed ) & done
wait
echo "--- 4 engine settings (one per GPU)"
cond wide 0 speed,mujoco,grad DK_FOREST_CHOL_WIDE=1 &
cond unroll 1 speed,mujoco,grad DK_FOREST_HESS_UNROLL=1 &
cond fast 2 speed,mujoco,grad DK_FOREST_CHOL_WIDE=1 DK_FOREST_HESS_UNROLL=1 &
cond hold 3 speed -DK_FOREST_FREE_GYRO -DK_FOREST_CCD_COOP &
wait
echo "--- 5 training updates, and the remaining settings"
train base 0 &
train fast 1 DK_FOREST_CHOL_WIDE=1 DK_FOREST_HESS_UNROLL=1 &
cond nodouble 2 speed -DK_CCD_DOUBLE &
[ -d $HP_ROOT/NablaEngine_orig/src ] && cond orig 3 speed PYTHONPATH=$HP_ROOT/NablaEngine_orig/src &
wait
nvidia-smi --query-gpu=index,power.draw,temperature.gpu,clocks.sm --format=csv,noheader
echo "SPEEDTEST_DONE $(date +%T)"
