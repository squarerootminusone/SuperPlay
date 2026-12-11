#!/bin/bash
# multicheck.sh TAG: several box sizes in one build (task.sizes: the engine's per-world object size and inertia).
#   1 which inverse-weight mode the model builds with (per_world, else per_world_mass, else model)
#   2 in parallel: GPU 0 the floating hand against MuJoCo C per size, speed up to 16,384 environments, gradients;
#     GPU 1 the same scene on the unpatched engine; GPU 2 the arm, then one box with the same cone; GPU 3 a 75 s training at 4,096 environments
#     with its evaluations (engine and MuJoCo C).
T=$HP_ROOT/runs/${1:-multicheck}; mkdir -p $T
SZ=${SIZES:-20x20x20+30x30x30+40x40x40+40x30x15}
S="--set learner.window.remat=false task.kp_len=0.051 task.cone=pyramidal task.sizes=$SZ"
show() { grep -v cuda_timer $1 | grep '"check": "\(speed\|build\|grad\|mujoco\)"\|Error\|error\|Unsupported' | cut -c1-${2:-900}; }
IW=""
for iw in per_world per_world_mass model; do
  CUDA_VISIBLE_DEVICES=0 python tools/smoke.py configs/bptt.toml --out $T/probe_$iw --checks none $S task.invweight=$iw \
    > $T/probe_$iw.log 2>&1 < /dev/null && { IW=$iw; break; }
  echo "invweight $iw: no build"; grep -v cuda_timer $T/probe_$iw.log | grep "Error\|Unsupported" | tail -3 | cut -c1-600
done
echo "--- 1 invweight mode: ${IW:-none} $(date +%T)"; show $T/probe_$IW.log
[ -z "$IW" ] && { tail -30 $T/probe_model.log | cut -c1-300; exit 1; }
S="$S task.invweight=$IW"
cond() {  # cond NAME GPU CHECKS "extra sets" [VAR=VALUE ...]
  local name=$1 gpu=$2 checks=$3 sets=$4; shift 4
  ( export CUDA_VISIBLE_DEVICES=$gpu
    for kv in "$@"; do export "$kv"; done
    python tools/smoke.py configs/bptt.toml --out $T/$name --checks $checks --envs 1024 4096 16384 $S $sets \
      > $T/$name.log 2>&1 < /dev/null
    echo "== $name gpu $gpu $(date +%T)"; show $T/$name.log 1500; tail -2 $T/$name.log | grep -v '"check"' | cut -c1-300 )
}
cond hand 0 mujoco,speed,script,grad "" &
cond hand_orig 1 mujoco,speed "" PYTHONPATH=$HP_ROOT/NablaEngine_orig/src &
# one size with the pyramidal cone (the single-box runs of the comparison): GPU 2 after the arm
( cond arm 2 mujoco,speed "task.arm=iiwa14"
  S="--set learner.window.remat=false task.kp_len=0.051 task.cone=pyramidal"; cond one_pyramidal 2 mujoco,speed "" ) &
( export CUDA_VISIBLE_DEVICES=3
  nablapo-train configs/bptt.toml --out $T/train --set run.hours=0.021 run.updates=100000 learner.window.remat=false \
    eval.every=40 run.ckpt_every=40 run.log_every=10 task.goal_angle_min=90 task.goal_angle_max=90 \
    learner.num_envs=4096 learner.targets.batch=16384 ${S#--set } > $T/train.log 2>&1 < /dev/null || echo "TRAIN_FAILED"
  python tools/evalrun.py $T/train --protocol configs/eval_mujoco.toml > $T/train.mj.log 2>&1 < /dev/null || echo "MJ_FAILED"
  echo "== train gpu 3 $(date +%T)"
  python - $T/train <<'PY'
import json, sys, statistics as st
p = sys.argv[1]
rows = [json.loads(l) for l in open(p + "/log.jsonl") if l.startswith('{"update"')]
print("updates logged %d, median update %.1f ms" % (len(rows), 1e3 * st.median(r["update_s"] for r in rows[len(rows) // 3:])))
for f in ("eval_handplay_engine.json", "eval_handplay_mujoco.json"):
    try:
        r = json.load(open(p + "/" + f))["results"]
        for u in sorted(r, key=int):
            print(f[5:-5], u, {k: round(v, 3) for k, v in r[u].items() if k.startswith("success") or k in ("lifted", "episodes")})
    except Exception as e:
        print(f, "missing", e)
PY
  grep -v cuda_timer $T/train.log | grep "Error\|Traceback" | tail -3 | cut -c1-300; tail -3 $T/train.mj.log | grep "Error" | cut -c1-300 ) &
wait
echo "MULTICHECK_DONE $(date +%T)"
