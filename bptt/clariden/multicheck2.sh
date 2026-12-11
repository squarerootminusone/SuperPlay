#!/bin/bash
# multicheck2.sh TAG: the arm scene has more than 32 bodies, and the engine's text for that does not build with its
# per-world body_inertial field. Which way of giving each world its box inertia builds on the arm (task.inertia:
# body, torso, fixed), and does it agree with MuJoCo C per size? One mode per GPU; GPU 3: the floating hand, 8 sizes.
T=$HP_ROOT/runs/${1:-multicheck2}; mkdir -p $T
S8=20x20x20+30x30x30+40x40x40+40x30x15+60x20x20+20x20x60+50x50x8+50x50x50
S="--set learner.window.remat=false task.kp_len=0.051 task.cone=pyramidal task.sizes=$S8"
show() { grep -v cuda_timer $1 | grep '"check": "\(speed\|build\|mujoco\)"\|Error\|error\|Unsupported' | cut -c1-1500; }
cond() {  # cond NAME GPU CHECKS "extra sets"
  ( export CUDA_VISIBLE_DEVICES=$2
    python tools/smoke.py configs/bptt.toml --out $T/$1 --checks $3 --envs 1024 4096 $S $4 > $T/$1.log 2>&1 < /dev/null
    echo "== $1 gpu $2 $(date +%T)"; show $T/$1.log )
}
cond arm_torso 0 mujoco,speed "task.arm=iiwa14 task.inertia=torso" &
cond arm_fixed 1 mujoco,speed "task.arm=iiwa14 task.inertia=fixed" &
cond arm_body 2 mujoco "task.arm=iiwa14 task.inertia=body" &
( cond hand8_body 3 mujoco,speed ""; cond hand8_torso 3 mujoco "task.inertia=torso" ) &
wait
echo "MULTICHECK2_DONE $(date +%T)"
