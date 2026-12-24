#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --partition=debug --time=00:55:00
#SBATCH --job-name=g1-check1
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220/logs/%x-%j.out
# Two-hand play on the G1 (task.robot=g1), checks before round 1, from the code copy codes/$CODE (env-m18d.sh):
#   phase 1, side by side: GPU 0 tools/check_g1_parity.py in float64 (engine against MuJoCo C on scripted two-hand grasps,
#   gradient check; then a short rollout and window gradient under compute-sanitizer memcheck: the scene has no tendon
#   servo, which old engines read out of bounds), GPU 1 the same in float32 (it also builds the float32 engine for the scene), GPU 2 a 4 min training
#   smoke of the tools-only arm (its own scene: the pool's bounds differ), GPU 3 the KUKA default's bitwise check
#   (tools/check_determinism.py, configs/p2p_tools.toml) of this code against main before it (codes/$BASE), and against
#   p2p-xspeed-20261220/runs/ref1/bitref/m18d.npz (branch xspeed's code) for reference;
#   phase 2, once GPU 1's build is there: 6 min smokes of configs/g1_play.toml (GPU 1) and of the right-hand-off arm
#   (GPU 3), evaluation every 100 updates. Arms as round 1's (bptt/clariden/run_arms.sh, 1,024 worlds).
set -uo pipefail
R=/iopsstor/scratch/cscs/paulmist/p2p-g1-20261220
CODE=$R/codes/${CODE:?}; ENVF=$CODE/bptt/clariden/env-m18d.sh; BASE=$R/codes/${BASE:?}
O=$R/runs/${RUNDIR:-check1}; mkdir -p $O
REACH=$R/dev/out/reach_main.npz
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT)"
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
run() {  # run GPU NAME FP64 command... (ENV=another env file: another code copy)
  local g=$1 n=$2 f=$3; shift 3
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source ${ENV:-$ENVF} && export DK_FP64=$f CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_PREALLOCATE=false && cd \$HP_CODE && { $*; } > $O/$n.log 2>&1;
    echo \"$n rc=\$? \$(date +%T)\"; grep '^{\"check\"' $O/$n.log | cut -c1-1500; grep -m3 -E 'Traceback|Error' $O/$n.log | cut -c1-300" < /dev/null
}
arms() {  # arms "LINES" (bptt/clariden/run_arms.sh)
  srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c \
    "source $ENVF && export DK_FP64=0 && cd \$HP_CODE && CONFIG=configs/g1_play.toml ARMS='$1' TASK_OVERRIDE=' ' PREBUILD_SCENES=none RUN=$O bash $CODE/bptt/clariden/run_arms.sh" < /dev/null 2>&1 | grep -v skybox
}
A="learner.num_envs=1024|learner.window.remat=true|task.remat_names=true|%XLA=cbw|eval.every=100|run.seed=0"
( run 0 check64 1 python tools/check_g1_parity.py configs/g1_play.toml $O/check64.json --reach $REACH --per_kind 2 --grad 8
  run 0 sanit 0 "timeout 1500 compute-sanitizer --tool memcheck --error-exitcode 9 python tools/check_determinism.py configs/g1_play.toml --out $O/sanit.npz --n 64 --warm 3 --horizon 2; echo sanitizer_rc=\$?" ) &
run 1 check32 0 python tools/check_g1_parity.py configs/g1_play.toml $O/check32.json --reach $REACH --per_kind 2 --grad 0 &
P1=$!
arms "2 smoke_tools nm $A|task.g1_kinds=tool bench 4" &
( ENV=$BASE/bptt/clariden/env-m18d.sh run 3 bitbase 0 python tools/check_determinism.py configs/p2p_tools.toml --out $O/bitbase.npz --n 1024
  run 3 bitkuka 0 "python tools/check_determinism.py configs/p2p_tools.toml --out $O/bitkuka.npz --n 1024 && python tools/check_determinism.py --compare $O/bitbase.npz $O/bitkuka.npz; python tools/check_determinism.py --compare /iopsstor/scratch/cscs/paulmist/p2p-xspeed-20261220/runs/ref1/bitref/m18d.npz $O/bitkuka.npz" ) &
P3=$!
wait $P1
arms "1 smoke_g1 nm $A bench 6" &
wait $P3; tail -26 $O/bitkuka.log
arms "3 smoke_left nm $A|task.g1_hands=left bench 6" &
wait
for n in smoke_tools smoke_g1 smoke_left; do
  echo "== $n"; grep -m1 "compiled the update" $O/$n.log; grep -m3 -E "Traceback|Error" $O/$n.log | cut -c1-300
  python3 -c "
import json
L=[json.loads(l) for l in open('$O/$n/log.jsonl') if l.startswith('{')]
u=[l for l in L if 'update_s' in l]
print('updates', u[-1]['update'] if u else None, 'update_s median', sorted(x['update_s'] for x in u[5:])[len(u[5:])//2] if len(u)>6 else None)
for l in L:
    if 'eval' in l or any(k.startswith('eval') for k in l): print(json.dumps(l)[:900])
" 2>&1 | tail -6
done
echo "== sanitizer"; grep -E "ERROR SUMMARY|sanitizer_rc|Invalid|worlds_with" $O/sanit.log | head -8
echo "CHECK1_DONE $(date +%T)"
