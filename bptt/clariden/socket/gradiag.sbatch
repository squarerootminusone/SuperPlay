#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218/logs/%x-%j.out
# Where the L-peg socket's gradient check fails (NablaEngine parity p2p.sbatch s_lpeg05: 20 of 64 directions on main
# a7c99c5): p2pcheck in float64 with the gradient on the engine of NablaEngine main (ENGINE dir, built by p2p.sbatch),
# three scenes, one per GPU: the 0.5 mm socket (lp05), the same with a 10 mm hole (lp10: the socket rarely touched),
# a plain 60 x 20 x 50 mm box with no socket (box). Each gradient row lists the contact pairs of its state.
set -uo pipefail
U=/iopsstor/scratch/cscs/paulmist/p2p-util-20261218; C=${CODE:?}; O=$U/runs/${OUT:?}; mkdir -p $O
P=/iopsstor/scratch/cscs/paulmist/nablaengine-parity; B=${ENGINE:?}; V=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/venv
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT) engine=$(head -1 $B/ENGINE_COMMIT)"
run() {  # GPU NAME args
  local g=$1 n=$2; shift 2
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    export PATH=$V/bin:\$PATH NVCC=\$(command -v nvcc) PYTHONPATH=$B/src:$U/NablaPO-util/src:$C/bptt DK_CACHE_DIR=$P/cache/gradiag
    export JAX_COMPILATION_CACHE_DIR=$P/cache/jax XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export HP_SHARPA_MOD=${MOD:-} OMP_NUM_THREADS=1 DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=1
    export CUDA_VISIBLE_DEVICES=$g; cd $C/bptt && timeout 2400 python tools/p2pcheck.py $O/$n.json $*" > $O/$n.log 2>&1 < /dev/null
  echo "$n rc=$? $(grep -m1 verdict_pass $O/$n.log)"
}
COM="--cube --arm --table p2p --hand sharpa --per 8 --steps 60 --grad 32 --grad_free"
if [ "${SET:-1}" = 1 ]; then
  run 0 lp05 $COM --lpeg 0.0005 &
  run 1 lp10 $COM --lpeg 0.01 &
  run 2 box $COM --boxdims 0.03,0.01,0.025 &
elif [ "${SET:-1}" = 2 ]; then   # SET=2: the plain box's failures (no socket, some states without contacts): solver convergence, hand, invweight
  BOX="--cube --arm --table p2p --per 8 --steps 60 --grad 32 --grad_free --boxdims 0.03,0.01,0.025"
  run 0 box_it1000 $BOX --hand sharpa --iters 1000 &
  run 1 box_shadow $BOX --hand shadow &
  run 2 box_pwm $BOX --hand sharpa --invweight per_world_mass &
  run 3 box_it1000_shadow $BOX --hand shadow --iters 1000 &
elif [ "${SET:-1}" = 3 ]; then   # SET=3: the Sharpa's failures split by direction: the controls the policy moves, the rest
  BOX="--cube --arm --table p2p --hand sharpa --per 8 --steps 60 --grad 32 --grad_free"
  run 0 box_acted $BOX --boxdims 0.03,0.01,0.025 --grad_dirs acted &
  run 1 box_unacted $BOX --boxdims 0.03,0.01,0.025 --grad_dirs unacted &
  run 2 lp05_acted $BOX --lpeg 0.0005 --grad_dirs acted &
elif [ "${SET:-1}" = 4 ]; then   # SET=4: the same with the actuators at their force limit listed per state
  BOX="--cube --arm --table p2p --hand sharpa --per 8 --steps 60 --grad 32 --grad_free --grad_dirs acted"
  run 0 box_sat $BOX --boxdims 0.03,0.01,0.025 &
  run 1 lp05_sat $BOX --lpeg 0.0005 &
elif [ "${SET:-1}" = 5 ]; then   # SET=5: the Sharpa hand without P2P's arm pose: floating (no arm), on the arm over a plane
  G="--cube --hand sharpa --per 8 --steps 60 --grad 32 --grad_free --grad_dirs acted --boxdims 0.03,0.01,0.025"
  run 0 sh_float $G &
  run 1 sh_arm_plane $G --arm --table plane &
  run 2 sh_arm_p2p $G --arm --table p2p &
elif [ "${SET:-1}" = 6 ]; then   # SET=6: bisect the Sharpa model (scene.py HP_SHARPA_MOD), floating hand, plain box
  G="--cube --hand sharpa --per 8 --steps 60 --grad 32 --grad_free --grad_dirs acted --boxdims 0.03,0.01,0.025"
  ( MOD= run 0 m_base $G; MOD=nokv run 0 m_nokv $G ) &
  ( MOD=noforce run 1 m_noforce $G; MOD=armature=0.005 run 1 m_arm005 $G ) &
  ( MOD=damping=0.05 run 2 m_damp $G; MOD=euler run 2 m_euler $G ) &
  ( MOD=nokv,euler run 3 m_nokv_euler $G; MOD=nokv,noforce,armature=0.005,damping=0.05 run 3 m_all $G ) &
elif [ "${SET:-1}" = 7 ]; then   # SET=7: the engine adjoint's clamp_kv (0, the default: keeps -kv lambda at the forcerange)
  G="--cube --hand sharpa --per 8 --steps 60 --grad 32 --grad_free --grad_dirs acted"
  run 0 ck1_float $G --boxdims 0.03,0.01,0.025 --clamp_kv 1 &
  run 1 ck1_arm $G --boxdims 0.03,0.01,0.025 --arm --table p2p --clamp_kv 1 &
  run 2 ck1_lp05 $G --lpeg 0.0005 --arm --table p2p --clamp_kv 1 &
  run 3 ck0_float $G --boxdims 0.03,0.01,0.025 --clamp_kv 0 &
fi
wait
echo "GRADIAG_DONE $(date +%T)"
