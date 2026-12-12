#!/bin/bash
# chains.sh ROUND ANGLE: the arms of clariden/arms_ROUND.txt on this node's four GPUs, one chain per GPU, for goals
# of ANGLE degrees. Each line of the file: "<gpu> <name> <key=value ...>" (changes against configs/bptt.toml; a
# token %NAME=VALUE sets an environment variable for that arm).
# Environment: MIN (training minutes per arm), UPDATES (cap), EVERY (updates between evaluations), MJ=1 (score
# each arm's last policy in MuJoCo C as well, with the protocol MJ_PROTO).
ROUND=$1; ANG=$2
R=$HP_ROOT/runs/${TAG:-$ROUND}; mkdir -p $R
H=$(python -c "print(${MIN:-6} / 60)")
# Macros: a line "=NAME value ..." of the arms file defines @NAME; @ANG is the node's goal angle, @ANG2 twice it.
MACROS=$(grep "^=" clariden/arms_$ROUND.txt)
expand() {
  local s="$1" k v
  while read -r k v; do [ -n "$k" ] && s=${s//@${k#=}/$v}; done <<< "$MACROS"
  s=${s//@ANG2/$((ANG * 2))}
  echo "${s//@ANG/$ANG}"
}
for g in 0 1 2 3; do
  (
    export CUDA_VISIBLE_DEVICES=$g
    grep -v "^[#=]" clariden/arms_$ROUND.txt | awk -v g=$g '$1 == g' | while read -r _ name sets; do
      sets=$(expand "$sets")
      envs=""; rest=""                       # a token "%NAME=VALUE" is an environment variable of that arm
      for t in $sets; do case $t in %*) envs="$envs ${t#%}";; *) rest="$rest $t";; esac; done
      sets=$rest
      out=$R/a${ANG}_$name
      [ -f $out/DONE ] && continue
      t0=$SECONDS
      # a hard limit: training time + 7 min for compiling and the final evaluation (a stuck run cannot block the chain)
      env $envs timeout --kill-after=30 $(python -c "print(int(${MIN:-6} * 60 + 420))") nablapo-train configs/bptt.toml --out $out --set run.hours=$H run.updates=${UPDATES:-100000} \
        learner.window.remat=false eval.every=${EVERY:-100} run.ckpt_every=${EVERY:-100} run.log_every=25 \
        task.goal_angle_min=$ANG task.goal_angle_max=$ANG $sets > $out.log 2>&1 < /dev/null \
        || echo "ARM_FAILED a${ANG}_$name"
      # MJ=1: the last policy in MuJoCo C on the source model (64 episodes on the CPU)
      [ "${MJ:-0}" = 1 ] && { python tools/evalrun.py $out --protocol ${MJ_PROTO:-configs/eval_mujoco.toml} > $out.mj.log 2>&1 < /dev/null \
        || echo "MJ_FAILED a${ANG}_$name"; }
      echo "arm a${ANG}_$name gpu $g $((SECONDS - t0)) s $(date +%T)"
    done
  ) &
done
wait
echo "CHAINS_DONE $ANG $(date +%T)"
