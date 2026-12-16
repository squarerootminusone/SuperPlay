#!/bin/bash
# twophase.sh ROUND ANGLE: the arms of clariden/arms_ROUND.txt on this node's four GPUs. Each line:
#   "<gpu> <name> <switch_min> <key=value ...>". switch_min > 0: phase 1 trains with the arm's settings for switch_min
#   minutes (in OUT.p1), then the run is copied to OUT, its config's task.obj_solimp emptied (the default contact) and
#   resumed from its last full checkpoint until MIN minutes in all. switch_min 0: one phase with the default contact.
# The node selects its lines by NODE (0 or 1): line i goes to node i % 2.
ROUND=$1; ANG=$2
R=$HP_ROOT/runs/${TAG:-$ROUND}; mkdir -p $R
B="learner.actor.norm=ln1p learner.critic.norm=ln1p"
COMMON="learner.window.remat=false eval.every=${EVERY:-25} run.ckpt_every=${EVERY:-25} run.log_every=25 task.goal_angle_min=$ANG task.goal_angle_max=$ANG"
grep -v "^#" clariden/arms_$ROUND.txt | awk -v n=${NODE:-0} 'NR % 2 == n' > /tmp/arms_$ROUND.$NODE.txt
for g in 0 1 2 3; do
  (
    export CUDA_VISIBLE_DEVICES=$g
    awk -v g=$g '$1 == g' /tmp/arms_$ROUND.$NODE.txt | while read -r _ name sw sets; do
      out=$R/a${ANG}_$name
      [ -f $out/DONE ] && continue
      t0=$SECONDS
      if [ "$sw" = "0" ]; then
        timeout --kill-after=30 $(python -c "print(int(${MIN:-5} * 60 + 420))") nablapo-train configs/bptt.toml --out $out \
          --set run.hours=$(python -c "print(${MIN:-5} / 60)") $B $COMMON $sets > $out.log 2>&1 < /dev/null || echo "ARM_FAILED $name"
      else
        timeout --kill-after=30 $(python -c "print(int($sw * 60 + 420))") nablapo-train configs/bptt.toml --out $out.p1 \
          --set run.hours=$(python -c "print($sw / 60)") $B $COMMON $sets > $out.p1.log 2>&1 < /dev/null || echo "ARM_FAILED $name p1"
        rm -rf $out; cp -r $out.p1 $out; rm -f $out/DONE
        sed -i 's/^obj_solimp = .*/obj_solimp = ""/' $out/config.resolved.toml
        grep -n "^obj_solimp" $out/config.resolved.toml | head -1
        timeout --kill-after=30 $(python -c "print(int((${MIN:-5} - $sw) * 60 + 420))") nablapo-train --out $out --resume latest \
          --set run.hours=$(python -c "print(${MIN:-5} / 60)") > $out.log 2>&1 < /dev/null || echo "ARM_FAILED $name p2"
      fi
      echo "arm $name gpu $g $((SECONDS - t0)) s $(date +%T)"
    done
  ) &
done
wait
echo "CHAINS_DONE $(date +%T)"
