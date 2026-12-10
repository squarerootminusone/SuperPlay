#!/bin/bash
# video.sh RUN OUT: on GPU 0, five episodes of RUN's last policy as mp4 (tools/render.py); on GPUs 1-3, 90 s of
# training on the Muon recipe at 512, 1,024 and 4,096 environments while the GPU load is sampled once a second
# (OUT/smi.txt: epoch, then "utilisation %, memory MiB" per GPU).
RUN=$1; OUT=$2; mkdir -p $OUT
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ';')"; sleep 1; done ) > $OUT/smi.txt &
SMI=$!
M="learner.optim.muon_rms=0.1 learner.optim.mup_scale=true learner.actor.init=mup learner.actor.out_scale=0.0 learner.actor.norm=ln1p learner.critic.init=mup learner.critic.out_scale=0.0 learner.critic.norm=ln1p"
i=1; P=""
for n in 512 1024 4096; do
  ( export CUDA_VISIBLE_DEVICES=$i
    nablapo-train configs/bptt.toml --out $OUT/util_$n --set run.hours=0.025 run.updates=100000 \
      learner.window.remat=false eval.every=1000000 run.ckpt_every=1000000 run.log_every=25 \
      task.goal_angle_min=90 task.goal_angle_max=90 $M learner.num_envs=$n learner.targets.batch=$((n * 4)) \
      > $OUT/util_$n.log 2>&1 < /dev/null
    echo "util $n gpu $i end $(date +%s)" ) &
  P="$P $!"; i=$((i + 1))
done
( export CUDA_VISIBLE_DEVICES=0
  python tools/render.py rollout $RUN $OUT --episodes 5 2>&1 | grep -v cuda_timer | cut -c1-1500
  MUJOCO_GL=egl python tools/render.py render $OUT 2>&1 | tail -8
  [ -f $OUT/episode_4.mp4 ] || { echo "EGL failed, trying OSMesa"; MUJOCO_GL=osmesa python tools/render.py render $OUT 2>&1 | tail -8; } )
wait $P
kill $SMI
echo "VIDEO_DONE $(date +%T)"
