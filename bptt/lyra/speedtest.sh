#!/bin/bash
# The same timings as clariden/speedtest.sh's base setting, on Lyra's GPU: machine benchmark, engine speed check,
# 50 s of training.
T=$HP_ROOT/runs/${1:-speedtest}; mkdir -p $T
lscpu | grep -i "model name" | head -1
nvidia-smi --query-gpu=index,name,power.limit,temperature.gpu,clocks.max.sm --format=csv,noheader
python tools/gpubench.py 2>&1 | grep -v cuda_timer | tail -1
python tools/smoke.py configs/bptt.toml --out $T/base --checks speed --set learner.window.remat=false > $T/base.log 2>&1
grep -v cuda_timer $T/base.log | grep '"check": "\(speed\|build\)"\|Error' | cut -c1-700
nablapo-train configs/bptt.toml --out $T/train_base --set run.hours=0.014 run.updates=100000 \
  learner.window.remat=false eval.every=1000000 run.ckpt_every=1000000 run.log_every=10 \
  task.goal_angle_min=90 task.goal_angle_max=90 > $T/train_base.log 2>&1
python - $T/train_base/log.jsonl <<'PY'
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"update"')]
us = [r["update_s"] for r in rows[len(rows) // 3:]]
print("== train base: %d logged, median update %.1f ms" % (len(rows), 1e3 * st.median(us)))
PY
nvidia-smi --query-gpu=index,power.draw,temperature.gpu,clocks.sm --format=csv,noheader
echo SPEEDTEST_DONE
