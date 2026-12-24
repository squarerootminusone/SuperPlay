#!/bin/bash
# Builds the engine's CUDA library once (so the parallel chains find it in the cache) and runs the given checks.
python tools/check_handplay_smoke.py configs/bptt.toml --out $HP_ROOT/runs/prebuild_$1 --checks ${2:-geom} --set learner.window.remat=false $PRE_SETS
