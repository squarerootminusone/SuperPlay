#!/bin/bash
# One-time setup on the Lyra login node (network, no GPU): pinned checkouts, a Python 3.12 venv, the packages.
set -euo pipefail
D=/scratch/misterka/p2p-bptt-20261209
mkdir -p $D/cache/dk $D/cache/jax $D/runs $D/logs
cd $D
[ -d NablaPO ] || git clone -q https://github.com/sailab-ai/NablaPO.git
git -C NablaPO checkout -q e5ff5c1
[ -d NablaEngine ] || git clone -q https://github.com/sailab-ai/NablaEngine.git
git -C NablaEngine checkout -q e1ec350
[ -x venv/bin/python ] || uv venv -q --python 3.12 venv
uv pip install -q --python venv/bin/python -r NablaPO/requirements-lock.txt
uv pip install -q --python venv/bin/python --no-deps -e NablaPO -e repro/bptt
venv/bin/python repro/bptt/tools/make_ppo_env.py NablaPO/baselines/ppo.py NablaPO/baselines/ppo_env.py
source repro/bptt/lyra/env.sh
python -c "import jax, mujoco, nablapo, nablaengine, handplay; from nablapo.tasks import registry; print('SETUP_OK', jax.__version__, mujoco.__version__, nablapo.__version__, 'handplay' in registry.names())"
