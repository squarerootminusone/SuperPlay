#!/bin/bash
# One-time setup on a Clariden login node (network, no GPU): pinned checkouts, a Python 3.12 venv, the packages.
set -euo pipefail
D=/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212
UV=/iopsstor/scratch/cscs/paulmist/sg/uv/uv
export UV_CACHE_DIR=$D/cache/uv UV_PYTHON_INSTALL_DIR=$D/py
mkdir -p $D/cache/dk $D/cache/jax $D/runs $D/logs
cd $D
[ -d NablaPO ] || git clone -q https://github.com/sailab-ai/NablaPO.git
git -C NablaPO checkout -q e5ff5c1
[ -d NablaEngine ] || git clone -q https://github.com/sailab-ai/NablaEngine.git
git -C NablaEngine checkout -q e1ec350
if [ ! -f NablaEngine/.patched ]; then
  for f in repro/bptt/engine_patches/*.patch; do { git -C NablaEngine apply --check "$D/$f" && git -C NablaEngine apply "$D/$f" && echo "applied $(basename $f)"; } || { echo "PATCH_FAILED $f"; exit 1; }; done
  git -C NablaEngine diff | sha1sum | cut -c1-8 > NablaEngine/.patched
fi
echo "engine e1ec350+$(cat NablaEngine/.patched)"
[ -x venv/bin/python ] || $UV venv -q --python 3.12 venv
$UV pip install -q --python venv/bin/python -r NablaPO/requirements-lock.txt
$UV pip install -q --python venv/bin/python --no-deps -e NablaPO -e repro/bptt
export PATH=$D/venv/bin:$PATH PYTHONPATH=$D/NablaEngine/src PYTHONNOUSERSITE=1
python -c "import jax, mujoco, nablapo, nablaengine, handplay; from nablapo.tasks import registry; print('SETUP_OK', jax.__version__, mujoco.__version__, nablapo.__version__, 'handplay' in registry.names())"
