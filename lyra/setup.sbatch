#!/bin/bash
#SBATCH --job-name=p2p-setup
#SBATCH --account=vilab
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=00:45:00
# Builds the environment once: Isaac Lab image -> SIF, extra pip packages, released
# checkpoints, then an import check on the GPU.
set -euo pipefail
source "${P2P_REPRO_DIR:-/scratch/misterka/p2p-20261209/repro}/lyra/env.sh"
mkdir -p "$P2P_ROOT"/{img,pyuser,hf,runs,logs}
echo "node $(hostname)  $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
df -h /tmp | tail -1
curl -sS -m 20 -o /dev/null -w "nvcr.io http %{http_code}\n" https://nvcr.io/v2/ || { echo "NO INTERNET on compute node"; exit 3; }

if [ ! -s "$P2P_SIF" ]; then
  W=/tmp/p2p-build-$SLURM_JOB_ID; mkdir -p "$W"/{cache,tmp}
  export APPTAINER_CACHEDIR=$W/cache APPTAINER_TMPDIR=$W/tmp
  t0=$SECONDS
  apptainer pull "$W/isaac-lab.sif" docker://nvcr.io/nvidia/isaac-lab:2.3.2
  cp "$W/isaac-lab.sif" "$P2P_SIF.part" && mv "$P2P_SIF.part" "$P2P_SIF"
  rm -rf "$W"; echo "image built in $((SECONDS-t0)) s: $(du -h "$P2P_SIF" | cut -f1)"
fi

p2p_run $P2P_PY -m pip install --user --no-warn-script-location \
  omegaconf "hydra-core>=1.2" "gym==0.23.1" scipy yourdfpy trimesh viser requests tqdm tyro \
  huggingface_hub "imageio[ffmpeg]" termcolor jinja2 tensorboardx setproctitle psutil \
  "typing_extensions>=4.13"

# tyro needs typing_extensions >= 4.13; Isaac Sim bundles an older one that comes before the user site
p2p_run $P2P_PY -m pip install -q --upgrade --target "$P2P_PYFIRST" "typing_extensions>=4.13"
[ -s "$P2P_UP/pretrained_policy/model.pth" ] || p2p_run $P2P_PY download_checkpoints.py

p2p_run $P2P_PY - <<'PY'
import torch, numpy, rl_games, gym, typing_extensions, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0), "numpy", numpy.__version__, "gym", gym.__version__)
print("rl_games", rl_games.__file__)
assert "/upstream/rl_games/" in rl_games.__file__, "vendored rl_games is not first on the path"
x = torch.randn(4096, 4096, device="cuda"); print("matmul ok", float((x @ x).mean()))
PY
ls -la "$P2P_UP"/pretrained_policy "$P2P_UP"/pretrained_assembly/*/model.pth
echo SETUP_OK
