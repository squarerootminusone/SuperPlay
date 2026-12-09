#!/bin/bash
#SBATCH --job-name=p2p-setup
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-20261209/logs/%x-%j.out
# Import the arm64 Isaac Lab image, install the extra packages, fetch the released
# checkpoints, then try to boot Isaac Sim. STAGES picks the steps (default: all).
set -uo pipefail
source "${P2P_REPRO_DIR:-/iopsstor/scratch/cscs/paulmist/p2p-20261209/repro}/clariden/env.sh"
STAGES=${STAGES:-image probe pip ckpt eval train play}; STAGES=${STAGES//:/ }   # e.g. STAGES=train:play
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$P2P_ROOT"/{img,pyuser,hf,runs,logs,home}
echo "job $SLURM_JOB_ID node $(hostname) start $(date -u +%FT%TZ) stages: $STAGES"
echo "page size $(getconf PAGESIZE) kernel $(uname -r)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
# cockpit reporter (host side; one per node via the lock)
( cd "$HOME/.cockpit" 2>/dev/null && setsid nohup flock -n agent.lock python3 agent.py >> "agent-$SLURM_JOB_ID.log" 2>&1 </dev/null & )

if has image && [ ! -s "$P2P_SQSH" ]; then
  lfs setstripe -E 4M -c 1 -E 64M -c 4 -E -1 -c -1 -S 4M "$P2P_ROOT/img" 2>/dev/null || true
  echo "== importing $P2P_IMAGE"; t0=$SECONDS
  enroot import -x mount -o "$P2P_SQSH" "$P2P_IMAGE" || { echo "IMPORT_FAILED"; exit 1; }
  echo "import took $((SECONDS-t0)) s"
fi
ls -la "$P2P_SQSH" || exit 1

if has probe; then
  echo "== probe"
  p2p_run bash -c '
    echo "arch $(uname -m) page $(getconf PAGESIZE) home $HOME pwd $(pwd)"
    head -2 /etc/os-release; ldd --version | head -1
    nvidia-smi -L
    ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>&1
    ls /usr/lib/aarch64-linux-gnu | grep -E "nvidia|vulkan|EGL" | head -30
    ls /isaac-sim | head -40
    df -h / /tmp /dev/shm 2>&1 | tail -3
    /isaac-sim/python.sh -c "import sys, torch; print(sys.version); print(\"torch\", torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0)); x=torch.randn(4096,4096,device=\"cuda\"); print(\"matmul\", float((x@x).abs().mean()))"
  ' || echo "PROBE_FAILED rc=$?"
fi

if has pip; then
  echo "== pip"
  p2p_run $P2P_PY -m pip install --user --no-warn-script-location \
    omegaconf "hydra-core>=1.2" "gym==0.23.1" scipy yourdfpy trimesh viser requests tqdm tyro \
    huggingface_hub "imageio[ffmpeg]" termcolor jinja2 tensorboardx setproctitle psutil \
    "typing_extensions>=4.13" 2>&1 | tail -15 || { echo "PIP_FAILED"; exit 1; }
  # tyro needs typing_extensions >= 4.13; Isaac Sim bundles an older one that comes before the user site
  p2p_run $P2P_PY -m pip install -q --upgrade --target "$P2P_PYFIRST" "typing_extensions>=4.13"
  p2p_run $P2P_PY -c 'import rl_games, gym, numpy, omegaconf; assert "/upstream/rl_games/" in rl_games.__file__, rl_games.__file__; print("rl_games", rl_games.__file__, "gym", gym.__version__, "numpy", numpy.__version__)' || { echo "IMPORT_CHECK_FAILED"; exit 1; }
fi

if has ckpt && [ ! -s "$P2P_UP/pretrained_policy/model.pth" ]; then
  echo "== checkpoints"
  p2p_run $P2P_PY download_checkpoints.py || { echo "CKPT_FAILED"; exit 1; }
fi
ls -la "$P2P_UP"/pretrained_policy "$P2P_UP"/pretrained_assembly/* 2>&1 | head -30

if has boot; then
  echo "== boot: bare SimulationApp, headless ($(date -u +%T))"; t0=$SECONDS
  p2p_run timeout -s KILL 900 $P2P_PY -u -c '
import os, time
t=time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
print("BOOT_OK %.0f s" % (time.time()-t), flush=True)
os._exit(0)
' > "$P2P_ROOT/logs/boot-$SLURM_JOB_ID.log" 2>&1
  echo "boot rc=$? in $((SECONDS-t0)) s"; grep -E "BOOT_OK|rror|Fatal|rash|Vulkan|GPU Foundation|page" "$P2P_ROOT/logs/boot-$SLURM_JOB_ID.log" | head -40
  tail -5 "$P2P_ROOT/logs/boot-$SLURM_JOB_ID.log"
fi

if has eval; then
  echo "== eval: tight_insertion, 256 envs, 400 steps ($(date -u +%T))"; t0=$SECONDS
  p2p_run timeout -s KILL 1200 $P2P_PY -u evaluation/eval_offline.py --problem tight_insertion \
    --checkpoint-path "$P2P_UP/pretrained_assembly/tight_insertion/model.pth" --num-envs 256 --steps 400 \
    > "$P2P_ROOT/logs/evalsmoke-$SLURM_JOB_ID.log" 2>&1
  echo "eval rc=$? in $((SECONDS-t0)) s"; grep -E "RESULT_JSON|Traceback|Error|rash" "$P2P_ROOT/logs/evalsmoke-$SLURM_JOB_ID.log" | head -20
  tail -8 "$P2P_ROOT/logs/evalsmoke-$SLURM_JOB_ID.log"
fi

if has train; then
  N=${NUM_ENVS:-12288}; E=${MAX_EPOCHS:-20}; OUT=$P2P_ROOT/runs/smoke_ft
  echo "== train: finetune tight_insertion, $N envs, $E epochs ($(date -u +%T))"; t0=$SECONDS
  ( while sleep 60; do echo "MEM $(date -u +%T) gpu0 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) MiB host $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB avail"; done ) &
  mon=$!
  CUDA_VISIBLE_DEVICES=0 p2p_run timeout -s KILL 2400 $P2P_PY -u isaacsimenvs/train.py \
    --task Isaacsimenvs-PreciseAssembly-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    --checkpoint "$P2P_UP/pretrained_policy/model.pth" --checkpoint_load_mode weights \
    env.scene.num_envs=$N env.precise_assembly.problem=tight_insertion agent.params.seed=42 \
    agent.params.config.max_epochs=$E agent.params.config.expl_coef_block_size=$((N / 6)) hydra.run.dir="$OUT/hydra_$SLURM_JOB_ID" \
    > "$P2P_ROOT/logs/trainsmoke-$SLURM_JOB_ID.log" 2>&1
  echo "train rc=$? in $((SECONDS-t0)) s"; kill $mon 2>/dev/null
  grep -E "fps|Traceback|Error|rash|epoch" "$P2P_ROOT/logs/trainsmoke-$SLURM_JOB_ID.log" | tail -30
fi
if has play; then
  N=${PLAY_ENVS:-24576}; E=${PLAY_EPOCHS:-30}; OUT=$P2P_ROOT/runs/smoke_play
  echo "== play: pretraining from scratch, $N envs, $E epochs ($(date -u +%T))"; t0=$SECONDS
  ( while sleep 60; do echo "MEM $(date -u +%T) gpu0 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) MiB host $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB avail"; done ) &
  mon=$!
  CUDA_VISIBLE_DEVICES=0 p2p_run timeout -s KILL 2700 $P2P_PY -u isaacsimenvs/train.py \
    --task Isaacsimenvs-Play-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    env.scene.num_envs=$N agent.params.seed=42 agent.params.config.max_epochs=$E \
    agent.params.config.expl_coef_block_size=$((N / 6)) hydra.run.dir="$OUT/hydra_$SLURM_JOB_ID" \
    > "$P2P_ROOT/logs/playsmoke-$SLURM_JOB_ID.log" 2>&1
  echo "play rc=$? in $((SECONDS-t0)) s"; kill $mon 2>/dev/null
  grep -E "fps|Traceback|Error|rash|Time taken" "$P2P_ROOT/logs/playsmoke-$SLURM_JOB_ID.log" | tail -40
fi
echo "SETUP_DONE $(date -u +%FT%TZ)"
