# Sourced by every job. Paths on Lyra and the container wrapper.
export P2P_ROOT=${P2P_ROOT:-/scratch/misterka/p2p-20261209}
export P2P_UP=$P2P_ROOT/upstream            # kushal2000/play2perfect at the pinned commit
export P2P_SIF=$P2P_ROOT/img/isaac-lab-2.3.2.sif
export P2P_PYUSER=$P2P_ROOT/pyuser          # extra pip packages (pip install --user)
export P2P_PYFIRST=$P2P_ROOT/pyfirst        # packages that must shadow Isaac Sim's bundled copies
export P2P_UP_COMMIT=f67ef457e0929c3d0a87f597fbdf8ce583b9432b

# Kit writes caches, logs and config next to the app and under $HOME. The image is
# read-only, so each job gets its own writable copies on the node-local disk.
p2p_scratch() {
  local base=${SLURM_TMPDIR:-/tmp}/p2p-${SLURM_JOB_ID:-$$}
  mkdir -p "$base"/{home,kit_cache,kit_data,kit_logs} && echo "$base"
}

# p2p_run <command...>: run a command inside the Isaac Lab image, cwd = upstream repo.
p2p_run() {
  local t; t=$(p2p_scratch)
  apptainer exec --nv --cleanenv --writable-tmpfs \
    --home "$t/home" \
    -B "$P2P_ROOT" \
    -B "$t/kit_cache:/isaac-sim/kit/cache" \
    -B "$t/kit_data:/isaac-sim/kit/data" \
    -B "$t/kit_logs:/isaac-sim/kit/logs" \
    --env OMNI_KIT_ACCEPT_EULA=YES,ACCEPT_EULA=Y,PRIVACY_CONSENT=N \
    --env PYTHONUSERBASE="$P2P_PYUSER" \
    --env PYTHONPATH="$P2P_PYFIRST:$P2P_UP/rl_games:$P2P_UP" \
    --env HF_HOME="$P2P_ROOT/hf" \
    --env WANDB_MODE=disabled \
    --pwd "$P2P_UP" \
    "$P2P_SIF" "$@"
}
# The image's interpreter (Isaac Sim's bundled Python 3.11 with Isaac Lab installed).
P2P_PY=/isaac-sim/python.sh
