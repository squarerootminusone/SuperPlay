# Sourced by every Clariden job. Paths and the container wrapper (CSCS Container Engine).
export P2P_ROOT=${P2P_ROOT:-/iopsstor/scratch/cscs/paulmist/p2p-20261209}
export P2P_UP=$P2P_ROOT/upstream            # kushal2000/play2perfect at the pinned commit
export P2P_SQSH=$P2P_ROOT/img/isaac-lab-2.3.2-arm64.sqsh
export P2P_EDF=$P2P_ROOT/repro/clariden/isaac.toml
export P2P_PYUSER=$P2P_ROOT/pyuser          # extra pip packages (pip install --user)
export P2P_PYFIRST=$P2P_ROOT/pyfirst        # packages that must shadow Isaac Sim's bundled copies
export P2P_HOME=$P2P_ROOT/home              # container HOME (/users is not mounted)
export P2P_UP_COMMIT=f67ef457e0929c3d0a87f597fbdf8ce583b9432b
export P2P_IMAGE='docker://nvcr.io#nvidia/isaac-lab:2.3.2'

# p2p_run <command...>: run a command inside the Isaac Lab image, cwd = upstream repo.
p2p_run() { srun --overlap --ntasks=1 --environment="$P2P_EDF" "$@"; }
P2P_PY=/isaac-sim/python.sh
