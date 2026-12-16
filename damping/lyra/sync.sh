#!/bin/bash
# Copy the committed worktree to Lyra (code/) with its commit. Refuses uncommitted changes.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first"; exit 1; }
D=/scratch/misterka/p2p-damp-20261216; H=misterka@lyra.hpc.epfl.ch; K="ssh -o BatchMode=yes -i $HOME/.ssh/id_ed25519_scitas"
git archive HEAD bptt timing/nabla_runs.sh damping | $K $H "mkdir -p $D/code $D/logs && tar x -C $D/code && echo $(git rev-parse --short HEAD) > $D/code/COMMIT && cat $D/code/COMMIT" 2>/dev/null
