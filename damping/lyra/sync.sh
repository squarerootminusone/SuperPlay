#!/bin/bash
# Copy the committed worktree to Lyra into its own directory codes/<commit> and point the link code_now at it, so a
# running job never sees its files change. Refuses uncommitted changes.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first"; exit 1; }
D=/scratch/misterka/p2p-damp-20261216; K="ssh -o BatchMode=yes -i $HOME/.ssh/id_ed25519_scitas misterka@lyra.hpc.epfl.ch"; S=$(git rev-parse --short HEAD)
git archive HEAD bptt timing/nabla_runs.sh damping | $K "mkdir -p $D/codes/$S $D/logs && tar x -C $D/codes/$S && echo $S > $D/codes/$S/COMMIT && ln -sfn $D/codes/$S $D/code_now && cat $D/code_now/COMMIT" 2>/dev/null
