#!/bin/bash
# Copy the committed worktree to Clariden into codes/<commit> and point code_now at it. Refuses uncommitted changes.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first"; exit 1; }
D=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; S=$(git rev-parse --short HEAD)
F="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o BatchMode=yes"
git archive HEAD bptt timing/nabla_runs.sh damping | ssh $F -o ProxyCommand="ssh $F -W %h:%p paulmist@ela.cscs.ch" paulmist@clariden.alps.cscs.ch \
  "mkdir -p $D/codes/$S $D/logs && tar x -C $D/codes/$S && echo $S > $D/codes/$S/COMMIT && ln -sfn $D/codes/$S $D/code_now && cat $D/code_now/COMMIT"
