#!/bin/bash
# Copy the toy results from Lyra.
cd "$(dirname "$0")"; mkdir -p results/toy2
ssh -o BatchMode=yes -i $HOME/.ssh/id_ed25519_scitas misterka@lyra.hpc.epfl.ch 'tar cz -C /scratch/misterka/p2p-damp-20261216/toy2 .' 2>/dev/null | tar xz -C results/toy2
