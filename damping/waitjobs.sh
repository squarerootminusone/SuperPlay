#!/bin/bash
# waitjobs.sh ID...: return when none of these Lyra jobs is queued or running any more.
K="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -i $HOME/.ssh/id_ed25519_scitas misterka@lyra.hpc.epfl.ch"
P=$(echo "$*" | tr ' ' '|')
while :; do
  q=$($K 'squeue -u misterka -h -o "%i"; echo LISTED' 2>/dev/null </dev/null)
  if grep -q LISTED <<<"$q" && ! grep -qxE "$P" <<<"$q"; then break; fi
  sleep 60
done
echo "done: $*"
