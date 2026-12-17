#!/bin/bash
# From the Mac: copy HEAD to Lyra and submit the near curve up to 15, two seeds of 2 h (four.sbatch). Compare with h4_base
# and h4_near at 2 h of training. Submits nothing if a run of that name is queued, running or finished.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
R=/scratch/misterka/p2p-check-20261217; H=$(git rev-parse --short HEAD)
ly() { perl -e 'alarm 120; exec @ARGV' ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$HOME/.ssh/id_ed25519_scitas" misterka@lyra.hpc.epfl.ch "$@"; }
ly "test -d $R/NablaPO && test -f $R/engines/ne-f158abe1c72d/ENGINE_COMMIT"
git archive HEAD bptt timing/nabla_runs.sh | ly "mkdir -p $R/codes/$H && tar x -C $R/codes/$H && echo $H > $R/codes/$H/COMMIT && ln -sfn $R/codes/$H $R/code_four"
for s in 0 1; do
  n=h2_near15_s$s
  if [ -n "$(ly "squeue -h -u \$USER -n $n -o %i; ls -d $R/runs/four/$n 2>/dev/null || true")" ]; then echo "$n exists"; continue; fi
  cbatch --cluster Lyra --desc "2 h training: near curve up to 15, seed $s" --eta 2h12m --dir $R --qos=normal --time=02:50:00 --job-name=$n \
    --export=ALL,SETUP=near15,SEED=$s,MIN=120,PRE=h2 $R/codes/$H/bptt/lyra/four.sbatch 2>&1 | grep "Submitted"
done
