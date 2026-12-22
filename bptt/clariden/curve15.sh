#!/bin/bash
# From the Mac, with a valid CSCS certificate: build NablaEngine m15 on Clariden if it is missing, copy HEAD to code-r8, submit
# tencheck.sbatch (debug) and behind it the four 2 h runs of curve15.txt. Do not run it if lyra/curve15.sh has submitted.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; H=$(git rev-parse --short HEAD); E=f158abe1c72d563397c8962fe5b1ba5fa4efa325
F="-i $HOME/.ssh/id_ed25519_cscs -o CertificateFile=$HOME/.ssh/id_ed25519_cscs-cert.pub -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20"
cl() { perl -e 'alarm 240; exec @ARGV' ssh $F -o "ProxyCommand=ssh $F -W %h:%p paulmist@ela.cscs.ch" paulmist@clariden.alps.cscs.ch "$@"; }
cl "export NABLAENGINE_MIRROR=/iopsstor/scratch/cscs/paulmist/NablaEngine.git; git --git-dir=\$NABLAENGINE_MIRROR cat-file -e $E || { echo 'mirror lacks m15: run NablaEngine/tools/push_mirrors.sh'; exit 1; }
[ -f $R2/engines/ne-f158abe1c72d/ENGINE_COMMIT ] || bash <(git --git-dir=\$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $E $R2/engines/ne-f158abe1c72d"
git archive HEAD bptt timing/nabla_runs.sh | cl "[ ! -e $R2/code-r8 ] && mkdir $R2/code-r8 && tar x -C $R2/code-r8 && echo $H > $R2/code-r8/COMMIT"
J=$(cbatch --cluster CSCS --desc "Check before the 2 h curve runs" --eta 15m --dir $R2 --partition=debug --time=00:30:00 --job-name=o-tencheck \
  --export=ALL,CODE=code-r8 $R2/code-r8/bptt/clariden/tencheck.sbatch 2>&1 | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p'); echo "check $J"; [ -n "$J" ]
cbatch --cluster CSCS --desc "2 h: near curve up to 15 against the default, two seeds each" --eta 2h25m --dir $R2 --partition=normal --time=03:15:00 \
  --dependency=afterok:$J --job-name=o-curve15 --export="ALL,CODE=code-r8,ENVF=code-r8/bptt/clariden/env-m15.sh,CONFIG=configs/p2p_tools.toml,TASKO= ,ARMS_FILE=$R2/code-r8/bptt/clariden/curve15.txt" \
  $R2/code-r8/bptt/clariden/absabl.sbatch 2>&1 | grep Submitted
