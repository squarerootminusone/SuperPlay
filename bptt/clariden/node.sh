#!/bin/bash
# node.sh <script under clariden/> [args]: run a script of this folder inside the uenv, with the environment set.
C=${HP_CODE:-/iopsstor/scratch/cscs/paulmist/p2p-adapt-20261212/repro/bptt}
export HP_CODE=$C
s=$1; shift
exec uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- \
  bash -c "source $C/clariden/env.sh && cd $C && bash clariden/$s $*"
