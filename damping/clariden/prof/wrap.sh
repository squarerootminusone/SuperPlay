#!/bin/bash
# Stands in for nsys in timing/nabla_runs.sh's nsys mode (NSYS=this). Per arm, PROFX picks the tool:
#   PROFX=nsys: nsys, with NSYSX (flags joined by +) replacing the launcher's --trace/--sample/--cpuctxsw/--cuda-graph-trace flags
#   PROFX=ncu:  Nsight Compute on the kernels matching NCU_K inside the PROFILE range (NCU_N launches), then kill
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
NCU=/user-environment/env/default/bin/ncu
if [ "${PROFX:-nsys}" = ncu ]; then
  o=; while [ $# -gt 0 ] && [ "$1" != nablapo-train ]; do [ "$1" = -o ] && { o=$2; shift; }; shift; done
  exec $NCU --nvtx --nvtx-include "PROFILE/" -k "regex:$NCU_K" --launch-count ${NCU_N:-3} --kill yes --set full \
    --import-source no -f -o $o "$@"
fi
a=(); for x in "$@"; do
  case $x in --trace=*|--sample=*|--cpuctxsw=*|--cuda-graph-trace=*) [ -n "${NSYSX:-}" ] && continue;; esac; a+=("$x"); done
exec $NSYS "${a[0]}" ${NSYSX//+/ } "${a[@]:1}"
