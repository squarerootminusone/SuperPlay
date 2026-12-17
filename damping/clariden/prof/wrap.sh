#!/bin/bash
# Stands in for nsys in timing/nabla_runs.sh's nsys mode (NSYS=this). Per arm, PROFX picks the tool:
#   PROFX=nsys: nsys, with NSYSX (flags joined by +) replacing the launcher's --trace/--sample/--cpuctxsw/--cuda-graph-trace flags
#   PROFX=ncu:  Nsight Compute on NCU_N launches of the kernels matching NCU_K after skipping NCU_S of them, then kill.
#               (Filtering on the PROFILE NVTX range matched no kernels on 17 Dec, so this skips by count.)
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
NCU=/user-environment/env/default/bin/ncu
if [ "${PROFX:-nsys}" = ncu ]; then
  o=; while [ $# -gt 0 ] && [ "$1" != nablapo-train ]; do [ "$1" = -o ] && { o=$2; shift; }; shift; done
  exec $NCU -k "regex:$NCU_K" --launch-skip ${NCU_S:-0} --launch-count ${NCU_N:-2} --kill yes --set full \
    --import-source no -f -o $o "$@"
fi
a=(); for x in "$@"; do
  case $x in --trace=*|--sample=*|--cpuctxsw=*|--cuda-graph-trace=*) [ -n "${NSYSX:-}" ] && continue;; esac; a+=("$x"); done
exec $NSYS "${a[0]}" ${NSYSX//+/ } "${a[@]:1}"
