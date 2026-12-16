#!/bin/bash
# analyze_nsys.sh RUN_DIR: sqlite export and kernel-per-stage breakdown of every nsys report in RUN_DIR
NSYS=/iopsstor/scratch/cscs/paulmist/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
cd "$1" || exit 1
for r in *.nsys-rep; do
  n=${r%.nsys-rep}
  [ -s ${n}_nsys.json ] && continue
  $NSYS export --type sqlite --force-overwrite true -o $n.sqlite $r > /dev/null 2>&1 || { echo "$n export failed"; continue; }
  python3 /iopsstor/scratch/cscs/paulmist/p2p-time-20261213/repro/timing/nsys_breakdown.py $n.sqlite --json ${n}_nsys.json --top 8 > ${n}_nsys.txt 2>&1 && echo "$n ok" || echo "$n breakdown failed"
done
