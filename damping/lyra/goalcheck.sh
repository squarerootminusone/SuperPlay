#!/bin/bash
# goalcheck.sh RUN: record RUN's policy under the new goals and test those goals for reach and the table (in a job).
D=/scratch/misterka/p2p-damp-20261216; O=$D/diag/rec3_$1
python tools/record.py rollout $D/runs/$1/$1 $O --episodes 256 --envs 256 --set task.p2p_goal_bank=p2p_reach_v1.npz task.p2p_goal_clear=0.01 task.p2p_rot_tol=15 2>&1 | tail -n 1 | cut -c1-300
export REACH_CPUS=$(nproc); cd ../damping
python reach.py $D/diag/reach_new.json $O && python intable.py $D/diag/reach_new.json $O && python reach2.py $D/diag/reach_new.json $D/diag/reach2_new.json $O
