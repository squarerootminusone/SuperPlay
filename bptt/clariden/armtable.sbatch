#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# tools/armtable.py on the 22.8 policy's recording of the 256 starts (runs/clips/noise01/rec), CPU only.
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; C=$R2/${CODE:?}; REC=${REC:-$R2/runs/clips/noise01/rec}
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
srun --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $C/bptt/clariden/env-m17.sh && cd \$HP_CODE && python tools/armtable.py $REC --procs 200 > $R2/runs/varcheck/armtable.json" < /dev/null 2>&1 | grep -v skybox | tail -20
python3 -c "
import json; d=json.load(open('$R2/runs/varcheck/armtable.json'))
print('arm bodies', d['arm_bodies'], 'table geoms', d['table_geoms'], 'steps', d['steps'])
for k in ('zero_goal_20s','zero_goal_whole'):
    s=d[k]; print(k, {x:s[x] for x in s if x!='rows'})
    for r in s['rows']: print('  ', r)
print('goal_20s', d['goal_20s'])"
echo "ARMTABLE_DONE $(date +%T)"
