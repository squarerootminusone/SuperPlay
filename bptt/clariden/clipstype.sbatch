#!/bin/bash
#SBATCH --account=ab037
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217/logs/%x-%j.out
# Per-type clips and the released policy's drop and force stats, with the PR's repaired goals (p2p-pr-20261216, as the
# bench page's Isaac Lab clips):
#   GPU 0  tools/isaacdrops.py, 1,200 envs (one per tool), 20 s                          -> runs/isaac_drops
#   GPU 1  tools/p2pclips.py --mode first --per-type 4: the first 4 envs of each tool type of 256, with PhysX contacts,
#          then the replay export (bptt/tools/p2prender.py --replay)                    -> runs/isaac_type
#   ours   the first 4 starts of each type of the 10 h policies' 256-start recordings (runs/h10_clips/{def,noisy}/rec),
#          exported for the replay viewer                                                -> runs/h10_clips/{def,noisy}/type
# CODE: the code copy (R3/codes/<commit> of main). PARTS: any of drops, clips, ours (default all three).
set -uo pipefail
R3=/iopsstor/scratch/cscs/paulmist/p2p-damp-20261217; C=${CODE:?}; R=/iopsstor/scratch/cscs/paulmist/p2p-pr-20261216
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; EDF=$R3/isaac_pr_edf.toml   # $R/env.toml with R3 mounted
OD=$R3/runs/isaac_drops; OT=$R3/runs/isaac_type; mkdir -p $OD $OT
PARTS=${PARTS:-drops clips ours}; has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT)"
has drops && srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none --environment=$EDF \
  env CUDA_VISIBLE_DEVICES=0 timeout -s KILL 2700 /isaac-sim/python.sh -u $C/tools/isaacdrops.py \
  --out $OD --num-envs 1200 --seconds 20 --assets-per-type 200 --checkpoint $R/upstream/pretrained_policy/model.pth \
  > $OD/run.log 2>&1 < /dev/null &
has clips && ( srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none --environment=$EDF \
    env CUDA_VISIBLE_DEVICES=1 timeout -s KILL 2400 /isaac-sim/python.sh -u $C/tools/p2pclips.py \
    --out $OT --mode first --tol 0.02 --seconds 20 --assets-per-type 100 --checkpoint $R/upstream/pretrained_policy/model.pth \
    --num-envs 256 --steps 1300 --clips 24 --contacts 1 --per-type 4 > $OT/clips.log 2>&1 < /dev/null
  echo "ISAAC_CLIPS rc=$? $(grep -a '^PER_TYPE\|^EPISODES\|^ALL_DONE' $OT/clips.log | cut -c1-400)"
  srun --overlap --ntasks=1 --cpu-bind=none $UE bash -c "
    source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=1 && cd \$HP_CODE &&
    python tools/p2prender.py $OT $R2/runs/both10h/tools_10h_s0 $OT --replay $OT/replay --no-video" > $OT/render.log 2>&1 < /dev/null
  echo "RENDER rc=$? $(grep -a 'P2P_RENDER_OK' $OT/render.log | tail -1)" ) &
has ours && srun --overlap --ntasks=1 --cpus-per-task=72 --cpu-bind=none $UE bash -c "
  source $C/bptt/clariden/env-m17.sh && export DK_FP64=0 CUDA_VISIBLE_DEVICES=2 && cd \$HP_CODE &&
  for n in def noisy; do python - $R3/runs/h10_clips/\$n/rec $R3/runs/h10_clips/\$n/type <<'P' && python tools/record.py export $R3/runs/h10_clips/\$n/type | tail -1; done
import json, shutil, sys
from pathlib import Path
import numpy as np
rec, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
m = json.loads((rec / 'record.json').read_text()); kinds = [e['kind'] for e in m['episodes']]
T = ('hammer', 'screwdriver', 'marker', 'spatula', 'eraser', 'brush')
pick = sorted(sum([[i for i, k in enumerate(kinds) if k == t][:4] for t in T], []))
z = np.load(rec / 'record.npz')
np.savez_compressed(out / 'record.npz', **{k: (z[k][pick] if k in ('kpts_e', 'env') else z[k] if k == 'kpts' else z[k][:, pick]) for k in z.files})
eps = []
for j, i in enumerate(pick):
    eps.append(dict(m['episodes'][i], k=j)); shutil.copy(rec / f'model_e{i}.mjb', out / f'model_e{j}.mjb')
m['episodes'] = eps; (out / 'record.json').write_text(json.dumps(m))
for f in ('model.mjb', 'model_vis.mjb'): shutil.copy(rec / f, out / f)
print('PICK', pick)
P
" > $R3/runs/h10_clips/type.log 2>&1 < /dev/null &
wait
echo "== ours"; grep -a 'PICK\|EXPORT_OK\|Traceback' $R3/runs/h10_clips/type.log | cut -c1-300
echo "== isaac drops"; grep -a -e '^READY' -e '^HAND_LINKS' -e '^ISAACDROPS' -e '^ALL_DONE' $OD/run.log | cut -c1-1500
for f in $OD/run.log $OT/clips.log $OT/render.log; do grep -a -A12 Traceback $f | head -25 | cut -c1-250; done
echo "CLIPSTYPE_DONE $(date +%T)"
