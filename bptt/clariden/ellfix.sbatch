#!/bin/bash
#SBATCH --account=ab037 --nodes=1 --ntasks-per-node=1 --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214/logs/%x-%j.out
# The elliptic fix (NablaEngine feat/elliptic-cypool, env-ellfix.sh) on P2P before it merges:
#   GPU 0, 1: tools/bitcheck.py, elliptic impratio 3, with the cooperative contact adjoint and cy_pool (P2P's default
#             switches) and without (DK_FOREST_CONTACT_COOP=0, which built before the fix), then their comparison;
#   GPU 2:    bitcheck of the default (pyramidal) against m25's (runs/kinkfix6/precheck-4246423/m25.npz);
#   GPU 3:    tools/p2pcheck.py elliptic impratio 3 with the default switches, against conecheck's run without
#             the cooperative adjoint (the same states: gradient norms and errors per world);
#   CPUs:     scripts/source_check.py main feat/elliptic-cypool (every build case the change could touch).
set -uo pipefail
R2=/iopsstor/scratch/cscs/paulmist/p2p-obj-20261214; CODE=$R2/${CODE:?}; ENVF=$CODE/bptt/clariden/env-ellfix.sh
O=$R2/runs/ellfix/$SLURM_JOB_ID; mkdir -p $O
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $CODE/COMMIT) engine=$(head -1 $R2/engines/ne-1209e45/ENGINE_COMMIT)"
ELL="--set task.cone=elliptic task.impratio=3"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && cd \$HP_CODE
  (CUDA_VISIBLE_DEVICES=0 DK_FP64=0 python tools/bitcheck.py configs/p2p_tools.toml --out $O/ell_coop.npz $ELL > $O/ell_coop.log 2>&1; echo \"bitcheck ell_coop rc=\$? \$(date +%T)\") &
  (CUDA_VISIBLE_DEVICES=1 DK_FP64=0 DK_FOREST_CONTACT_COOP=0 python tools/bitcheck.py configs/p2p_tools.toml --out $O/ell_nocoop.npz $ELL > $O/ell_nocoop.log 2>&1; echo \"bitcheck ell_nocoop rc=\$? \$(date +%T)\") &
  (CUDA_VISIBLE_DEVICES=2 DK_FP64=0 python tools/bitcheck.py configs/p2p_tools.toml --out $O/pyr.npz > $O/pyr.log 2>&1; echo \"bitcheck pyr rc=\$? \$(date +%T)\") &
  (CUDA_VISIBLE_DEVICES=3 DK_FP64=1 timeout 1200 python tools/p2pcheck.py $O/p2p_ell_i3.json --cone elliptic --impratio 3 --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --cyl 1 --per 4 --steps 30 --invweight per_world_mass --grad 8 --grad_free --mjnative --tolfloor > $O/p2p_ell_i3.log 2>&1; echo \"p2pcheck ell_i3 rc=\$? \$(date +%T)\") &
  (rm -rf $O/srcrepo && git clone -q /iopsstor/scratch/cscs/paulmist/NablaEngine.git $O/srcrepo && cd $O/srcrepo && git fetch -q origin feat/elliptic-cypool && timeout 1500 python scripts/source_check.py origin/main origin/feat/elliptic-cypool --jobs 200 --repo $O/srcrepo --work $O/srcwork > $O/source_check.log 2>&1; echo \"source_check rc=\$? \$(date +%T)\") &
  wait
  echo '== ell coop vs nocoop'; python tools/bitcheck.py --compare $O/ell_coop.npz $O/ell_nocoop.npz; echo \"ELLFIX ell_coop_vs_nocoop rc=\$?\"
  echo '== pyramidal fix vs m25'; python tools/bitcheck.py --compare $R2/runs/kinkfix6/precheck-4246423/m25.npz $O/pyr.npz; echo \"ELLFIX pyr_vs_m25 rc=\$?\"" < /dev/null 2>&1 | grep -v skybox
echo '== source_check'; tail -6 $O/source_check.log
python3 - $O/p2p_ell_i3.json $R2/runs/conecheck/p2pcheck-4246646/elliptic_i3.json <<'PY'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
print("ELLFIX p2pcheck coop: pass", a["verdict"]["pass"], "grad", a["verdict"].get("grad"), "pos p99 %.2e" % a["all"]["pos"][1],
      "| nocoop: grad", b["verdict"].get("grad"), "pos p99 %.2e" % b["all"]["pos"][1])
ra, rb = a["grad"]["rows"], b["grad"]["rows"]
d = [abs(x["gnorm"] - y["gnorm"]) / max(abs(y["gnorm"]), 1e-30) for x, y in zip(ra, rb)]
e = [abs(p - q) for x, y in zip(ra, rb) for p, q in zip(x["rel_err"], y["rel_err"])]
print("ELLFIX gradient norms coop vs nocoop: worlds %d, max relative difference %.2e; rel_err max difference %.2e" % (len(d), max(d), max(e)))
PY
echo "ELLFIX_DONE $(date +%T)"
