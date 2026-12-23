#!/bin/bash
# Before the cone round trains: the float64 check against MuJoCo C (tools/p2pcheck.py: one control step, contacts,
# gradients) of the P2P scene with elliptic and pyramidal cones at impratio 1 and 3, one per GPU, on ENVF's engine.
# Exit 1 (the job stops before training) if an elliptic check fails where the pyramidal one at the same impratio passes.
set -uo pipefail
O=$RUN/precheck-$SLURM_JOB_ID; mkdir -p $O
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "source $ENVF && export DK_FP64=1 && cd \$HP_CODE
  g=0; for c in elliptic pyramidal; do for i in 1 3; do
    (CUDA_VISIBLE_DEVICES=\$g timeout 1200 python tools/p2pcheck.py $O/\${c}_i\$i.json --cone \$c --impratio \$i --arm --hand sharpa --table p2p --self_pairs env --hand_shapes enclose --cyl 1 --per 4 --steps 30 --invweight per_world_mass --grad 8 --grad_free --mjnative --tolfloor > $O/\${c}_i\$i.log 2>&1; echo \"p2pcheck \$c i\$i rc=\$? \$(date +%T)\") &
    g=\$((g+1)); done; done; wait" < /dev/null 2>&1 | grep -v skybox
python3 - $O <<'PY'
import json, sys, os
O = sys.argv[1]; bad = []
def get(n):
    f = f"{O}/{n}.json"
    return json.load(open(f)) if os.path.exists(f) else None
for i in (1, 3):
    e, p = get(f"elliptic_i{i}"), get(f"pyramidal_i{i}")
    for n, r in (("elliptic", e), ("pyramidal", p)):
        if r is None: print(f"PRECHECK {n} i{i}: no result"); continue
        print(f"PRECHECK {n} i{i}: pass {r['verdict']['pass']} grad {r['verdict'].get('grad')} pos p99 {r['all']['pos'][1]:.2e} m "
              f"hand pos p99 {(r['hand'] or {}).get('pos', [0, 0])[1]:.2e} m")
    if e is None or (not e["verdict"]["pass"] and (p is None or p["verdict"]["pass"])):
        bad.append(i)
print("PRECHECK", "FAIL elliptic at impratio " + str(bad) if bad else "OK")
sys.exit(1 if bad else 0)
PY
