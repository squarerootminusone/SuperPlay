#!/bin/bash
#SBATCH --account=ab037 --partition=debug --nodes=1 --ntasks-per-node=1 --cpus-per-task=288 --time=00:25:00
#SBATCH --output=/capstor/scratch/cscs/paulmist/p2p-wscale/logs/%x-%j.out
# Equivalence check for multi-GPU data-parallel NablaPO + synced P2P curriculum:
#   1) Direct unit test of env._chain curriculum sync (tol, gema, clk) on 4x256 vs 1x1,024 with asymmetric
#      finished-episode counts across GPUs past the tightening threshold (p2p_cur_goals=3).
#   2) 200-update training comparison of 4x256 vs 1x1,024 total worlds (both num_envs=1024, col=4096, tbatch=16384,
#      task.log_cur=true, seed=0) with DK_ADJ_GEOM_POOL=1.
set -uo pipefail
export ROOT=${ROOT:-/capstor/scratch/cscs/paulmist/p2p-wscale}
R2=$ROOT; C=$R2/${CODE:-code-wscale}; ENVF=$C/bptt/clariden/${ENVSH:-env-agp-cap.sh}
O=$R2/runs/${RUNDIR:-dp_equiv}; mkdir -p $O
UE="uenv --repo ${UENV_REPO:-/capstor/scratch/cscs/paulmist/ne-implicit/.uenv} run pytorch/v2.9.1:v2 --view=default --"
echo "job $SLURM_JOB_ID $(hostname) $(date +%T) code=$(cat $C/COMMIT 2>/dev/null) engine=${AGP_ENGINE:-ne-adjpool}"

# Rebuild NablaPO-dp from clean cap28 base + dp.patch
rm -rf "$R2/NablaPO-dp"
cp -a /capstor/scratch/cscs/paulmist/p2p-cap28/NablaPO-mem "$R2/NablaPO-dp"
(cd "$R2/NablaPO-dp" && patch -p1 < "$C/bptt/nablapo_patches/dp.patch") || { echo "DP_PATCH_FAILED"; exit 1; }

XLA_CBW="--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT --xla_gpu_graph_min_graph_size=1"

# 1. Direct curriculum-sync unit test (1x1024 vs 4x256 inside pmap('dp'))
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  set -euo pipefail
  export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} DK_FP64=0 DK_ADJ_GEOM_POOL=1
  source $ENVF
  export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  cd \$HP_CODE
  python -c '
import numpy as np, jax, jax.numpy as jnp
from nablapo.config import resolve
from handplay.task import HandplayTask

cfg = resolve(\"configs/p2p_tools.toml\", []).config
task = HandplayTask(cfg.task)
env = task.make_task()
sp = env.spec
# Build synthetic step inputs for 1,024 worlds with asymmetric finished episodes:
# GPU 0 worlds (0..255): 64 finished episodes with 8 goals each; GPUs 1..3: 0 finished episodes.
# clk sits at tightening threshold so tol MUST tighten identically on all 4 GPUs!
N = 1024
rng = np.random.default_rng(0)
st = env.reset(jax.random.PRNGKey(0), N)
a0 = dict(st.aux)
goals = np.zeros(N, np.float32); goals[:64] = 8.0
since = np.zeros(N, np.float32); since[:64] = 1000.0   # triggers episode end (> 10s / control_dt)
a0[\"goals\"] = jnp.asarray(goals)
a0[\"since\"] = jnp.asarray(since)
a0[\"tol\"] = jnp.full((N,), 0.02, jnp.float32)
a0[\"gema\"] = jnp.full((N,), 3.5, jnp.float32)
a0[\"clk\"] = jnp.full((N,), 10000.0, jnp.float32)
st = st._replace(aux=a0)
dmax = jnp.full((N,), 0.05, jnp.float32)
rot = jnp.full((N,), 0.5, jnp.float32)
z = jnp.full((N,), 0.1, jnp.float32)
tgt = st.aux[\"tgt\"]
tipc = st.aux[\"tipc\"]
up = jnp.ones((N,), jnp.float32)

# Single-GPU reference on all 1,024 worlds
ref = jax.jit(lambda s, a, dm, r, zz, t, tc, u: sp._chain(env, s, a, dm, r, zz, t, tc, u))(
    st, a0, dmax, rot, z, tgt, tipc, up)

# 4-GPU pmap(\"dp\") on 4x256 shard split
sh = lambda x: jax.tree_util.tree_map(lambda arr: arr.reshape(4, 256, *arr.shape[1:]), x)
out4 = jax.pmap(lambda s, a, dm, r, zz, t, tc, u: sp._chain(env, s, a, dm, r, zz, t, tc, u), axis_name=\"dp\")(
    sh(st), sh(a0), sh(dmax), sh(rot), sh(z), sh(tgt), sh(tipc), sh(up))

for k in (\"tol\", \"gema\", \"clk\"):
    r_val = float(ref[k][0])
    g_vals = [float(out4[k][d, 0]) for d in range(4)]
    spread = max(g_vals) - min(g_vals)
    diff = max(abs(v - r_val) for v in g_vals)
    print(f\"CUR_SYNC {k:5s}: ref_1x1024={r_val:.6f} dp_4x256={[round(v, 6) for v in g_vals]} spread={spread:.2e} diff={diff:.2e}\")
    assert spread == 0.0, f\"desync across GPUs for {k}: {g_vals}\"
    assert diff < 1e-5, f\"4x256 != 1x1024 for {k}: ref={r_val} dp={g_vals}\"
assert float(ref[\"tol\"][0]) < 0.02, f\"expected tol tightening, got {float(ref[\"tol\"][0])}\"
print(\"CUR_SYNC_UNIT_TEST_PASSED\")
'
" < /dev/null
echo "UNIT_TEST_RC=$? $(date +%T)"

# 2. 200-update training equivalence check: 1x1,024 vs 4x256 (both 1,024 total worlds, seed=0)
COMMON="run.updates=200 eval.every=200 run.ckpt_every=1000000 run.log_every=10 learner.window.remat=true task.remat_names=true task.log_cur=true run.seed=0 learner.num_envs=1024 learner.collector.envs=4096 learner.targets.batch=16384"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $UE bash -c "
  export ROOT=$R2 AGP_ENGINE=${AGP_ENGINE:-ne-adjpool} DK_FP64=0 DK_ADJ_GEOM_POOL=1
  source $ENVF
  export PYTHONPATH=$R2/NablaPO-dp/src:\$HP_ENGINE/src:\$HP_CODE
  export XLA_FLAGS='$XLA_CBW'
  cd \$HP_CODE

  for arm in eq_1x1024:0 eq_4x256:0,1,2,3; do
    nm=\${arm%%:*}; devs=\${arm#*:}
    out=$O/\$nm; rm -rf \$out && mkdir -p \$out
    echo \"=== \$nm devs=\$devs start=\$(date +%T) ===\"
    CUDA_VISIBLE_DEVICES=\$devs timeout --kill-after=30 420 \
      nablapo-train configs/p2p_tools.toml --out \$out --set $COMMON \
      > \$out.log 2>&1 < /dev/null
    echo \"\$nm rc=\$? \$(date +%T)\"
    grep -m3 -E 'Traceback|Error|error:' \$out.log | cut -c1-300
  done
" < /dev/null 2>&1 | grep -v skybox

python3 -c "
import json, pathlib
O = pathlib.Path('$O')
for nm in ('eq_1x1024', 'eq_4x256'):
    rows = [json.loads(l) for l in open(O / nm / 'train.jsonl')]
    r50 = next((r for r in rows if r['update'] == 50), rows[-1])
    r200 = rows[-1]
    ev = json.load(open(O / nm / 'eval_p2pchain_2cm.json'))['results'].get('200', {})
    print(f\"{nm:10s} u50: loss={r50['actor_loss']:.2f} closs={r50['critic_loss']:.2f} rew={r50['rew_mean']:.4f} | \"
          f\"u200: loss={r200['actor_loss']:.2f} closs={r200['critic_loss']:.2f} rew={r200['rew_mean']:.4f} \"
          f\"gema={r200.get('rew/gema')} tol={r200.get('rew/p2p_tol')} | eval200 goals={ev.get('goals_per_episode')}\")
"
echo "DP_EQUIV_DONE $(date +%T)"
