"""Cost of a set of hand shapes (task.hand_shapes, task.hand_proxy) in the G1 scene, on the states a trained policy visits.

  python tools/hand_shapes/bench.py RUN OUT.json --set task.hand_shapes=tight2 [--build_only]

The policy of RUN plays 1,024 training worlds for 6 s; eight sets of those states (1.5 to 6 s) are then stepped by the
engine alone, one control step (3 substeps) each: the forward with its tape, and forward + backward. Also the contacts
and constraint rows per world, by what touches what, and the worlds whose contacts did not fit."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--build_only", action="store_true"); ap.add_argument("--worlds", type=int, default=1024)
ap.add_argument("--name", default="")
a = ap.parse_args()
t0 = time.time()
import _common  # noqa: E402
L = _common.load_run(a.run, eval_mode=False, sets=a.set)
env, actor, act, tk = L["env"], L["actor"], L["act"], L["env"].task
m = tk.original
print("built", a.name, a.set, round(time.time() - t0), "s", flush=True)
if a.build_only:
    sys.exit(0)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from nablaengine.envs.dmc import _pair_bodies  # noqa: E402
from handplay import geom  # noqa: E402
B, STEPS, AT = a.worlds, 300, (75, 107, 139, 171, 203, 235, 267, 299)
S = tk.n_sub * tk.refine


@jax.jit
def play(actor_, key):
    s = env.batch_reset(key, B)

    def body(s_, _):
        o, g = env.policy_obs(s_)
        u = act(actor_, o, g)
        u = u[0] if isinstance(u, tuple) else u
        x = s_.ts
        ap_ = env.applied(u)
        rec = dict(q=x.qpos, v=x.qvel, w=x.warm, c=tk.command(x, tk.targets(x, ap_), ap_), com=tk.com(x))
        return env.batch_step(s_, u), rec
    return jax.lax.scan(body, s, None, length=STEPS)[1]


rec = play(actor, jax.random.PRNGKey(3))
seq = {k: v[jnp.asarray(AT)] for k, v in rec.items()}
z0 = np.asarray(rec["q"][0][:, tk.spec.consts(tk)["L"]["obj_q"] + 2])
del rec
jf, fr, T = tk._ffi, jnp.ones((B,), jnp.float32), len(AT)
rng = np.random.default_rng(5)
seq["gq"] = jnp.asarray(rng.standard_normal((T, B, m.nq), np.float32) * 0.1)
seq["gv"] = jnp.asarray(rng.standard_normal((T, B, m.nv), np.float32) * 0.1)


def fwd(_, s):
    r = jf.forward(s["q"], s["v"], s["w"], s["c"], fr, s["com"], iterations=tk.iterations, substeps=S, tape=True)
    return None, (r[0], r[3])


def both(_, s):
    def f(q, v, u):
        return jf.step(q, v, s["w"], u, fr, s["com"], iterations=tk.iterations, substeps=S)[:2]
    out, vjp = jax.vjp(f, s["q"], s["v"], s["c"])
    return None, (out[0], vjp((s["gq"], s["gv"])))


def table(_, s):
    r = jf.step(s["q"], s["v"], s["w"], s["c"], fr, s["com"], iterations=tk.iterations, substeps=S, contacts=True)
    return None, jf.contact_table(r[3])["pair"]


f1, f2, f3 = (jax.jit(lambda s, g=g: jax.lax.scan(g, None, s)[1]) for g in (fwd, both, table))
q1, inf = jax.block_until_ready(f1(seq))
g = jax.block_until_ready(f2(seq))
inf = np.asarray(inf).reshape(T * B, -1)
pair = np.asarray(f3(seq)).reshape(T * B, -1)
b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
npair = len(b1)
c = tk.spec.consts(tk)
hands = [geom.body_subtree(m, (r,)) for r in tk.spec.hand_roots()]
ob = c["L"]["obj_body"]
kind = []
for x, y in zip(b1, b2):
    hx, hy = [next((i for i, h in enumerate(hands) if b in h), -1) for b in (x, y)]
    o = ob in (x, y)
    kind.append("hand-object" if o and max(hx, hy) >= 0 else "object-other" if o else "within hand" if hx == hy >= 0 else
                "hand-hand" if min(hx, hy) >= 0 else "hand-world" if max(hx, hy) >= 0 and 0 in (x, y) else "hand-body" if max(hx, hy) >= 0 else "other")
kind = np.array(kind + ["none"])
cls = kind[np.where((pair >= 0) & (pair < npair), pair, npair)]
ncon, nefc = inf[:, 1], inf[:, 2]
pc = lambda v: dict(mean=round(float(v.mean()), 2), p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)), max=float(v.max()))
kinds = [k for k in np.unique(kind) if k != "none"]
res = dict(name=a.name, sets=a.set, hand=L["tcfg"].hand, worlds=B, substeps=int(S), npair=npair, pairs={k: int((kind == k).sum()) for k in kinds},
           contacts={k: round(float((cls == k).sum(1).mean()), 3) for k in kinds}, ngeom=int(m.ngeom), nbody=int(m.nbody), nv=int(m.nv),
           maxcon=int(jf._STATE["info"]["maxcon"]) if hasattr(jf, "_STATE") else None, ncon=pc(ncon), nefc=pc(nefc), iters=pc(inf[:, 0]),
           over32=round(float((ncon > 32).mean()), 5), over64=round(float((ncon > 64).mean()), 6), flagged=round(float((inf[:, 3] != 0).mean()), 6),
           hold=round(float(((cls == "hand-object").sum(1) >= 2).mean()), 3), finite=bool(np.isfinite(np.asarray(q1)).all() and all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(g))))
for key, f in (("fwd_ms", f1), ("both_ms", f2)):
    ts, t1 = [], time.time()
    while len(ts) < 12 or (time.time() - t1 < 5 and len(ts) < 200):
        t2 = time.perf_counter()
        jax.block_until_ready(f(seq))
        ts.append((time.perf_counter() - t2) / T * 1e3)
    res[key] = round(float(np.median(ts)), 4)
    res[key + "_p10_p90"] = [round(float(np.percentile(ts, q)), 4) for q in (10, 90)]
res["seconds"] = round(time.time() - t0, 1)
Path(a.out).write_text(json.dumps(res) + "\n")
print(json.dumps(res), flush=True)
