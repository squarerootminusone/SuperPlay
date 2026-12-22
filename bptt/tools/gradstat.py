"""How the gradient through the simulator is distributed over environments, and how that changes with the number
of steps it is carried back: the question is whether a few environments blow up.

  python tools/gradstat.py RUN OUT [--envs 1024] [--horizon 64] [--starts 0 20 100] [--updates 50 -1]

For a checkpoint of RUN, the policy (with the training's action noise) is rolled out to step t0 of the episode, then
for a further H steps with a perturbation d_t added to every action. For each look-ahead K the return of the first K
steps, J_K = sum_{k<K} gamma^k r_k, is differentiated with respect to d (the policy stays in the loop, as in the
learner; no critic term). norms[K][t, env] = ||dJ_K / dd_t||: row 0 is the sensitivity of K steps of return to the
action at the window's first step. Written to OUT/gradstat_u<update>_t<t0>.npz; a summary line per file is printed.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
PCT = (5, 25, 50, 75, 90, 99, 99.9, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--starts", type=int, nargs="+", default=[0, 20, 100])
    ap.add_argument("--updates", type=int, nargs="+", default=[50, -1], help="checkpoints (nearest saved; -1: last)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--set", nargs="*", default=[], help="task options to change, task.x=y")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        cur = getattr(tcfg, k[5:])
        tcfg = dataclasses.replace(tcfg, **{k[5:]: type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    tk, n, H = env.task, a.envs, a.horizon
    gamma, noise = float(cfg.learner.gamma), float(cfg.learner.window.act_noise)
    ks = [k for k in KS if k <= H]

    def policy(actor, s, key):
        o, g = env.policy_obs(s)
        u = act(actor, o, g)
        return u + noise * jax.random.normal(key, u.shape)

    def advance(actor, s, key, steps):
        def body(s, k):
            return env.batch_step(s, policy(actor, s, k)), None
        return jax.lax.scan(body, s, jax.random.split(key, steps))[0]

    def ret(d, w, actor, s, key):
        def body(c, xs):
            s, disc = c
            k, dt = xs
            u = policy(actor, s, k) + dt
            s2 = env.batch_step(s, u)
            r, _ = env.reward(s, s2, u)
            return (s2, disc * gamma), disc * r
        _, R = jax.lax.scan(body, (s, jnp.float32(1.0)), (jax.random.split(key, H), d))
        return (w[:, None] * R).sum(), R

    gfn = jax.jit(jax.grad(ret, has_aux=True))
    adv = {t: jax.jit(lambda actor, s, key, t=t: advance(actor, s, key, t)) for t in a.starts if t > 0}
    key = jax.random.PRNGKey(a.seed)
    for want in a.updates:
        u = max(cks) if want < 0 else min(cks, key=lambda x: abs(x - want))
        arrays, _ = checkpoint.read(cks[u])
        actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
        s0 = env.batch_reset(jax.random.fold_in(key, 1), n)
        for t0 in a.starts:
            s = s0 if t0 == 0 else adv[t0](actor, s0, jax.random.fold_in(key, 2))
            d = jnp.zeros((H, n, tk.nu), jnp.float32)
            norms, nonfin, R = [], [], None
            for K in ks:
                w = (jnp.arange(H) < K).astype(jnp.float32)
                g, R = gfn(d, w, actor, s, jax.random.fold_in(key, 4))
                g = np.asarray(g)
                nonfin.append(int((~np.isfinite(g)).any(-1).sum()))
                norms.append(np.sqrt(np.nansum(np.where(np.isfinite(g), g, 0.0) ** 2, -1)).astype(np.float32))
            norms = np.stack(norms)                    # (K, H, n)
            np.savez_compressed(out / f"gradstat_u{u}_t{t0}.npz", norms=norms, ks=np.array(ks), nonfinite=np.array(nonfin),
                                rewards=np.asarray(R), update=u, t0=t0, gamma=gamma, noise=noise)
            first = norms[:, 0, :]                     # (K, n): the first action's row
            pc = np.percentile(first, PCT, axis=1)     # (P, K)
            rec = dict(run=run.name, update=int(u), t0=t0, envs=n, ks=ks, nonfinite_rows=nonfin,
                       median=[float(x) for x in pc[2]], p99=[float(x) for x in pc[5]], max=[float(x) for x in pc[7]],
                       share_over_100x_median=[float((first[i] > 100 * max(pc[2][i], 1e-30)).mean()) for i in range(len(ks))])
            print(json.dumps(rec), flush=True)
    print("GRADSTAT_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
