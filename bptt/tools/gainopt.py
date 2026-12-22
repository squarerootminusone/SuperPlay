"""The arm's servo tuned by the gradient through the simulator, with a trained policy held fixed.

  python tools/gainopt.py RUN OUT.json [--iters 200] [--envs 512] [--horizon 64] [--lr 0.03] [--set task.x=y ...]

21 numbers: the logarithms of a factor on the gain, the damping and the speed cap of each arm joint (HandTask.gain_set),
each kept within a factor of 3 (gain and damping of joints 5-7 stay: their changes go through
a command held for 20 ms, which their small inertia does not allow). Every iteration starts from states met along fresh rollouts of the policy (with the
current factors, 0 to 8 s into an episode), rolls the policy out for `horizon` steps and follows the gradient of the
mean discounted return (Adam; the gradient of each world is clipped at 10 x the batch's median norm, so that single
contacts do not decide). Reports the gradient at the start (mean and standard error over worlds), the factors over time
and the goals per episode of the policy before and after (the run's evaluation protocol, 20 s episodes, 256 worlds)."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from handplay.task import _actor
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    jax_setup()
    run = Path(a.run)
    cfg = resolve(run / "config.resolved.toml").config
    t = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        t = dataclasses.replace(t, **{k[5:]: type(getattr(t, k[5:]))(v)})
    task = registry.get(t.family)(t)
    env = task.make_env()
    tk = env.task
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    arrays, _ = checkpoint.read(cks[max(cks)])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    gamma, n, H, LIM = float(cfg.learner.gamma), a.envs, a.horizon, np.log(3.0)
    mask = jnp.ones((3, 7)).at[:2, 4:].set(0.0)

    def step(s):
        o, g = env.policy_obs(s)
        u = act(actor, o, g)
        s2 = env.batch_step(s, u)
        r, _ = env.reward(s, s2, u)
        return s2, r

    def with_gains(th, f):
        tk.gain_set = jnp.exp(LIM * jnp.tanh(th * mask / LIM))
        try:
            return f()
        finally:
            tk.gain_set = None

    @jax.jit
    def warm(th, key):                                 # 4 groups of worlds, met 0, 2, 4 and 8 s into their episodes
        def f():
            s = env.batch_reset(key, n)
            part = jnp.arange(n) % 4
            keep = s
            for i, steps in enumerate((0, 100, 100, 200)):
                s = jax.lax.scan(lambda s, _: (step(s)[0], None), s, None, length=steps)[0] if steps else s
                keep = jax.tree.map(lambda x, y: jnp.where((part == i).reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
                                    if x.ndim and x.shape[0] == n else x, s, keep)
            return keep
        return with_gains(th, f)

    def ret(d, th, s):                                 # d (n, 3, 7): one copy of the factors per world, for its gradient
        def one(s, _):
            s2, r = step(s)
            return s2, r
        tk.gain_set = None
        g = jnp.exp(LIM * jnp.tanh((th + d) * mask / LIM))
        tk.gain_set = jnp.moveaxis(g, 1, 0)            # (3, n, 7)
        try:
            _, R = jax.lax.scan(one, s, None, length=H)
        finally:
            tk.gain_set = None
        J = (R * gamma ** jnp.arange(H)[:, None]).sum(0)
        return J.sum(), J
    gfn = jax.jit(jax.grad(ret, has_aux=True))

    @jax.jit
    def score(th, key):
        def f():
            s = env.batch_reset(key, 256)
            lost = jnp.zeros(256, bool)

            def body(c, _):
                s, done, goals = c
                s2, _ = step(s)
                goals = jnp.where(done, goals, s2.ts.aux["goals"])
                done = done | env.truncated(s2) | (env.terminated(s2) if hasattr(env, "terminated") else False)
                return (s2, done, goals), None
            (s, done, goals), _ = jax.lax.scan(body, (s, lost, jnp.zeros(256)), None, length=1000)
            return goals
        return with_gains(th, f)
    key = jax.random.PRNGKey(a.seed)
    th = jnp.zeros((3, 7))
    evk = [jax.random.PRNGKey(100 + i) for i in range(4)]
    before = [float(score(th, k).mean()) for k in evk]
    print("goals before", before, flush=True)
    m = v = np.zeros((3, 7))
    out = dict(run=run.name, options=a.set, before=before, theta=[], J=[], gnorm_median=[])
    for it in range(a.iters):
        key, k1 = jax.random.split(key)
        s = warm(th, k1)
        G, J = gfn(jnp.zeros((n, 3, 7)), th, s)
        G, J = np.asarray(G, np.float64), np.asarray(J)
        ok = np.isfinite(G).all((1, 2))
        G = np.where(ok[:, None, None], G, 0.0)
        nr = np.sqrt((G ** 2).sum((1, 2)))
        med = np.median(nr[ok])
        G = G * np.minimum(1.0, 10 * med / np.maximum(nr, 1e-12))[:, None, None]
        g = G.mean(0)
        if it == 0:
            out["grad0"], out["grad0_se"] = g.tolist(), (G.std(0) / np.sqrt(n)).tolist()
            print("gradient per log factor (gain, damping, cap) / standard error\n", np.round(g / (G.std(0) / np.sqrt(n)), 1), flush=True)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * g * g
        th = th + a.lr * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.99 ** (it + 1))) + 1e-9) * min(1.0, 2 * (1 - it / a.iters))
        th = jnp.asarray(th, jnp.float32)
        out["theta"].append(np.exp(LIM * np.tanh(np.asarray(th * mask) / LIM)).round(4).tolist())
        out["J"].append(float(J[ok].mean()))
        out["gnorm_median"].append(float(med))
        if it % 20 == 0 or it == a.iters - 1:
            print(it, "J %.3f" % J[ok].mean(), "factors", np.round(out["theta"][-1], 2).tolist(), flush=True)
            Path(a.out).write_text(json.dumps(out))
    out["after"] = [float(score(th, k).mean()) for k in evk]
    ac = tk._arm_consts()
    f = np.array(out["theta"][-1])
    cap = np.asarray(tk.spec.consts(tk)["dscale"])[ac["act"]]
    out["kp"], out["kd"], out["d_arm"] = (f[0] * ac["kp"]).round(2).tolist(), (f[1] * ac["kd"]).round(3).tolist(), (f[2] * cap).round(6).tolist()
    Path(a.out).write_text(json.dumps(out))
    print("goals before", out["before"], "after", out["after"], "\nkp", out["kp"], "\nkd", out["kd"], "\nd_arm", out["d_arm"], "\nGAINOPT_OK", flush=True)


if __name__ == "__main__":
    main()
