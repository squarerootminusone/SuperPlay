"""Check of task.reward = changes: over 60 random steps with chained goals, every term recomputed in numpy from the states;
between two goals the payments add up to the weights x the total change; a frozen state is paid nothing but near and speed;
the slope through one step is finite and equals c_goal x the slope of the distance.

  python tools/changecheck.py configs/p2p_tools.toml --set task.reward=changes ...
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    cfg = resolve(a.config, ["task.p2p_tol0=1.0", *a.set]).config.task      # tolerance 1 m: a goal every hold_steps steps
    assert cfg.reward == "changes"
    n = 64
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (n,)}).env
    tk, sp = env.task, env.task.spec

    def look(ts):
        F = tk.frames(ts)
        return dict(kp=sp.obj_kp(tk, F, ts), tips=sp.tips(tk, F), op=sp.obj_pose(tk, F)[0], gkp=ts.aux["goal_kp"],
                    gz=ts.aux["goal_pos"][:, 2], rest=ts.aux["rest_z"], goals=ts.aux["goals"])

    def body(s, u):
        s2 = env.batch_step(s, u)
        r, t = tk.reward(s2.ts, env.applied(u), s.ts)
        return s2, dict(r=r, terms=t, a=look(s.ts), b=look(s2.ts))
    s = env.batch_reset(jax.random.PRNGKey(0), n)
    A = 0.5 * jax.random.normal(jax.random.PRNGKey(1), (60, n, tk.nu))
    s2, o = jax.jit(lambda s, A: jax.lax.scan(body, s, A))(s, A)
    o = jax.tree.map(lambda x: np.asarray(x, np.float64), o)
    g = o["a"]["gkp"].reshape(60, n, 4, 3)                                  # the goal in force during the step
    d = {k: np.linalg.norm(o[k]["kp"] - g, axis=-1).mean(-1) for k in "ab"}
    h = {k: np.clip((o[k]["op"][..., 2] - o["a"]["rest"]) / (o["a"]["gz"] - o["a"]["rest"]), 0, 1) for k in "ab"}
    tip = {k: np.linalg.norm(o[k]["tips"] - o[k]["op"][..., None, :], axis=-1).sum(-1) for k in "ab"}
    err = dict(closer=np.abs(o["terms"]["closer"] - cfg.c_goal * (d["a"] - d["b"])).max(),
               lift=np.abs(o["terms"]["lift"] - cfg.c_lift * (h["b"] - h["a"])).max(),
               reach=np.abs(o["terms"]["reach"] - cfg.c_reach * (tip["a"] - tip["b"])).max())
    T = cfg.hold_steps
    tele = np.abs(o["terms"]["closer"][:T].sum(0) - cfg.c_goal * (d["a"][0] - d["b"][T - 1])).max()
    r0, t0 = tk.reward(s2.ts, jnp.zeros((n, tk.nu)), s2.ts)
    held = max(float(np.abs(np.asarray(t0[k])).max()) for k in ("reach", "lift", "closer"))

    def f(u, w):
        st = env.batch_step(s, u)
        _, t = tk.reward(st.ts, env.applied(u), s.ts)
        F = tk.frames(st.ts)
        kp = sp.obj_kp(tk, F, st.ts) - s.ts.aux["goal_kp"].reshape(n, 4, 3)
        return jnp.sum(t["closer"] if w else -cfg.c_goal * jnp.mean(jnp.linalg.norm(kp, axis=-1), -1))
    G = [np.asarray(jax.jit(jax.grad(lambda u, w=w: f(u, w)))(A[0])) for w in (True, False)]
    full = np.asarray(jax.jit(jax.grad(lambda u: jnp.sum(tk.reward(env.batch_step(s, u).ts, env.applied(u), s.ts)[0])))(A[0]))
    res = dict(err={k: float(v) for k, v in err.items()}, adds_up_err=float(tele), held_still=held, terms=sorted(o["terms"]),
               finite=bool(np.isfinite(o["r"]).all() and np.isfinite(full).all()), slope_rms=float(np.sqrt((full ** 2).mean())),
               slope_err=float(np.abs(G[0] - G[1]).max() / (np.abs(G[1]).max() + 1e-12)),
               goals=float(o["b"]["goals"][-1].min()), near=float(o["terms"]["near"].min()))
    res["pass"] = bool(max(err.values()) < 0.02 and tele < 0.05 and held < 1e-3 and res["finite"] and res["slope_err"] < 1e-2
                       and res["goals"] >= 5 and res["near"] == cfg.w_near)
    print(json.dumps({"check": "changes", **res}), flush=True)


if __name__ == "__main__":
    main()
