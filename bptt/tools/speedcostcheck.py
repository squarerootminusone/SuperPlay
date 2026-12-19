"""Check of task.w_vel_arm_j (per-joint weights of the arm's speed penalty): on N worlds stepped with random actions,
the penalty with seven equal weights must equal the one with w_vel_arm (relative error < 1e-5), and with weights on
one joint only it must be that joint's smoothed |speed| times the weight.
  python tools/speedcostcheck.py configs/p2p_tools.toml"""
import json
import sys

import numpy as np

N = 256


def main():
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    base = resolve(sys.argv[1], []).config.task
    w = base.w_vel_arm
    out, ok = {"w_vel_arm": w}, True
    cost = {}
    for name, extra in (("uniform", []), ("equal_j", [f"task.w_vel_arm_j={','.join([str(w)] * 7)}"]),
                        ("j2_only", ["task.w_vel_arm_j=0,1,0,0,0,0,0"])):
        cfg = resolve(sys.argv[1], extra).config.task
        env = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
        tk = env.task; sp = tk.spec; c = sp.consts(tk)
        s = env.batch_reset(jax.random.PRNGKey(0), N)
        step = jax.jit(env.batch_step)
        for k in range(20):
            s = step(s, jax.random.uniform(jax.random.PRNGKey(k), (N, env.action_dim), minval=-1, maxval=1))
        cost[name] = np.asarray(sp._speed_cost(c, s.ts), np.float64)
        if name == "j2_only":
            v = np.asarray(s.ts.qvel[:, int(c["arm_v"][1])], np.float64)
            hand = np.asarray(cost["uniform"]) - w * np.sum(np.sqrt(np.asarray(s.ts.qvel[:, np.asarray(c["arm_v"])], np.float64) ** 2 + 0.05 ** 2) - 0.05, -1)
            want = np.sqrt(v * v + 0.05 ** 2) - 0.05 + hand
            out["j2_err"] = float(np.abs(cost[name] - want).max())
            ok &= out["j2_err"] < 1e-4
    out["equal_rel_err"] = float(np.abs(cost["equal_j"] - cost["uniform"]).max() / max(np.abs(cost["uniform"]).max(), 1e-12))
    out["cost_mean"] = float(cost["uniform"].mean())
    ok &= out["equal_rel_err"] < 1e-5 and out["cost_mean"] > 0
    print(json.dumps({"check": "speedcost", "pass": bool(ok), **out}))
    sys.exit(0 if ok else 1)


main()
