"""Check of task.goal_reach / task.goal_clear: first goals of 4,096 fresh episodes, then 20 chained goals each (every
world's goal counted as reached once per step), tested in numpy with MuJoCo's own geometry of the tool.

  python tools/goalcheck.py configs/p2p_tools.toml [--set task.goal_clear=false ...]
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
    import mujoco
    from handplay.env import IIWA_SHOULDER_Z, P2P_VOL_HI, P2P_VOL_LO
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    n = 4096
    cfg = resolve(a.config, list(a.set)).config.task
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (n,)}).env
    tk = env.task
    sp, m = tk.spec, tk.original
    P = sp.consts(tk)["pool"]["P"]
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    sh = d.xanchor[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "joint2")]
    want = np.array([cfg.arm_x, 0.0, cfg.arm_z + IIWA_SHOULDER_Z])
    assert np.abs(sh - want).max() < 2e-3, (sh, want)
    # corner points of every tool in its own frame: boxes' corners, a ring of points on each end of a cylinder
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.stack([np.ones(96), np.tile(np.cos(t), 2), np.tile(np.sin(t), 2)], -1)
    ring[48:, 0] = -1

    def low(i, z):                                     # z: the world height along the tool's axes
        if P["cyl"][i]:
            r, hl = P["cyl_size"][i]
            pts = ring * [hl, r, r]
        else:
            pts = sg * P["box"][i]
        if P["head_on"][i]:
            pts = np.concatenate([pts, sg * P["head"][i] + [P["head_x"][i], 0, 0]])
        return (pts @ z).min()

    def report(name, s):
        x = {k: np.asarray(s.ts.aux[k]) for k in ("goal_pos", "goal_R", "oid")}
        p, z = x["goal_pos"], x["goal_R"].reshape(-1, 3, 3)[:, 2]
        dist = np.linalg.norm(p - sh, axis=1)
        lows = p[:, 2] + np.array([low(int(i), z_) for i, z_ in zip(x["oid"], z)])
        ok = (dist <= (cfg.goal_reach or 9) + 1e-4) & ((lows >= -1e-4) | (not cfg.goal_clear))
        print(json.dumps({"check": "goals", "which": name, "ok": float(ok.mean()), "dist_max": round(float(dist.max()), 3),
                          "low_min_cm": round(100 * float(lows.min()), 2), "in_table_1cm": float((lows < -0.01).mean()),
                          "in_box": bool(((p >= np.array(P2P_VOL_LO) - 1e-6) & (p <= np.array(P2P_VOL_HI) + 1e-6)).all()),
                          "pos_mean": p.mean(0).round(3).tolist(), "pos_std": p.std(0).round(3).tolist()}), flush=True)
        return ok.mean(), p, x["goal_R"].reshape(-1, 3, 3)
    s = env.batch_reset(jax.random.PRNGKey(0), n)
    oks, prev, pR = report("first", s)
    oks = [oks]
    step = jax.jit(lambda s: env.batch_step(s, jnp.zeros((n, env.action_dim))))
    for k in range(1, 21):
        s = s._replace(ts=s.ts._replace(aux={**s.ts.aux, "near": jnp.full((n,), float(cfg.hold_steps))}))
        s = step(s)
        o, p, R = report(f"chained {k}", s) if k in (1, 2, 5, 20) else (1.0, np.asarray(s.ts.aux["goal_pos"]), np.asarray(s.ts.aux["goal_R"]).reshape(-1, 3, 3))
        ang = np.degrees(np.arccos(np.clip((np.einsum("bij,bij->b", R, pR) - 1) / 2, -1, 1)))
        assert np.abs(p - prev).max() <= 0.1 + 1e-5 and ang.max() <= 90.1, (np.abs(p - prev).max(), ang.max())
        assert (np.asarray(s.ts.aux["goals"]) == k).all()
        oks.append(o)
        prev, pR = p, R
    print(json.dumps({"check": "goals", "pass": bool(min(oks) > 0.995), "ok_min": float(min(oks)), "shoulder": sh.round(3).tolist()}), flush=True)


if __name__ == "__main__":
    main()
