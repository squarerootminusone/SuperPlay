"""Step and ramp responses of the tool task's servos in the training simulator, without a policy, for several servo
settings; and the checks of the arm-command options (task.arm_ff, arm_modal, arm_gain_span).

  python tools/servocheck.py OUT.json [--config configs/p2p_tools.toml] NAME=key=v,,key=v ...

For every setting NAME (its task options, joined by ',,'): the arm starts at its start pose above the table, fingers
open. move: each of joints 1, 2, 4, 6 in turn gets its target moved at the speed cap for 0.4 s, then held for 1.6 s
(one batch entry per joint and direction). Reported per joint: target and angle over time, overshoot of the hold value
(share of the move), time the angle trails the target by during the ramp's last 0.1 s (s), time from the end of the ramp
until the angle stays within 10 % of the move (s). finger: one finger joint's command jumps from 30 % to 60 % of its range.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("settings", nargs="+")
    ap.add_argument("--config", default="configs/p2p_tools.toml")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from handplay import scene
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    base = resolve(Path(a.config)).config.task
    res = {}
    for st in a.settings:
        name, rest = st.split("=", 1) if "=" in st else (st, "")
        t = base
        for kv in filter(None, rest.split(",,")):
            k, v = kv.split("=", 1)
            cur = getattr(t, k)
            t = dataclasses.replace(t, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
        env = registry.get(t.family)(t).make_env()
        tk = env.task
        c, m = tk.spec.consts(tk), tk.original
        ac = tk._arm_consts()
        J, B, N = [0, 1, 3, 5], 10, 100
        s0 = env.batch_reset(jax.random.PRNGKey(0), B)
        # one start for all: the start pose, object far from the hand (its own place on the table), at rest
        ts = s0.ts
        q = jnp.broadcast_to(jnp.asarray(c["pose0"]), ts.qpos.shape)
        a0, oq = np.asarray(c["L"]["base_q"]), c["L"]["obj_q"]
        q = q.at[:, oq:oq + 7].set(ts.qpos[:1, oq:oq + 7]).at[:, oq].set(0.35).at[:, oq + 1].set(0.45)
        tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        ts = tk._attach(ts._replace(qpos=q, qvel=0 * ts.qvel, aux={**ts.aux, "tgt": tgt}))
        # mass matrix against MuJoCo's
        d = mujoco.MjData(m)
        d.qpos[:] = np.asarray(q[0])
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        for i, e in enumerate(np.eye(m.nv)):
            mujoco.mj_mulM(m, d, M[i], e)
        Mj = np.asarray(tk.arm_mass(ts, 7, load=False))[0]
        Mr = M[np.ix_(ac["va"], ac["va"])]
        cap = np.asarray(c["dscale"])[ac["act"]]
        rest_a = np.zeros(m.nu, np.float32)
        lo, hi, fabs = np.asarray(c["lo"]), np.asarray(c["hi"]), np.asarray(c["fabs"])
        rest_a[fabs] = 2 * (np.asarray(tgt[0])[fabs] - lo[fabs]) / (hi - lo)[fabs] - 1
        f1 = int(np.flatnonzero(fabs)[[i for i, x in enumerate(np.flatnonzero(fabs)) if "index_PIP" in c["L"]["names"][x]][0]])
        f2 = int(np.flatnonzero(fabs)[[i for i, x in enumerate(np.flatnonzero(fabs)) if "index_MCP_FE" in c["L"]["names"][x]][0]])
        A = np.tile(rest_a, (N, B, 1))
        for i, j in enumerate(J):
            for s_ in (0, 1):
                A[:20, 2 * i + s_, ac["act"][j]] = 1.0 if s_ == 0 else -1.0
        A[:, 8, f1] = A[:, 9, f2] = -0.4
        A[25:, 8, f1] = A[25:, 9, f2] = 0.2
        zero_pad = jnp.asarray(A)

        @jax.jit
        def run(ts):
            def f(ts, x):
                s2 = tk.step(ts, x)
                return s2, (s2.qpos, s2.aux["tgt"], s2.qvel)
            return jax.lax.scan(f, ts, zero_pad)[1]
        Q, U, V = (np.asarray(x) for x in run(ts))
        o = dict(options=rest, mass_err=float(np.abs(Mj - Mr).max()), mass_diag=np.diag(Mr).round(4).tolist(),
                 cap_rad_s=(cap * 50).round(4).tolist(), kp=np.asarray(ac["kp"]).tolist(), kd=np.asarray(ac["kd"]).round(3).tolist(), joints={}, fingers={})
        for i, j in enumerate(J):
            mv = Q[:, 2 * i:2 * i + 2, ac["qa"][j]] - float(q[0, ac["qa"][j]])
            tv = U[:, 2 * i:2 * i + 2, ac["act"][j]] - float(tgt[0, ac["act"][j]])
            x, y = (mv * [1, -1]).mean(1), (tv * [1, -1]).mean(1)
            end = y[-1]
            off = np.abs(x - end) > 0.1 * end
            v = cap[j] * 50
            o["joints"][f"j{j + 1}"] = dict(angle=x.round(5).tolist(), target=y.round(5).tolist(), overshoot=float(x.max() / end - 1),
                                            trail_s=float((y[15:20] - x[15:20]).mean() / v), settle_s=float((np.flatnonzero(off).max() + 1 - 19) * 0.02))
        for n_, k, b in (("index_PIP", f1, 8), ("index_MCP_FE", f2, 9)):
            qa = int(m.jnt_qposadr[m.actuator_trnid[k, 0]])
            x, y = Q[:, b, qa], U[:, b, k]
            r = (x - x[24]) / (x[-1] - x[24])
            ry = (y - y[24]) / (y[-1] - y[24])
            o["fingers"][n_] = dict(angle=x.round(4).tolist(), target=y.round(4).tolist(), t63_angle_s=float((np.argmax(r > 0.63) - 24) * 0.02),
                                    t63_target_s=float((np.argmax(ry > 0.63) - 24) * 0.02), overshoot=float(r.max() - 1))
        res[name] = o
        print(name, "mass err %.4f" % o["mass_err"], {k: [round(v[x], 3) for x in ("overshoot", "trail_s", "settle_s")] for k, v in o["joints"].items()},
              {k: [round(v[x], 3) for x in ("t63_angle_s", "t63_target_s", "overshoot")] for k, v in o["fingers"].items()}, flush=True)
        Path(a.out).write_text(json.dumps(res))
    print("SERVOCHECK_OK")


if __name__ == "__main__":
    main()
