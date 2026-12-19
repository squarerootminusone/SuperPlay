"""Why a tool on the table jumps in a recorded episode: reruns the recording's rollout (record.py rollout: the run's last
light checkpoint, the evaluator's starts) logging each step's push on the tool (task.push_*) and the push latch, checks
the rerun matches the recording, then steps MuJoCo C from frames where the tool rests, with the recorded servo targets,
without and with the logged pushes.
  python tools/pushjump.py RUN CLIPREC ENV K T0 [T0 ...]      (CLIPREC: subtype.py's folder, record.npz + model_e<K>.mjb;
                                                              ENV: the episode's world in the 256-start batch)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run, rec, E, K = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    T0 = [int(x) for x in sys.argv[5:]]
    cfg = resolve(run / "config.resolved.toml").config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run)); u = max(cks)
    actor = checkpoint.restore(checkpoint.read(cks[u])[0], "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk = env.task; pool = tk.spec.consts(tk)["pool"]; T = 500

    @jax.jit
    def go(actor, key):
        s = env.batch_reset(key, 256)

        def body(s, _):
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            mass = jnp.asarray(pool["inert"])[s.ts.aux["oid"].astype(jnp.int32)][:, 0]
            f, t = tk.push(s.ts, mass)
            return s2, dict(qpos=s.ts.qpos, f=f, t=t, plift=s.ts.aux["plift"], mass=mass)
        return jax.lax.scan(body, s, None, length=T)[1]
    tr = {k: np.asarray(v) for k, v in jax.device_get(go(actor, jax.random.PRNGKey(1))).items()}
    z = np.load(rec / "record.npz"); Q, V, C = z["qpos"], z["qvel"], z["ctrl"]
    n = min(T, Q.shape[0] - 1)
    print("update", u, "mass kg", round(float(tr["mass"][0, E]), 4), "rerun vs recording: max |qpos diff|",
          float(np.abs(tr["qpos"][:n, E] - Q[:n, K]).max()))
    m = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb")); d = mujoco.MjData(m)
    ob = m.body("obj").id; adr = m.jnt_qposadr[m.body_jntadr[ob]]; sub = int(round(0.02 / m.opt.timestep))
    fz = lambda t: np.round(Q[t, K, adr:adr + 3] * 100, 1)
    print("substeps", sub, "| steps with a push on the tool (force N, torque N m), tool position cm, latch:")
    for t in range(n):
        fn, tn = np.linalg.norm(tr["f"][t, E]), np.linalg.norm(tr["t"][t, E])
        if fn > 0 or tn > 0:
            print(f"  step {t} ({t * .02:.2f} s) force {fn:.2f} {np.round(tr['f'][t, E], 2)} torque {tn:.3f} pos {fz(t)} latch {tr['plift'][t, E]:.0f}")
    for t0 in T0:
        for push in (False, True):
            d.qpos[:] = Q[t0, K]; d.qvel[:] = V[t0, K]; mujoco.mj_forward(m, d); zs = []
            for t in range(t0, min(t0 + 25, n)):
                d.ctrl[:] = C[t, K]
                d.xfrc_applied[:] = 0
                if push: d.xfrc_applied[ob] = np.r_[tr["f"][t, E], tr["t"][t, E]]
                for _ in range(sub): mujoco.mj_step(m, d)
                zs.append(d.qpos[adr:adr + 3].copy())
            zs = np.array(zs) * 100; rz = Q[t0 + 1:t0 + 1 + len(zs), K, adr:adr + 3] * 100
            print(f"MuJoCo C from step {t0}, pushes {'on ' if push else 'off'}: tool moves {np.linalg.norm(zs[-1] - zs[0]):.1f} cm, "
                  f"top {zs[:, 2].max():.1f} cm (start {zs[0, 2]:.1f}); recording moves {np.linalg.norm(rz[-1] - rz[0]):.1f} cm, top {rz[:, 2].max():.1f} cm")


if __name__ == "__main__":
    main()
