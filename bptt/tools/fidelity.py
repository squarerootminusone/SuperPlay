"""Which way of handling contact switches tracks the true motion best, at the same simulated time?

The engine takes one model per process, so this runs in three modes:

  python tools/fidelity.py record RUN OUT [--envs 256] [--t0 40] [--H 16]
  python tools/fidelity.py replay RUN OUT NAME [--set task.x=y ...]
  python tools/fidelity.py compare OUT NAME:REF ...

record: RUN's last policy (as tools/swcheck.py) is rolled out from the table to control step t0; the state there and
the policy's actions over the next H control steps (plain simulation) go to OUT/fid_start.npz.
replay: one variant (task options) replays those actions open loop from that state; its positions after every control
step go to OUT/fid_q_NAME.npz with the wall time.
compare: for each NAME:REF pair, the object's position error (mm) and orientation error (degrees) of NAME against REF
after 1, 2, 4, 8 and 16 control steps (median and 90th percentile over worlds) and the hand's joint error (mrad,
median). REF is usually the same model with the timestep divided by 32 (task.refine=32). One JSON line per pair.
Cost is not matched: every variant is compared at the same simulated time.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
KS = (1, 2, 4, 8, 16)


def setup(run, sets):
    import jax
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    cfg = resolve(Path(run) / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in sets:
        k, v = kv.split("=", 1)
        k = k[5:]
        cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    return cfg, task, task.make_env()


def record(a):
    import jax
    import jax.numpy as jnp
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from handplay.task import _actor
    cfg, task, env = setup(a.run, [])
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(Path(a.run)))
    arrays, _ = checkpoint.read(cks[max(cks)])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    noise = float(cfg.learner.window.act_noise)
    key = jax.random.PRNGKey(a.seed)

    def policy(s, k):
        o, g = env.policy_obs(s)
        uu = act(actor, o, g)
        return uu + noise * jax.random.normal(k, uu.shape)

    @jax.jit
    def advance(s, k):
        def body(s, kk):
            return env.batch_step(s, policy(s, kk)), None
        return jax.lax.scan(body, s, jax.random.split(k, a.t0))[0]

    @jax.jit
    def rec(s, k):
        def body(s, kk):
            u = policy(s, kk)
            return env.batch_step(s, u), u
        return jax.lax.scan(body, s, jax.random.split(k, a.H))[1]
    s = advance(env.batch_reset(jax.random.fold_in(key, 1), a.envs), jax.random.fold_in(key, 2))
    U = rec(s, jax.random.fold_in(key, 3))
    ts = s.ts
    out = dict(U=np.asarray(U), qpos=np.asarray(ts.qpos), qvel=np.asarray(ts.qvel), warm=np.asarray(ts.warm),
               t=np.asarray(ts.t), seed=a.seed, envs=a.envs)
    out.update({f"aux_{k}": np.asarray(v) for k, v in ts.aux.items()})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / "fid_start.npz", **out)
    print(json.dumps(dict(mode="record", envs=a.envs, H=a.H, t0=a.t0)), flush=True)


def replay(a):
    import jax
    import jax.numpy as jnp
    _, _, env = setup(a.run, a.set)
    z = dict(np.load(Path(a.out) / "fid_start.npz"))
    n = int(z["envs"])
    s = env.batch_reset(jax.random.fold_in(jax.random.PRNGKey(int(z["seed"])), 1), n)
    aux = {**s.ts.aux, **{k[4:]: jnp.asarray(v) for k, v in z.items() if k.startswith("aux_")}}
    s = s._replace(ts=s.ts._replace(qpos=jnp.asarray(z["qpos"]), qvel=jnp.asarray(z["qvel"]),
                                    warm=jnp.asarray(z["warm"]), t=jnp.asarray(z["t"]), aux=aux))

    @jax.jit
    def go(s, U):
        def body(c, u):
            c2 = env.batch_step(c, u)
            return c2, c2.ts.qpos
        return jax.lax.scan(body, s, U)[1]
    U = jnp.asarray(z["U"])
    t = time.time()
    qs = np.asarray(go(s, U))
    t1 = time.time()
    qs = np.asarray(go(s, U))
    t2 = time.time()
    np.savez_compressed(Path(a.out) / f"fid_q_{a.name}.npz", q=qs, sets=np.array(a.set, dtype=object),
                        first_s=t1 - t, run_s=t2 - t1)
    print(json.dumps(dict(mode="replay", name=a.name, sets=a.set, first_s=round(t1 - t, 1), run_s=round(t2 - t1, 3))),
          flush=True)


def compare(a):
    import mujoco
    from handplay import scene
    m0 = mujoco.MjModel.from_xml_string(scene.compose())
    fq = [int(m0.jnt_qposadr[j]) for j in range(m0.njnt) if int(m0.jnt_type[j]) == 0]
    qa = fq[0]
    hand = np.array([int(m0.jnt_qposadr[j]) for j in range(m0.njnt) if int(m0.jnt_type[j]) != 0])
    for pr in a.pairs:
        name, refn = pr.split(":")
        A0 = np.load(Path(a.out) / f"fid_q_{name}.npz", allow_pickle=True)
        R0 = np.load(Path(a.out) / f"fid_q_{refn}.npz", allow_pickle=True)
        row = dict(name=name, ref=refn, run_s=round(float(A0["run_s"]), 3))
        for k in KS:
            if k > A0["q"].shape[0]:
                continue
            A, R = A0["q"][k - 1], R0["q"][k - 1]
            dp = np.linalg.norm(A[:, qa:qa + 3] - R[:, qa:qa + 3], axis=-1) * 1e3
            qa4, qr4 = A[:, qa + 3:qa + 7], R[:, qa + 3:qa + 7]
            c = np.abs(np.sum(qa4 * qr4, -1)) / (np.linalg.norm(qa4, axis=-1) * np.linalg.norm(qr4, axis=-1))
            da = np.degrees(2 * np.arccos(np.clip(c, 0, 1)))
            dh = np.abs(A[:, hand] - R[:, hand]).mean(-1) * 1e3
            row[f"k{k}"] = dict(pos_med=round(float(np.median(dp)), 4), pos_p90=round(float(np.percentile(dp, 90)), 3),
                                ang_med=round(float(np.median(da)), 4), ang_p90=round(float(np.percentile(da, 90)), 3),
                                hand_med=round(float(np.median(dh)), 4))
        print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("run")
    r.add_argument("out")
    r.add_argument("--envs", type=int, default=256)
    r.add_argument("--t0", type=int, default=40)
    r.add_argument("--H", type=int, default=16)
    r.add_argument("--seed", type=int, default=5)
    p = sub.add_parser("replay")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("name")
    p.add_argument("--set", nargs="*", default=[])
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("pairs", nargs="+")
    a = ap.parse_args()
    {"record": record, "replay": replay, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    main()
