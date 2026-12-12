"""Which way of handling contact switches tracks the true motion best, at the same simulated time?

  python tools/fidelity.py RUN OUT --variants NAME=task.x=y,task.z=w ... [--ref 32] [--envs 256] [--t0 40] [--H 16]

States come from RUN's last policy (as tools/swcheck.py): rolled out from the table to control step t0. The policy's
actions over the next H control steps are recorded once (plain simulation) and replayed open loop in every variant
from the same state, and in a reference: the same model with the timestep divided by --ref (task.refine). After 1,
2, 4, 8 and 16 control steps: the object's position error (mm) and orientation error (degrees) against the reference,
median and 90th percentile over worlds, and the hand's joint error (mrad, median). Cost is not matched: every variant
is compared at the same simulated time. Prints one JSON line; OUT/fidelity_<tag>.npz holds the per-world errors.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
KS = (1, 2, 4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--ref", type=int, default=32)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--t0", type=int, default=40)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--tag", default="cube180")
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

    def make(sets):
        tcfg = cfg.task
        for kv in sets:
            k, v = kv.split("=", 1)
            k = k[5:]
            cur = getattr(tcfg, k)
            tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool)
                                                else type(cur)(v)})
        task = registry.get(tcfg.family)(tcfg)
        return task, task.make_env()
    task, env = make([])
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    arrays, _ = checkpoint.read(cks[max(cks)])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    n, H = a.envs, a.H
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
    def record(s, k):
        def body(s, kk):
            u = policy(s, kk)
            return env.batch_step(s, u), u
        return jax.lax.scan(body, s, jax.random.split(k, H))[1]
    s = advance(env.batch_reset(jax.random.fold_in(key, 1), n), jax.random.fold_in(key, 2))
    U = record(s, jax.random.fold_in(key, 3))                                   # (H, n, nu)

    def replay(sets):
        _, ev = make(sets)
        tmpl = ev.batch_reset(jax.random.fold_in(key, 1), n).ts.aux             # the variant's own aux entries
        sv = s._replace(ts=s.ts._replace(aux={**tmpl, **s.ts.aux}))

        @jax.jit
        def go(sv):
            def body(c, u):
                c2 = ev.batch_step(c, u)
                return c2, c2.ts.qpos
            return jax.lax.scan(body, sv, U)[1]
        import time
        t = time.time()
        qs = np.asarray(go(sv))
        return qs, time.time() - t

    m0 = env.task.original
    import mujoco
    fq = [int(m0.jnt_qposadr[j]) for j in range(m0.njnt) if int(m0.jnt_type[j]) == 0]
    assert len(fq) == 1
    qa = fq[0]
    hand = np.array([int(m0.jnt_qposadr[j]) for j in range(m0.njnt) if int(m0.jnt_type[j]) != 0])
    ref, ref_s = replay([f"task.refine={a.ref}"])
    res = dict(run=run.name, tag=a.tag, envs=n, t0=a.t0, H=H, ref=a.ref, ref_s=round(ref_s, 1), variants={})
    keep = {}
    for spec_ in [f"plain="] + a.variants:
        name, sets = spec_.split("=", 1)
        sets = [x for x in sets.split(",") if x]
        qs, secs = replay(sets)
        row = dict(sets=sets, compile_and_run_s=round(secs, 1))
        for k in KS:
            if k > H:
                continue
            A, R = qs[k - 1], ref[k - 1]
            dp = np.linalg.norm(A[:, qa:qa + 3] - R[:, qa:qa + 3], axis=-1) * 1e3
            dq = np.abs(np.sum(A[:, qa + 3:qa + 7] * R[:, qa + 3:qa + 7], -1) /
                        (np.linalg.norm(A[:, qa + 3:qa + 7], axis=-1) * np.linalg.norm(R[:, qa + 3:qa + 7], axis=-1)))
            da = np.degrees(2 * np.arccos(np.clip(dq, 0, 1)))
            dh = np.abs(A[:, hand] - R[:, hand]).mean(-1) * 1e3
            row[f"k{k}"] = dict(pos_med=round(float(np.median(dp)), 4), pos_p90=round(float(np.percentile(dp, 90)), 4),
                                ang_med=round(float(np.median(da)), 4), ang_p90=round(float(np.percentile(da, 90)), 4),
                                hand_med=round(float(np.median(dh)), 4))
            keep[f"{name}_pos_k{k}"], keep[f"{name}_ang_k{k}"] = dp, da
        res["variants"][name] = row
        print(name, json.dumps(row), flush=True)
    np.savez_compressed(out / f"fidelity_{a.tag}.npz", **keep)
    print(json.dumps(res), flush=True)
    print("FIDELITY_OK", flush=True)


if __name__ == "__main__":
    main()
