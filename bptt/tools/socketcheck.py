"""Checks of the L-peg socket scene (task.goals = socket) before training: contacts per world and what the peg does in
and above the socket. Prints one JSON line per check and appends them to DIR/socketcheck.jsonl.

  python tools/socketcheck.py configs/p2p_lpeg.toml --out DIR [--n 1024] [--set task.x=v ...]

build    the scene: pairs (all, peg-socket, hand-socket), the engine's contact capacity (maxcon) and rows (nefc)
reset    n reset states: the peg's height, the first stage's goal, observations finite
episode  n worlds under random actions for --steps control steps from reset: contacts per world (max, p99, mean)
seated   the peg put into the hole (offset up to 1.2 x the clearance, tilted up to --tilt deg about a level axis, up to
         5 mm high), the hand where reset puts it, held for --hold control steps: contacts per world (all, peg-socket),
         the peg's final height over its seated height, forward control steps per second
drop     the same offsets let go 10 mm above the socket's top: share that ends seated (within 2 mm of the seated height)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def stats(x):
    x = np.asarray(x, np.float64).ravel()
    return dict(max=float(x.max()), p99=float(np.percentile(x, 99)), p90=float(np.percentile(x, 90)), mean=float(x.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--hold", type=int, default=50)
    ap.add_argument("--tilt", type=float, default=4.0)
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "socketcheck.jsonl", "a")

    def emit(name, **kw):
        rec = {"check": name, **kw}
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    res = resolve(a.config, list(a.set))
    cfg = res.config.task
    assert cfg.goals == "socket", "socketcheck: needs task.goals=socket"
    task = registry.get(cfg.family)(cfg)
    t0 = time.time()
    n = a.n
    env = task.build({"batch_sizes": (n,)}).env
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    L, S = c["L"], c["socket"]
    m = tk.model
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
    peg = lambda g: gname(g) in ("obj", "obj_b")
    sock = lambda g: gname(g).startswith("socket")
    p1, p2 = np.asarray(m.pair_geom1), np.asarray(m.pair_geom2)
    ps = np.array([(peg(x) and sock(y)) or (peg(y) and sock(x)) for x, y in zip(p1, p2)] + [False])   # last: empty slot
    hs = np.array([(sock(x) and not peg(y)) or (sock(y) and not peg(x)) for x, y in zip(p1, p2)] + [False])
    emit("build", seconds=round(time.time() - t0, 1), npair=int(m.npair), peg_socket_pairs=int(ps.sum()),
         other_socket_pairs=int(hs.sum()), maxcon=int(tk.info["maxcon"]), nefc=int(tk.info.get("nefc", -1)),
         n_sub=tk.n_sub, iterations=tk.iterations, clear_mm=1e3 * cfg.socket_clear, engine=str(tk.info.get("version")))
    M = int(tk.info["maxcon"])
    psj, hsj = jnp.asarray(ps), jnp.asarray(hs)

    def count(con):
        valid = con["valid"]
        pr = jnp.where(valid, con["pair"], len(ps) - 1)
        return valid.sum(-1), (valid & psj[pr]).sum(-1), (valid & hsj[pr]).sum(-1)

    @jax.jit
    def ctl_step(ts):                                  # one control step holding the servo targets, with the contacts
        ctrl = tk.command(ts, ts.aux["tgt"])
        q, v, w, con = tk.physics(ts.qpos, ts.qvel, ts.warm, ctrl, tk.n_sub, contacts=True)
        return ts._replace(qpos=q, qvel=v, warm=w), count(con)

    key = jax.random.PRNGKey(0)
    s = env.batch_reset(key, n)
    ts = s.ts
    o, _ = env.policy_obs(s)
    z = np.asarray(sp.obj_pose(tk, tk.frames(ts))[0][:, 2])
    emit("reset", peg_z=[float(z.min()), float(z.max())], rest_z=c["rest_z"], goal_pre=S["pre_pos"].tolist(),
         goal_in=S["in_pos"].tolist(), stage=float(np.asarray(ts.aux["stage"]).mean()), obs_dim=int(o.shape[-1]),
         obs_finite=bool(np.isfinite(np.asarray(o)).all()))

    # episode: random actions from reset (the trainer's own step)
    step = jax.jit(env.batch_step)
    allc = []
    for t in range(a.steps):
        act = jax.random.uniform(jax.random.fold_in(key, t), (n, env.action_dim), minval=-1.0, maxval=1.0)
        s = step(s, act)
        if t % 10 == 9:
            _, (ca, cs, ch) = ctl_step(s.ts)
            allc.append(np.asarray(ca))
    emit("episode", steps=a.steps, contacts=stats(allc), at_maxcon=float(np.mean(np.asarray(allc) >= M)),
         finite=bool(np.isfinite(np.asarray(s.ts.qpos)).all()))

    # seated / drop: the peg placed in or above the hole, upright but tilted and offset
    rng = np.random.default_rng(1)
    off = rng.uniform(-1.2, 1.2, (n, 2)) * cfg.socket_clear
    ax = rng.normal(size=(n, 2))
    ax = np.c_[ax / np.linalg.norm(ax, axis=1, keepdims=True), np.zeros(n)]
    ang = np.radians(rng.uniform(0.0, a.tilt, n))
    quat = np.c_[np.cos(ang / 2), ax * np.sin(ang / 2)[:, None]].astype(np.float32)
    seat_z = float(S["in_pos"][2])
    oq = L["obj_q"]

    def placed(dz):
        pos = np.c_[S["in_pos"][0] + off[:, 0], S["in_pos"][1] + off[:, 1], seat_z + dz].astype(np.float32)
        q = jnp.asarray(ts.qpos).at[:, oq:oq + 3].set(pos).at[:, oq + 3:oq + 7].set(quat)
        return ts._replace(qpos=q, qvel=jnp.zeros_like(ts.qvel), warm=jnp.zeros_like(ts.warm))

    for name, dz in (("seated", rng.uniform(0.0, 0.005, n)), ("drop", np.full(n, cfg.socket_depth + 0.01))):
        x = placed(dz)
        rec = []
        x, cnt = ctl_step(x)                           # compile
        jax.block_until_ready(x.qpos)
        t1 = time.time()
        for _ in range(a.hold):
            x, cnt = ctl_step(x)
            rec.append([np.asarray(v) for v in cnt])
        jax.block_until_ready(x.qpos)
        sec = time.time() - t1
        ca, cs, ch = (np.stack([r[k] for r in rec]) for k in range(3))
        zf = np.asarray(x.qpos[:, oq + 2]) - seat_z
        emit(name, worlds=n, hold_steps=a.hold, tilt_deg=a.tilt, clear_mm=1e3 * cfg.socket_clear,
             contacts=stats(ca), peg_socket=stats(cs), hand_socket=stats(ch), at_maxcon=float(np.mean(ca >= M)),
             z_over_seat_mm=stats(1e3 * zf), seated_share=float(np.mean(np.abs(zf) < 0.002)),
             finite=bool(np.isfinite(np.asarray(x.qpos)).all()), ctl_steps_per_s=round(a.hold / sec, 1),
             world_steps_per_s=round(n * a.hold / sec))


if __name__ == "__main__":
    main()
