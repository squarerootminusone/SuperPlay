"""Chains of Play2Perfect's goals that the arm can reach (task.p2p_goal_bank): the same volume and the same steps between
goals (handplay.env P2P_*), but a goal is kept only if at least NEED of GR grasps reach it. The grasps are palm poses
relative to the tool at the moment policies reached goals in recorded rollouts (tools/record.py); a grasp reaches when
inverse kinematics inside the joint limits (2 starts) brings the tool within 1 cm and 6 deg with the palm 3 cm above the
table. Contacts are not checked.   python tools/goalbank.py OUT.npz REC [REC ...] [--chains 4608]"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco, jax, jax.numpy as jnp
from handplay.env import P2P_VOL_LO, P2P_VOL_HI, P2P_DELTA_M, P2P_DELTA_DEG, quat_mat, rodrigues
GR, NEED, CAND, ITS, MARGIN = 64, 4, 8, 50, math.radians(3)

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("recs", nargs="+"); ap.add_argument("--chains", type=int, default=4608)
a = ap.parse_args()
m = mujoco.MjModel.from_binary_path(str(Path(a.recs[0]) / "model.mjb")); d = mujoco.MjData(m)
J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]; qa = m.jnt_qposadr[J]
lim = m.jnt_range[J].astype(np.float32); lim = np.stack([lim[:, 0] + MARGIN, lim[:, 1] - MARGIN], 1)
site, ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
d.qpos[:] = m.qpos0; d.qpos[qa] = 0; mujoco.mj_kinematics(m, d)
AX, AN, M_R, M_p = (np.array(x, np.float32) for x in (d.xaxis[J], d.xanchor[J], d.site_xmat[site].reshape(3, 3), d.site_xpos[site]))


def fk(q):
    """The palm site's pose and the joints' world axes and anchors (product of exponentials)."""
    R, p, W, A = jnp.eye(3), jnp.zeros(3), [], []
    for i in range(7):
        w, c = R @ AX[i], p + R @ AN[i]; W.append(w); A.append(c)
        R2 = rodrigues(w[None], q[i][None])[0]; R, p = R2 @ R, c + R2 @ (p - c)
    return R @ M_R, p + R @ M_p, jnp.stack(W), jnp.stack(A)


def rotvec(E):
    c = jnp.clip((jnp.trace(E) - 1) / 2, -1, 1); th = jnp.arccos(jnp.clip(c, -1 + 1e-6, 1 - 1e-6))
    return jnp.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) * th / (2 * jnp.sin(th) + 1e-6), th


def ik(Rt, pt, q):
    def it(_, x):
        q, ok = x; R, p, W, A = fk(q); w, th = rotvec(Rt @ R.T); e = pt - p
        ok = ok | ((jnp.linalg.norm(e) < 0.01) & (th < math.radians(6)) & (p[2] > 0.03))
        Jm = jnp.concatenate([jnp.cross(W, p - A), 0.3 * W], 1).T
        dq = Jm.T @ jnp.linalg.solve(Jm @ Jm.T + 1e-4 * jnp.eye(6), jnp.concatenate([e, 0.3 * w]))
        dq = dq * jnp.minimum(1.0, 0.3 / jnp.maximum(jnp.abs(dq).max(), 1e-9))
        return jnp.clip(q + dq, lim[:, 0], lim[:, 1]), ok
    return jax.lax.fori_loop(0, ITS, it, (q, jnp.array(False)))[1]


H = []                                                  # the grasps
for i, rec in enumerate(a.recs):                       # GR grasps in all: the first GR % len(recs) give one more
    z = np.load(Path(rec) / "record.npz"); Q, G = z["qpos"], z["goals"].astype(int)
    hit = np.array([(t, e) for e in range(G.shape[1]) for t in np.flatnonzero(np.diff(G[:, e]) > 0)])
    for t, e in hit[np.random.default_rng(0).choice(len(hit), GR // len(a.recs) + (i < GR % len(a.recs)), replace=False)]:
        d.qpos[:] = Q[t, e]; mujoco.mj_kinematics(m, d); R, p = d.xmat[ob].reshape(3, 3), d.xpos[ob]
        H.append((R.T @ d.site_xmat[site].reshape(3, 3), R.T @ (d.site_xpos[site] - p)))
gR, gp = jnp.asarray(np.array([h[0] for h in H]), jnp.float32), jnp.asarray(np.array([h[1] for h in H]), jnp.float32)
starts = jnp.asarray(np.random.default_rng(1).uniform(lim[:, 0] * .7, lim[:, 1] * .7, (GR, 2, 7)), jnp.float32)


@jax.jit
def count(R, p):
    """Grasps that reach the goals (N, 3, 3), (N, 3)."""
    one = lambda R, p: jax.vmap(lambda g, o, S: jnp.any(jax.vmap(lambda q: ik(R @ g, p + R @ o, q))(S)))(gR, gp, starts).sum()
    return jax.lax.map(lambda x: one(*x), (R, p), batch_size=2048)


# the kinematics against MuJoCo
rs, worst = np.random.default_rng(2), 0.0
for _ in range(50):
    q = rs.uniform(lim[:, 0], lim[:, 1]); d.qpos[qa] = q; mujoco.mj_kinematics(m, d); R, p, *_ = fk(jnp.asarray(q, jnp.float32))
    worst = max(worst, float(np.abs(np.asarray(p) - d.site_xpos[site]).max()), float(np.abs(np.asarray(R) - d.site_xmat[site].reshape(3, 3)).max()))
assert worst < 1e-4, worst
N, lo, hi = a.chains, jnp.asarray(P2P_VOL_LO), jnp.asarray(P2P_VOL_HI)
key, pos, quat, share, forced = jax.random.PRNGKey(20261216), [], [], [], 0


def qmul(a, b):
    w, v, x, u = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return jnp.concatenate([w * x - (v * u).sum(-1, keepdims=True), w * u + x * v + jnp.cross(v, u)], -1)


for k in range(51):
    best, bp, bq = np.full(N, -1), np.zeros((N, 3), np.float32), np.zeros((N, 4), np.float32)
    for rnd in range(12):                               # up to 96 draws; then the best seen
        key, k1, k2, k3 = jax.random.split(key, 4); todo = np.flatnonzero(best < NEED)
        if not len(todo): break
        idx = np.resize(todo, N) if rnd == 0 else np.resize(todo, max(512, 2 ** math.ceil(math.log2(len(todo)))))
        n = len(idx) * CAND
        if k == 0:
            p = lo + (hi - lo) * jax.random.uniform(k1, (n, 3)); q = jax.random.normal(k2, (n, 4))
        else:
            p = jnp.clip(jnp.repeat(jnp.asarray(pos[-1][idx]), CAND, 0) + jax.random.uniform(k1, (n, 3), minval=-P2P_DELTA_M, maxval=P2P_DELTA_M), lo, hi)
            ax = jax.random.normal(k2, (n, 3)); ang = jax.random.uniform(k3, (n, 1), minval=-math.radians(P2P_DELTA_DEG), maxval=math.radians(P2P_DELTA_DEG)) / 2
            q = qmul(jnp.concatenate([jnp.cos(ang), jnp.sin(ang) * ax / jnp.linalg.norm(ax, axis=1, keepdims=True)], 1), jnp.repeat(jnp.asarray(quat[-1][idx]), CAND, 0))
        q = q / jnp.linalg.norm(q, axis=1, keepdims=True); c = np.asarray(count(quat_mat(q), p)); p, q = np.asarray(p), np.asarray(q)
        if rnd == 0: share.append((float((c < NEED).mean()), float((c == 0).mean())))
        C = c.reshape(-1, CAND); first = np.where((C >= NEED).any(1), (C >= NEED).argmax(1), C.argmax(1))
        for r, i in enumerate(idx):
            if best[i] < NEED and C[r, first[r]] > best[i]:
                j = r * CAND + first[r]; best[i], bp[i], bq[i] = c[j], p[j], q[j]
    forced += int((best < NEED).sum()); pos.append(bp); quat.append(bq)
    if k % 10 == 0: print("goal", k, "rejected draws", round(share[-1][0], 4), "no grasp at all", round(share[-1][1], 4), flush=True)
np.savez_compressed(a.out, pos=np.stack(pos, 1).astype(np.float32), quat=np.stack(quat, 1).astype(np.float32))
print("BANK", json.dumps(dict(chains=N, goals=51 * N, kept_below_need=forced, rejected=round(float(np.mean([s[0] for s in share])), 4), none=round(float(np.mean([s[1] for s in share])), 4), fk_err=worst)), flush=True)
