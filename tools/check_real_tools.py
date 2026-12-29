"""Checks of the exact hand shapes on real tools (task.hand_shapes=exact, task.g1_tools=real) on a GPU, about two minutes a hand:

  DK_FP64=1 python tools/check_real_tools.py [--hand sharpa] [--out out.json]
  DK_FP64=0 python tools/check_real_tools.py [--hand sharpa]       (steps 1, 2 and 4 in single precision, as in training)

Each of the 12 scanned tools of DexToolBench lies on the table, and in each hand: palm up, the fingers closing on it.
1. Rolled out for 0.8 s: nothing non-finite, no tool sunk into the table once it lies still, or far into a hand at the end.
2. Contacts: for every link and tool part the engine's deepest contact against a search over the tool's skin in the link's grid (the
   same grids, read here with numpy, to about 0.01 mm): pairs it misses, the error in depth, and the angle between its direction
   and the skin's.
3. (double precision) The gradient of one control step against central differences of the engine's own forward, where the step has a
   slope: the same one to both sides.
4. The gradient is finite in every world.
Exits with 1 where a limit (LIMITS) does not hold. 28 Dec 2026 (NablaEngine m42), four hands, both precisions: missed at most
0.21%; 95 of 100 depths within 0.07 mm; tools lying still at most 0.19 mm deep in the table; at least 99.5% of the gradients
within 10%, at least 99.5% within 1%."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

FP64 = os.environ.setdefault("DK_FP64", "1") == "1"
if FP64:
    os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUB, HELD, TABLE = 3, 12, 8        # substeps of a control step; worlds per tool in the hands (half of them each) and on the table
STEPS, KEEP = 40, (6, 14, 24, 39)  # control steps of 20 ms; the ones whose states are checked
T0 = time.time()
DEEP = 1e-4                        # contacts less deep than this may be missing (m)
LIMITS = dict(missed=0.01,          # share of the touching pairs without a contact
              depth_mm=0.15, angle_deg=2.0,          # 95 of 100 contacts (the angle: ordinary skin)
              table_mm=0.3, hand_end_mm=5.0,         # a tool lying still in the table; 99 of 100 contacts in a hand at the end (soft contacts, strong servos)
              grad=0.98)            # at least this share of the gradients within 10%


def spline(z, link, x, want_grad=False):
    """Signed distance (m) of the points x (m, the link's frame) to a surface's skin, 1 outside its grid, and its gradient."""
    e, C = z[f"{link}/meta"], z[f"{link}/grid"]
    f = (x * 1e3 - e[:3]) / e[3]
    n = np.array(C.shape)
    ok = ((f >= 0.5) & (f <= n - 1.501)).all(1)
    d, g = np.ones(len(x)), np.zeros((len(x), 3))
    if ok.any():
        c = np.floor(f[ok] + 0.5).astype(int)
        t = f[ok] - c
        w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2], 1)
        s = np.stack([t - 0.5, -2 * t, t + 0.5], 1)
        o = np.arange(-1, 2)
        A = C[(c[:, 0, None] + o)[:, :, None, None], (c[:, 1, None] + o)[:, None, :, None], (c[:, 2, None] + o)[:, None, None, :]] * e[4]
        read = lambda a, b, h: np.einsum("nijk,ni,nj,nk->n", A, a[:, :, 0], b[:, :, 1], h[:, :, 2])
        d[ok] = read(w, w, w) * 1e-3
        if want_grad:
            g[ok] = np.stack([read(s, w, w), read(w, s, w), read(w, w, s)], 1) / e[3]
    return (d, g) if want_grad else d


def skin(z, link, n, rng):
    """n points of a surface's skin (m, the link's frame): grid points next to it, moved onto it along the slope."""
    e, C = z[f"{link}/meta"], z[f"{link}/grid"]
    i = np.argwhere(np.abs(C * e[4]) < 0.9 * e[3])
    i = i[((i > 1) & (i < np.array(C.shape) - 2)).all(1)]
    x = (e[:3] + e[3] * (i[rng.integers(len(i), size=n)] + rng.uniform(-0.5, 0.5, (n, 3)))) * 1e-3
    for _ in range(6):
        d, g = spline(z, link, x, True)
        x -= g * (d / np.maximum((g * g).sum(1), 0.25))[:, None]
    return x[np.abs(spline(z, link, x)) < 1e-6]


def deepest(tz, name, hz, link, x, to_link, rng):
    """From the point x (m) of a tool part's skin to the point of that skin deepest in a hand link next to it, to about 0.01 mm:
    the best of random points around it, moved onto the skin, in ever smaller balls. The point, its depth there and the slope."""
    best = float(spline(hz, link, to_link(x[None]))[0])
    for rad in (1.5e-3, 1e-3, 6e-4, 3e-4, 1.5e-4, 7e-5, 3e-5):
        c = x + rad * rng.uniform(-1, 1, (48, 3))
        for _ in range(3):
            d, g = spline(tz, name, c, True)
            c = c - g * (d / np.maximum((g * g).sum(1), 0.25))[:, None]
        c = c[np.abs(spline(tz, name, c)) < 2e-6]
        if len(c):
            d = spline(hz, link, to_link(c))
            i = int(d.argmin())
            if d[i] < best:
                best, x = float(d[i]), c[i]
    return x, best, spline(hz, link, to_link(x[None]), True)[1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="sharpa", choices=("sharpa", "sharpa_w02", "dex5s", "dex5_1"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablaengine import jax_ffi as jf
    from nablapo.config import resolve
    from handplay import g1, real_tools, scene
    from handplay.g1_play import G1Play, layout
    c = resolve(str(ROOT / "configs/g1_play.yaml"), [f"task.hand={a.hand}", "task.hand_shapes=exact", "task.g1_tools=real",
                                                     "task.g1_kinds=tool", "task.hand_fine=true"]).config.task
    build = engine_model(c)
    m = build["model"]
    spec = G1Play(c)
    if FP64:
        m.opt.tolerance = 1e-14
    info = jf.init(**build)
    D, rng, L, T = jf.real_dtype(), np.random.default_rng(0), layout(m, hand=a.hand), real_tools.TOOLS
    assert (np.dtype(D).itemsize == 8) == FP64, D

    # the worlds: tool, and where it is (0: table, 1: left hand, 2: right hand)
    tool = np.repeat(np.arange(len(T)), HELD + TABLE)
    place = np.tile(np.r_[np.zeros(TABLE, int), 1 + np.arange(HELD) % 2], len(T))
    B, P = len(tool), spec.pool
    oid = np.array([rng.choice(np.flatnonzero(P["tool"] == t)) for t in tool])
    blk, inert = scene.p2p_block(P, spec.p2p_g, np.float64)
    com = np.zeros((B, int(info["com_words"])))
    for k, v in (("params.object_size", blk), ("params.body_inertial", inert)):
        at, n = info["com_layout"][k][:2]
        com[:, at:at + n] = v[oid]
    d = mujoco.MjData(m)
    pose = scene.finger_pose0(m, L["joint_names"], a.hand) if hasattr(scene, "finger_pose0") else np.array(m.qpos0)
    q, ctrl = np.zeros((B, m.nq)), np.zeros((STEPS, B, m.nu))
    lo, hi = m.actuator_ctrlrange.T
    hull = real_tools._file()
    for w in range(B):
        up = place[w]
        if w == 0 or place[w - 1] != up:       # palms up under the tool (with hands), or out of the way
            d.qpos[:] = pose
            where = {s: (0.05, y, 0.22) if up else g1.HOME[s] for s, y in (("left", 0.2), ("right", -0.2))}
            g1.home(m, d, where, {s: g1.palm_orient(s, np.pi if up else 0.0) for s in g1.SIDES}, iters=150)
            hold, palm = d.qpos.copy(), [d.site_xpos[s].copy() for s in L["palm_sites"]]
            tips = [d.xpos[b].copy() for b in L["tip_bodies"]]
        q[w] = hold
        X = hull[f"{T[tool[w]]}/hull"] * 1e-3
        roll = rng.uniform(-np.pi, np.pi)
        yaw = np.pi / 2 * rng.choice((-1, 1)) + rng.normal(0, 0.25)      # along the table (30 cm wide), across the fingers
        if up:                                 # the handle over the fingers, some of it either way
            side = up - 1
            at = 0.6 * palm[side] + 0.4 * np.mean(tips[5 * side:5 * side + 4], 0)
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        if up:
            cr, sr = np.cos(roll), np.sin(roll)
            R = R @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Y = X @ R.T
        low, mid = Y[:, 2].min(), 0.5 * (Y.min(0) + Y.max(0))
        p = np.r_[at[:2] + rng.normal(0, 0.008, 2), at[2] + 0.045 - low] if up else np.r_[-mid[0], rng.uniform(-0.05, 0.05) - mid[1], 1e-3 - low]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        q[w, L["obj_q"]:L["obj_q"] + 7] = np.r_[p, quat]
        # the servos: the arms hold; the fingers of the hand under the tool close to a share of their range. All commands stay 2%
        # inside their range: at its end the step has no slope
        u0 = np.clip([hold[m.jnt_qposadr[m.actuator_trnid[i, 0]]] if m.actuator_trntype[i] == 0 else 0.0 for i in range(m.nu)], lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo))
        u1, share = u0.copy(), rng.uniform(0.35, 0.8)
        for i, n in enumerate(L["names"]):
            if up and i not in set(L["base_act"].tolist()) and (("right" in n) == (up == 2)) and not n.startswith("pad"):
                u1[i] = u0[i] + share * (hi[i] - u0[i])
        f = np.clip((np.arange(STEPS) - 3) / 15, 0, 1)[:, None]
        ctrl[:, w] = (1 - f) * u0 + f * u1

    J = lambda x: jnp.asarray(x, D)
    fr, com = jnp.ones((B,), D), J(com)
    step = jax.jit(lambda q, v, w, u: jf.step(q, v, w, u, fr, com, iterations=40 if FP64 else 10, substeps=SUB)[:3])
    look = jax.jit(lambda q, v, w, u: jf.contact_table(jf.step(q, v, w, u, fr, com, iterations=10, substeps=1, contacts=True)[-1]))
    s = J(q), J(np.zeros((B, m.nv))), J(np.zeros((B, jf.warm_words())))
    kept, path = [], []
    for t in range(STEPS):
        if t in KEEP:
            kept.append((s, J(ctrl[t])))
        s = step(*s, J(ctrl[t]))
        path.append((s[0][:, L["obj_q"]:L["obj_q"] + 7], s[1][:, L["obj_v"]:L["obj_v"] + 6]))
    out = dict(hand=a.hand, precision=64 if FP64 else 32, worlds=B, finite=bool(np.isfinite(np.asarray(s[0])).all() and np.isfinite(np.asarray(s[1])).all()))

    # the lowest corner of each tool on the table at every step, against the table's top, and how fast it moves there
    low = []
    for t, (x, v) in enumerate(path):
        x, v = np.asarray(x, np.float64), np.asarray(v, np.float64)
        for w in np.flatnonzero(place == 0):
            X, R = hull[f"{T[tool[w]]}/hull"] * 1e-3, np.zeros(9)
            mujoco.mju_quat2Mat(R, x[w, 3:7])
            X = X @ R.reshape(3, 3).T
            X = X[(np.abs(x[w, :2] + X[:, :2]) < m.geom("table").size[:2]).all(1)]
            if not len(X):
                continue
            i = X[:, 2].argmin()
            low.append((x[w, 2] + X[i, 2], w, t, np.linalg.norm(v[w, :3] + np.cross(R.reshape(3, 3) @ v[w, 3:], X[i]))))
    low.sort()
    out["table_deepest_any_step_mm"] = [f"{T[tool[w]]}, step {t}: {-z * 1e3:.2f} mm, its corner at {u:.2f} m/s" for z, w, t, u in low[:6]]

    # contacts against the dense search
    tz = {k: v for k, v in np.load(real_tools.FILE).items() if k.endswith(("/grid", "/meta"))}
    pts = {f"{t}_{ab}": skin(tz, f"{t}_{ab}", 6000, rng) for t in T for ab in "ab" if f"{t}_{ab}/grid" in tz}
    links = {g: v[0] for g, v in surfaces(m).items() if "real_tools" not in v[0][0]}
    hz = dict(np.load(next(iter(links.values()))[0]))
    parts = {m.geom(g).id: ab for g, ab in zip(real_tools.GEOMS, "ab")}
    pair = {frozenset((int(m.pair_geom1[p]), int(m.pair_geom2[p]))): p for p in range(m.npair)}
    table = m.geom("table").id
    R3 = lambda x: np.asarray(x).reshape(3, 3)
    rows = []                                   # world, state, link geom, depth here, depth in the engine, angle (deg), slope of the distance here
    sunk, fast = np.zeros((len(kept), B)), np.zeros((len(kept), B))        # depth in the table (m), speed of the tool (m/s, 10 cm from its centre)
    for k, ((Q, V, W), U) in enumerate(kept):
        con = {x: np.asarray(y) for x, y in look(Q, V, W, U).items() if x in ("pair", "dist", "normal", "pos")}
        Q = np.asarray(Q, np.float64)
        vo = np.asarray(V, np.float64)[:, L["obj_v"]:L["obj_v"] + 6]
        fast[k] = np.linalg.norm(vo[:, :3], axis=1) + 0.1 * np.linalg.norm(vo[:, 3:], axis=1)
        for w in range(B):
            d.qpos[:] = Q[w]
            mujoco.mj_kinematics(m, d)
            Ro, po = R3(d.xmat[L["obj_body"]]), d.xpos[L["obj_body"]]
            for go, ab in parts.items():
                name = f"{T[tool[w]]}_{ab}"
                if name not in pts:
                    continue
                X = pts[name] @ Ro.T + po
                on = (np.abs(X[:, 0] - d.geom_xpos[table][0]) < m.geom_size[table][0]) & (np.abs(X[:, 1] - d.geom_xpos[table][1]) < m.geom_size[table][1])
                if on.any() and X[on, 2].min() > -0.05:
                    sunk[k, w] = max(sunk[k, w], -(X[on, 2].min() - d.geom_xpos[table][2] - m.geom_size[table][2]))
                for g, (file, link, flip) in links.items():
                    if frozenset((g, go)) not in pair:
                        continue
                    e = hz[f"{link}/meta"]
                    b = m.geom_bodyid[g]
                    Rg, pg, mir = R3(d.geom_xmat[g]), d.geom_xpos[g], np.array([1.0, flip, 1.0])
                    y = (X - pg) @ Rg                 # the geom's frame: the link's axes, at its box's centre
                    near = (np.abs(y) < e[9:12] * 1e-3 + 1e-3).all(1)
                    if not near.any():
                        continue
                    y = (y[near] * mir + e[6:9] * 1e-3)
                    dist = spline(hz, link, y)
                    i = int(dist.argmin())
                    mine = con["pair"][w] == pair[frozenset((g, go))]
                    eng = float(con["dist"][w][mine].min()) if mine.any() else np.nan
                    if dist[i] > -DEEP and not mine.any():
                        continue
                    to_link = lambda x: ((x @ Ro.T + po - pg) @ Rg) * mir + e[6:9] * 1e-3
                    ang = slope = own = np.nan
                    if mine.any():          # the engine's deepest contact, and the deepest point of the tool's skin around it
                        c = np.flatnonzero(mine)[con["dist"][w][mine].argmin()]
                        n, pos = con["normal"][w][c], con["pos"][w][c]
                        x = np.stack([pos + 0.5 * eng * n, pos - 0.5 * eng * n])
                        x = (x - po) @ Ro
                        x = x[np.abs(spline(tz, name, x)).argmin()]
                        td, tg = spline(tz, name, x[None], True)
                        at, own, gr = deepest(tz, name, hz, link, x - tg[0] * td[0] / max(tg[0] @ tg[0], 0.25), to_link, rng)
                        gr = Rg @ (gr * mir)
                        slope = np.linalg.norm(gr)
                        ang = np.degrees(np.arccos(np.clip(abs(gr @ n) / max(slope, 1e-9), 0, 1)))
                    ref, x0 = float(dist[i]), pts[name][np.flatnonzero(near)[i]]
                    if not mine.any() or np.linalg.norm(x0 - at) > 2e-3:       # (else it is the same place)
                        ref = deepest(tz, name, hz, link, x0, to_link, rng)[1]
                    rows.append((w, k, g, min(ref, own) if own == own else ref, eng, ang, slope, own))
    r = np.array(rows)
    held = place > 0
    still = ~held & (fast[-1] < 0.02)          # lying still at the end
    deep, got = r[:, 3] < -DEEP, np.isfinite(r[:, 4])
    both = deep & got
    err = np.abs(r[both, 3] - r[both, 4]) * 1e3            # against the deepest place of the pair
    here = np.abs(r[both, 7] - r[both, 4]) * 1e3           # against the deepest place around the engine's contact
    skin1 = both & (r[:, 6] > 0.9)             # ordinary skin; below that the point is near the middle of a thin part or on an edge, where the direction turns within a fraction of a mm
    out.update(pairs_touching=int(deep.sum()), missed=float((deep & ~got).sum() / max(deep.sum(), 1)),
               depth_mm=float(np.percentile(err, 95)), angle_deg=float(np.percentile(r[skin1, 5], 95)), angle_99_deg=float(np.percentile(r[skin1, 5], 99)), angle_thin_deg=float(np.percentile(r[both & ~skin1, 5], 95)) if (both & ~skin1).any() else 0.0, thin=float((both & ~skin1).sum() / max(both.sum(), 1)),
               table_mm=float(sunk[-1, still].max() * 1e3), table_median_mm=float(np.median(sunk[-1, still]) * 1e3), table_still=f"{int(still.sum())}/{int((~held).sum())}",
               table_landing_mm=[round(float(x) * 1e3, 2) for x in sunk[:, ~held].max(1)], hand_by_step_mm=[round(float(np.percentile(-r[deep & (r[:, 1] == k), 3], 99) * 1e3), 2) for k in range(len(kept))], hand_median_mm=float(np.median(-r[deep, 3]) * 1e3), hand_end_mm=float(np.percentile(-r[deep & (r[:, 1] == len(kept) - 1), 3], 99) * 1e3),
               hand_deepest_mm=float(-r[:, 3].min() * 1e3))
    out["deepest"] = [f"{T[tool[int(x[0])]]} on {m.geom(int(x[2])).name}, step {KEEP[int(x[1])]}: {-x[3] * 1e3:.2f} mm, engine {-x[4] * 1e3:.2f} mm, {x[5]:.0f} deg" for x in r[np.argsort(r[:, 3])[:8]]]
    off = np.flatnonzero(both)[np.argsort(-r[both, 5])[:6]]
    out["most_turned"] = [f"{T[tool[int(x[0])]]} on {m.geom(int(x[2])).name}, step {KEEP[int(x[1])]}: {-x[3] * 1e3:.2f} mm, engine {-x[4] * 1e3:.2f} mm, {x[5]:.0f} deg, slope {x[6]:.2f}" for x in r[off]]
    out["depth_median_mm"], out["depth_here_mm"], out["depth_here_median_mm"] = float(np.median(err)), float(np.percentile(here, 95)), float(np.median(here))
    out["depth_mm_by_pct"] = [round(float(x), 3) for x in np.percentile(err, (50, 75, 90, 95, 99))]
    out["angle_by_pct"] = [round(float(x), 1) for x in np.percentile(r[skin1, 5], (50, 75, 90, 95, 99))]
    shallow = skin1 & (r[:, 3] > -1e-3)
    out["angle_shallow_by_pct"] = [round(float(x), 1) for x in np.percentile(r[shallow, 5], (50, 75, 90, 95, 99))]
    out["seconds_contacts"] = round(time.time() - T0)
    print({k: v for k, v in out.items() if k not in ("tools",)}, flush=True)
    out["angle_median_deg"] = float(np.median(r[skin1, 5]))
    out["tools"] = {}
    for t, name in enumerate(T):
        i = np.isin(r[:, 0], np.flatnonzero(tool == t))
        z = np.asarray(s[0])[(tool == t) & held][:, L["obj_q"] + 2]
        out["tools"][name] = dict(touching=int((i & deep).sum()), missed=int((i & deep & ~got).sum()), deepest_mm=round(float(-r[i, 3].min() * 1e3), 2) if i.any() else 0.0,
                                  table_mm=round(float(sunk[-1, (tool == t) & still].max(initial=0.0) * 1e3), 3), still_held=f"{int((z > 0.12).sum())}/{HELD}")

    # the gradient of one control step
    gq, gv = J(rng.standard_normal((B, m.nq))), J(rng.standard_normal((B, m.nv)) * 0.1)
    free = np.ones(m.nq)
    free[L["obj_q"] + 3:L["obj_q"] + 7] = 0
    loss = lambda q, v, u, w: (lambda o: (gq * o[0]).sum(1) + (gv * o[1]).sum(1))(jf.step(q, v, w, u, fr, com, iterations=60 if FP64 else 10, substeps=SUB))
    F = jax.jit(loss)
    G = jax.jit(lambda q, v, u, w: jax.vjp(lambda q, v, u: loss(q, v, u, w), q, v, u)[1](jnp.ones((B,), D)))
    E, bad, size, kink = [], 0, [], []
    for (Q, V, W), U in kept:
        g = G(Q, V, U, W)
        fin = np.all([np.isfinite(np.asarray(x)).all(1) for x in g], 0)
        bad += int((~fin).sum())
        size.append(np.sqrt(sum((np.nan_to_num(np.asarray(x)) ** 2).sum(1) for x in g)))
        if not FP64:
            continue
        for i, scale in ((0, 0.1 * free), (1, 1.0), (2, 0.1)):
            v = J(rng.standard_normal(np.shape((Q, V, U)[i])) * scale)
            ad, fd, side, F0 = np.asarray((g[i] * v).sum(1)), [], [], np.asarray(F(Q, V, U, W))
            for e in (1e-5, 1e-6, 1e-7):
                x, y = [Q, V, U], [Q, V, U]
                e *= (1.0, 30.0, 10.0)[i]
                x[i], y[i] = x[i] + e * v, y[i] - e * v
                Fx, Fy = np.asarray(F(*x, W)), np.asarray(F(*y, W))
                fd.append((Fx - Fy) / (2 * e))
                side.append(np.abs(Fx + Fy - 2 * F0) / (np.maximum(np.abs(Fx - F0), np.abs(Fy - F0)) + 1e-300))
            fd = np.array(fd)
            gap = np.abs(fd[1:] - fd[:-1]) / (np.maximum(np.abs(fd[1:]), np.abs(fd[:-1])) + 1e-12)
            j, n = gap.argmin(0), np.arange(B)
            f = fd[j + 1, n]
            smooth = np.array(side)[j + 1, n] < 2e-2           # (no slope at a servo's or a joint's limit: one to each side)
            kink.append(~smooth)
            E.append(np.where((gap[j, n] < 2e-3) & smooth, np.abs(ad - f) / np.maximum(np.maximum(np.abs(f), np.abs(ad)), 1e-12), np.nan))
    out.update(gradient_not_finite=bad, gradient_size_99=float(np.percentile(size, 99)), gradient_largest=float(np.max(size)))
    if FP64:
        E = np.array(E).reshape(len(kept), 3, B)
        share = lambda x: float((x[np.isfinite(x)] < 0.1).mean())
        out.update(grad=share(E), gradient_within_10pct=dict(table={n: round(share(E[:, i][:, ~held]), 3) for i, n in enumerate("qvu")},
                                                             hands={n: round(share(E[:, i][:, held]), 3) for i, n in enumerate("qvu")}),
                   gradient_no_slope={n: round(float(np.array(kink).reshape(len(kept), 3, B)[:, i].mean()), 3) for i, n in enumerate("qvu")}, gradient_usable={n: round(float(np.isfinite(E[:, i]).mean()), 3) for i, n in enumerate("qvu")},
                   gradient_within_1pct=float((E[np.isfinite(E)] < 0.01).mean()))
        for t, name in enumerate(T):
            out["tools"][name]["gradient_within_10pct"] = round(share(E[:, :, tool == t]), 3)
    fails = [k for k, v in LIMITS.items() if k in out and ((out[k] < v) if k == "grad" else (out[k] > v))]
    fails += [k for k, x in (("finite", not out["finite"]), ("gradient_not_finite", bad > 0)) if x]
    out["fails"] = fails
    for k, v in out.items():
        if k == "tools":
            for n, x in v.items():
                print(f"  {n:20s}", "  ".join(f"{p} {y}" for p, y in x.items()))
        else:
            print(k, v if not isinstance(v, float) else f"{v:.4g}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    sys.exit(bool(fails))


def surfaces(m):
    from nablaengine.contact.shapes import surface
    return surface.surfaces(m)


def engine_model(c):
    """What HandplayTask hands to the engine's init (model, params, ...), without building the training environment."""
    from nablaengine import jax_ffi as jf
    from handplay.task import HandplayTask
    got, real = {}, jf.init

    class Stop(Exception):
        pass

    def take(*a, **k):
        got.update(k)
        raise Stop
    jf.init = take
    try:
        HandplayTask(c).make_env()
    except Stop:
        pass
    finally:
        jf.init = real
    return got


if __name__ == "__main__":
    main()
