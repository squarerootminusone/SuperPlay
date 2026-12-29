"""Scanned tools in many sizes -> the file task.tool_file names: every tool as one or two exact smooth surfaces (handle, head;
nablaengine.contact.shapes.surface) with its mass, inertia and hull (handplay.real_tools). CPU only, a few seconds per tool and core.

  python tools/build_tool_bank.py TOOLS_IN.npz OUT.npz [--jobs 288] [--only NAME ...] [--first-size]

TOOLS_IN: names; per name NAME/V (mm, handle along x, head at +x, handle's centre at 0), /F, /kind, /cut (x where the head begins, nan: one
part), /p (sizes: handle length, handle thickness, head length, head width; one part: length, width, height), /m (kg), /rho (2)."""
import argparse
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("IGL_NUM_THREADS", "1")
import igl  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as nd  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

BLEND = 15.0          # mm on each side of the cut in which the thickness goes from the handle's factor to the head's
END, IN = 1.5, 1.0    # where handle and head meet each part is closed: the radius of that edge, how far it reaches into the other part (mm)
CELL, FINE = 1.0, 0.75   # grid spacing, and that of the thin heads (mm)
THIN = ("knife", "screwdriver")
AREA = 45.0           # mm2 of skin per start point
HULL = 96             # points of the convex hull


def warp(X, p, cut):
    """Points of a tool at size p (the same map as the tools' page)."""
    Y = np.array(X, float)
    if cut is None:
        return Y * np.array(p[:3])
    x = Y[:, 0]
    t = np.clip((x - cut + BLEND) / (2 * BLEND), 0, 1)
    s = p[1] + (p[3] - p[1]) * t * t * (3 - 2 * t)
    Y[:, 1] *= s
    Y[:, 2] *= s
    Y[:, 0] = np.where(x <= cut, x * p[0], cut * p[0] + (x - cut) * p[2])
    return Y


def field(V, F, X):
    """Signed distance of X (n, 3) to the skin, negative inside."""
    d = np.sqrt(igl.point_mesh_squared_distance(X, V, F)[0])
    return np.where(igl.fast_winding_number(V, F, X) > 0.5, -d, d)


def closed(d, x, cut, j):
    """Distance to one part (j: 0 handle, 1 head) of a tool cut at x = cut, from the distance d to the whole tool."""
    a, b = d + END, (x - cut - IN if j == 0 else cut - IN - x) + END
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - END


def sample(V, F, n, rng):
    a, b, c = (V[F[:, k]] for k in range(3))
    N = np.cross(b - a, c - a)
    A = np.linalg.norm(N, axis=1)
    i = rng.choice(len(F), n, p=A / A.sum())
    u, v = rng.random((2, n))
    k = u + v > 1
    u[k], v[k] = 1 - u[k], 1 - v[k]
    return a[i] + u[:, None] * (b - a)[i] + v[:, None] * (c - a)[i], N[i] / A[i, None], A.sum() / 2


def spline(C, lo, h, X):
    """Value and gradient of the quadratic B-spline with coefficients C."""
    f = (X - lo) / h
    c = np.clip(np.floor(f + 0.5).astype(int), 1, np.array(C.shape) - 2)
    t = f - c
    w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2], 1)
    d = np.stack([t - 0.5, -2 * t, t + 0.5], 1) / h
    o = np.arange(-1, 2)
    A = C[(c[:, 0, None] + o)[:, :, None, None], (c[:, 1, None] + o)[:, None, :, None], (c[:, 2, None] + o)[:, None, None, :]]
    e = lambda p, q, r: np.einsum("nijk,ni,nj,nk->n", A, p[:, :, 0], q[:, :, 1], r[:, :, 2])
    return e(w, w, w), np.stack([e(d, w, w), e(w, d, w), e(w, w, d)], 1)


def spread(P, n, rng):
    """n of the points P far from each other, and the widest gap left."""
    c = P[rng.choice(len(P), min(20000, len(P)), replace=False)]
    sel, dm = [0], np.full(len(c), 1e9)
    for _ in range(n):
        dm = np.minimum(dm, np.linalg.norm(c - c[sel[-1]], axis=1))
        sel.append(int(dm.argmax()))
    return c[sel[:n]], dm.max()


def body(V, F, cut, rho, m, h=2.0):
    """Mass (kg), centre of mass (mm), moments of inertia about the body's axes through it (kg mm2) from a lattice."""
    lo, hi = V.min(0), V.max(0)
    X = np.stack(np.meshgrid(*[np.arange(lo[i] + h / 2, hi[i], h) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    X = X[igl.fast_winding_number(V, F, X) > 0.5]
    w = np.full(len(X), rho[0]) if cut is None else np.where(X[:, 0] <= cut, rho[0], rho[1])
    w = w * m / w.sum()
    c = w @ X
    Y = X - c / m
    s = w @ (Y * Y)
    return np.array([m, *(c / m), s[1] + s[2], s[0] + s[2], s[0] + s[1]]) + np.array([0, 0, 0, 0, *3 * [m * h * h / 6]])[[0, 1, 2, 3, 4, 5, 6]]


def load(path):
    global SRC
    with np.load(path) as z:
        SRC = {k: z[k] for k in z.files}


def one(job):
    from nablaengine.contact.shapes import surface
    q, name, k = job
    t0, rng = time.time(), np.random.default_rng(1000 * q + k)
    V, F, kind, cut = SRC[f"{name}/V"].astype(float), SRC[f"{name}/F"].astype(int), str(SRC[f"{name}/kind"]), float(SRC[f"{name}/cut"])
    p, m = SRC[f"{name}/p"][k], float(SRC[f"{name}/m"][k])
    cut = None if np.isnan(cut) else cut
    V = warp(V, p, cut)
    cut = None if cut is None else cut * p[0]
    P, N, area = sample(V, F, 60000, rng)
    # (of parts drawn into each other only the outer skin)
    out = {"body": body(V, F, cut, SRC[f"{name}/rho"], m), "off": []}
    H = V[ConvexHull(V).vertices]
    g = np.random.default_rng(0).standard_normal((HULL, 3))
    H = np.concatenate([H[(g @ H.T).argmax(1)], H[[H[:, 2].argmin()]]])
    out["hull"], out["low"] = H.astype(np.float32), float(V[:, 2].min())
    for j in range(1 if cut is None else 2):
        h = FINE if kind in THIN and j == 1 else CELL
        on = np.ones(len(P), bool) if cut is None else P[:, 0] <= cut if j == 0 else P[:, 0] >= cut
        Q = P if cut is None else P[P[:, 0] <= cut + IN] if j == 0 else P[P[:, 0] >= cut - IN]
        lo, hi = Q.min(0), Q.max(0)
        if cut is not None:
            (hi if j == 0 else lo)[0] = cut + IN if j == 0 else cut - IN
        pad = 2 * h + 1
        a = lo - pad
        n = np.ceil((hi + pad - a) / h).astype(int) + 1
        X = np.stack(np.meshgrid(*[a[i] + h * np.arange(n[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        d = field(V, F, X)
        C = nd.spline_filter((d if cut is None else closed(d, X[:, 0], cut, j)).reshape(n), 2, mode="mirror")
        e, G = spline(C, a, h, P[on])
        tilt = np.degrees(np.arccos(np.clip((G * N[on]).sum(1) / (np.linalg.norm(G, axis=1) + 1e-9), -1, 1)))
        want = int(np.clip(8 * round(area * on.mean() / 8 / AREA), 32, 232))
        s, gap = spread(P[on][np.abs(e) < 0.1], want, rng)
        unit = 1e-3 if np.abs(C).max() < 32 else 2e-3
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) + 0.3
        grid = np.clip(np.round(C / unit), -32767, 32767).astype(np.int16)
        meta = np.array([*a, h, unit, gap, *mid, *half])
        out["ab"[j]] = dict(grid=grid, seeds=s.astype(np.float32), meta=meta, reach=surface.reach(grid * unit * 1e-3, meta))
        out["off"].append([np.median(np.abs(e)), np.percentile(np.abs(e), 99), np.median(tilt), np.percentile(tilt, 90)])
    out["s"] = time.time() - t0
    return q, k, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--first-size", action="store_true")
    a = ap.parse_args()
    load(a.src)
    names = [str(n) for n in SRC["names"] if not a.only or str(n) in a.only]
    jobs = [(q, n, k) for q, n in enumerate(names) for k in range(1 if a.first_size else len(SRC[f"{n}/m"]))]
    t0, Z, rows, cells = time.time(), {}, [], 0
    order = sorted(jobs, key=lambda j: -len(SRC[f"{j[1]}/F"]))
    with Pool(a.jobs or os.cpu_count(), load, (a.src,)) as pool:
        for q, k, o in pool.imap_unordered(one, order):
            t = f"{names[q].replace(chr(32), chr(95))}#{k}"  # (no spaces: the engine reads FILE LINK 1)
            for ab in "ab":
                for f, v in o.get(ab, {}).items():
                    Z[f"{t}_{ab}/{f}"] = v
                    cells += v.size if f == "grid" else 0
            rows.append((q, k, t, o))
    rows.sort(key=lambda r: r[:2])
    Z["tools"] = np.array([r[2] for r in rows])
    Z["kind"] = np.array([str(SRC[f"{names[r[0]]}/kind"]) for r in rows])
    Z["size"] = np.array([r[1] for r in rows], np.int32)
    Z["body"], Z["hull"], Z["low"] = (np.stack([r[3][f] for r in rows]) for f in ("body", "hull", "low"))
    from handplay.real_tools import stable_rest_poses
    rq, rz = zip(*(stable_rest_poses(r[3]["hull"] * 1e-3, r[3]["body"][1:4] * 1e-3) for r in rows))
    Z["rest_quat"], Z["rest_z_k"] = np.stack(rq, axis=0), np.stack(rz, axis=0)
    Z["part_meta"] = np.stack([np.stack([r[3][ab]["meta"] if ab in r[3] else np.zeros(12) for ab in "ab"]) for r in rows])
    np.savez(a.out, **Z)      # (not compressed: every start of a training reads it)
    E = {ab: np.array([r[3]["off"][j] for r in rows if len(r[3]["off"]) > j]) for j, ab in enumerate(("handle", "head"))}
    print(f"{len(rows)} tools, {cells / 1e6:.0f} M cells, {os.path.getsize(a.out) / 1e6:.0f} MB, {time.time() - t0:.0f} s "
          f"({np.mean([r[3]['s'] for r in rows]):.1f} s per tool and core)")
    for ab, e in E.items():
        if len(e):
            print(f"{ab}: off the skin, mm: median {np.median(e[:, 0]):.3f}, 99% of the points {np.median(e[:, 1]):.2f} (worst tool "
                  f"{e[:, 1].max():.2f}); normals off, degrees: median {np.median(e[:, 2]):.1f}, 90% {np.median(e[:, 3]):.1f}")
    if a.only:
        for q, k, t, o in rows:
            print(t, "mass, centre, inertia", o["body"].round(1).tolist(), "off", np.round(o["off"], 2).tolist(),
                  {ab: o[ab]["grid"].shape for ab in "ab" if ab in o}, f"{o['s']:.0f} s")
