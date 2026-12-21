"""The firm roll between two flat plates (a diametral squeeze along x), with each contact point pushed along the
plates' normal, on the side and on the end faces near the rims.

The reference's plate test (roll.RollRig.plates) pushes each point along the body's own normal. Where a plate reaches
the end faces near the rims, those points were pushed axially, along the roll, which a plate cannot do: a third of the
force at 12 mm. Here mode "plate" pushes every point along x and closes its gap by its x displacement; mode "body"
repeats the reference's formulation (a check: it must give the reference's forces).

Compliance from deform.field's harmonic solver: a unit force at a surface point (its meridian node, its angle, its
angular patch as in roll.RollRef), observed along a direction at every point. The two plates mirror each other through
the axis (rotation by pi), so a top-plate unit force comes with its mirror and only even harmonics carry load.

python -m deform.plate_contact OUT.json [--mode plate|body] [--h 1.5e-3] [--workers 40]
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from deform import field as fe
from deform.contact import lcp

MM = 1e-3
APPROACHES = (0.5, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16)
_B = {}


def body():
    if "b" not in _B:
        _B["b"] = fe.roll_body()[0]
    return _B["b"]


def points(b, h, dmax, mode):
    """Top-plate candidate points (x > R - dmax / 2 - 0.5 mm) on the outer side and the end faces: node, angle,
    angular patch, position, direction (r, z, th components) of the push, and observation points."""
    R = fe.ROLL["R"]
    rows = []
    for side in ("s1", "t1", "t0"):
        e = b.edge(side)
        nr, nz = b.edge_normals(side)
        for k, node in enumerate(e):
            r = b.r[node]
            if r < 1e-9 or r < R - dmax / 2 - 0.5 * MM:
                continue
            if side != "s1" and k in (0, len(e) - 1) and abs(r - R) < 1e-9:
                continue                                   # the rim node: kept once, on the side
            nt = max(8, int(round(2 * np.pi * r / h)))
            th = 2 * np.pi * (np.arange(nt) + 0.5 * (k % 2)) / nt
            th = np.angle(np.exp(1j * th))
            for t in th[r * np.cos(th) > R - dmax / 2 - 0.5 * MM]:
                rows.append((node, t, 2 * np.pi / nt, nr[k], nz[k]))
    node = np.array([r[0] for r in rows])
    th = np.array([r[1] for r in rows])
    dth = np.array([r[2] for r in rows])
    nrr, nzz = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    if mode == "plate":                                    # +x in cylindrical components: (cos th, 0, -sin th)
        d = np.stack([np.cos(th), np.zeros_like(th), -np.sin(th)], 1)
    else:                                                  # the body's outward normal
        d = np.stack([nrr, nzz, np.zeros_like(th)], 1)
    X = np.stack([b.r[node] * np.cos(th), b.r[node] * np.sin(th), b.z[node]], 1)
    return dict(node=node, th=th, dth=dth, d=d, X=X, side_end=np.abs(nzz) > 0.5)


def obs_points(b):
    """Outward radial displacement at (R, 90 deg, z = 0), the bore's (r_in) there, and the side's at (R, 0, 0)."""
    s1, s0 = b.edge("s1"), b.edge("s0")
    k1, k0 = s1[np.argmin(np.abs(b.z[s1]))], s0[np.argmin(np.abs(b.z[s0]))]
    node = np.array([k1, k0, k1])
    th = np.array([np.pi / 2, np.pi / 2, 0.0])
    return dict(node=node, th=th, dth=np.full(3, 1e-6), d=np.tile([1.0, 0, 0], (3, 1)))


def _harmonic(args):
    n, P, O = args
    b = body()
    Q = len(P["node"])
    sn_q = np.sinc(n * P["dth"] / (2 * np.pi))
    cq, sq = np.cos(n * P["th"]) * sn_q, np.sin(n * P["th"]) * sn_q
    nd = 3 * b.nn
    Fc, Fs = np.zeros((nd, Q)), np.zeros((nd, Q))
    cols = np.arange(Q)
    for comp in (0, 1):
        Fc[3 * P["node"] + comp, cols] = P["d"][:, comp] * cq
        Fs[3 * P["node"] + comp, cols] = P["d"][:, comp] * sq
    Fc[3 * P["node"] + 2, cols] = P["d"][:, 2] * sq
    Fs[3 * P["node"] + 2, cols] = -P["d"][:, 2] * cq
    if n == 0:
        Fc[3 * P["node"] + 2, cols] = 0.0
        Fs[:] = 0.0
    sol = fe.AxSolver(b, n)
    U = sol.solve(np.concatenate([2 * Fc, 2 * Fs], 1))   # the unit force and its mirror (even n: twice)
    Uc, Us = U[:, :Q], U[:, Q:]
    out = []
    for T in (P, O):
        sn_p = np.sinc(n * T["dth"] / (2 * np.pi))
        cp, sp = np.cos(n * T["th"]) * sn_p, np.sin(n * T["th"]) * sn_p
        k = 3 * T["node"]
        C = (T["d"][:, 0:1] * (cp[:, None] * Uc[k] + sp[:, None] * Us[k])
             + T["d"][:, 1:2] * (cp[:, None] * Uc[k + 1] + sp[:, None] * Us[k + 1])
             + T["d"][:, 2:3] * (sp[:, None] * Uc[k + 2] - cp[:, None] * Us[k + 2]))
        out.append(C)
    return n, out[0], out[1]


def run(a):
    b = body()
    P = points(b, a.h, max(APPROACHES) * MM, a.mode)
    O = obs_points(b)
    Q = len(P["node"])
    print(f"mode {a.mode}: {Q} candidate points ({int(P['side_end'].sum())} on the end faces)", flush=True)
    t0 = time.time()
    C = np.zeros((Q, Q))
    Co = np.zeros((3, Q))
    with mp.get_context("fork").Pool(a.workers) as pool:
        for n, c, co in pool.imap_unordered(_harmonic, [(n, P, O) for n in range(0, a.nmax + 1, 2)]):
            C += c
            Co += co
    print(f"compliance in {time.time() - t0:.0f} s; asymmetry {np.abs(C - C.T).max() / np.abs(C).max():.2e}", flush=True)
    C = 0.5 * (C + C.T)
    R = fe.ROLL["R"]
    res = []
    for dmm in APPROACHES:
        d = dmm * MM
        g0 = (R - d / 2) - P["X"][:, 0]
        act = np.where(g0 < 0.5 * MM)[0]
        f = np.zeros(Q)
        fa, _, _ = lcp(C[np.ix_(act, act)], g0[act], None, reg=1e-9, it=3000)
        f[act] = fa
        Fx = float(np.sum(f * (np.cos(P["th"]) * P["d"][:, 0] - np.sin(P["th"]) * P["d"][:, 2])))   # the pushes' x part
        Fsum = float(f.sum())
        u = -(Co @ f)                                      # the loads push along -d
        res.append(dict(approach_mm=dmm, F_sum=Fsum, F_x=Fx,
                        widen90_mm=float(u[0] / MM), bore90_mm=float(u[1] / MM), plate_in_mm=float(-u[2] / MM),
                        end_share=float(f[P["side_end"]].sum() / max(Fsum, 1e-12)),
                        loaded=int((f > 0).sum()),
                        pts=dict(node=P["node"][f > 0].tolist(), th=np.round(P["th"][f > 0], 6).tolist(),
                                 dth=np.round(P["dth"][f > 0], 6).tolist(), d=np.round(P["d"][f > 0], 6).tolist(),
                                 f=f[f > 0].tolist())))
        r = res[-1]
        print(f"{a.mode} {dmm:4.1f} mm: F (sum) {Fsum:7.2f} N, along x {r['F_x']:7.2f} N, widening at 90 deg "
              f"{r['widen90_mm']:.3f} mm (bore {r['bore90_mm']:.3f}), under the plate {r['plate_in_mm']:.3f} mm, end faces "
              f"{100 * r['end_share']:.0f}%", flush=True)
    json.dump(dict(mode=a.mode, h=a.h, nmax=a.nmax, levels=res), open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", default="plate", choices=("plate", "body"))
    ap.add_argument("--h", type=float, default=1.5e-3)
    ap.add_argument("--nmax", type=int, default=120)
    ap.add_argument("--workers", type=int, default=30)
    run(ap.parse_args())
