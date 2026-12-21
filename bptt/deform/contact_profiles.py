"""Contact pressure profiles of the FE references (frictionless contact against rigid indenters, contact.lcp), for
deform/field.py's load patches: how a contact's force spreads over the surface, at a range of forces.

  roll_plate   two plates squeezing the roll across a diameter: pressure across the contact (angle about the axis)
               and along the roll, per plate force
  roll_finger  two opposed 7.5 mm fingertips on the side: pressure against the distance from the first touch point
  ball_plate   two plates on the ball: pressure against the angle from the pole
  ball_finger  two opposed 7.5 mm fingertips on the ball: pressure against the distance from the first touch point

python -m deform.contact_profiles OUT.json   (needs deform/out/roll_Et12.G.npy; a few minutes on a CPU node)
"""
import json
import sys
import time

import numpy as np

from deform.ballrig import Rig
from deform.contact import lcp
from deform.roll import RollRef, RollRig, paper

MM = 1e-3


def _profile(x, f, edges):
    """Mean nodal force per point in bins of x (equal-area points: a pressure up to a constant), normalized to max 1."""
    s, _ = np.histogram(x, edges, weights=f)
    n, _ = np.histogram(x, edges)
    p = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    return (p / p.max()).tolist() if p.max() > 0 else p.tolist()


def roll_profiles(G_path, h_plate=1.5e-3, h_finger=0.75e-3):
    pap = paper(1.2e6, 0.6e6, 109.63e3, G_r=32.889e3)
    G = np.load(G_path)
    ref = RollRef(pap, n_max=G.shape[0] - 1, n_z=50, supported=False, G=G)
    rig = RollRig(ref, h=h_plate)
    R = ref.r_out
    th_e = np.radians(np.arange(-81.0, 81.1, 2.0))
    z_e = np.arange(-50, 50.1, 2.0) * MM
    plates = []
    for d in (0.5, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16):
        d *= MM
        def g(X, d=d):
            return np.minimum(R - d / 2 - X[:, 0], R - d / 2 + X[:, 0])
        t0 = time.time()
        cand, Cc, A = rig._solve(None, g)
        f, _, _ = lcp(Cc, g(rig.P["X"][cand]), A, reg=1e-9)
        X = rig.P["X"][cand]
        top = (X[:, 0] > 0) & (np.abs(X[:, 2]) < ref.half_h - 1e-9)       # the plate at +x, on the side
        th = np.arctan2(X[top, 1], X[top, 0])
        act = f[top] > 0
        plates.append(dict(approach_mm=d / MM, F=float(f[X[:, 0] > 0].sum()),
                           halfwidth_mm=float(R * np.abs(th[act]).max() / MM) if act.any() else 0.0,
                           th_deg=np.degrees(0.5 * (th_e[1:] + th_e[:-1])).round(2).tolist(), p_th=_profile(th, f[top], th_e),
                           z_mm=(0.5 * (z_e[1:] + z_e[:-1]) / MM).round(2).tolist(), q_z=_profile(X[top, 2], f[top], z_e)))
        print(f"roll plate {d / MM:.1f} mm: F {plates[-1]['F']:.2f} N, half-width {plates[-1]['halfwidth_mm']:.1f} mm, "
              f"{len(cand)} candidates, {time.time() - t0:.0f} s", flush=True)
    rig = RollRig(ref, h=h_finger)
    fingers = []
    d_e = np.arange(0, 12.01, 0.5) * MM
    for d in (0.3, 0.6, 1, 2, 3, 5, 7, 9):
        d *= MM
        fs = [(0.0, 0.0), (np.pi, 0.0)]
        cens = rig.finger_centres(fs, [d, d])
        cand, Cc, A = rig._solve(None, rig.sphere_gap(cens, [rig.rf] * 2))
        X = rig.P["X"][cand]
        try:
            f, _, _ = lcp(Cc, rig.sphere_gap(cens, [rig.rf] * 2)(X), A, reg=1e-9, it=3000)
        except RuntimeError as e:
            print(f"roll finger {d / MM:.1f} mm: {e}, skipped", flush=True)
            continue
        own = X[:, 0] > 0
        dist = np.linalg.norm(X[own] - np.array([R, 0, 0]), axis=1)
        act = f[own] > 0
        fingers.append(dict(depth_mm=d / MM, F=float(f[own].sum()), rad_mm=float(dist[act].max() / MM) if act.any() else 0.0,
                            d_mm=(0.5 * (d_e[1:] + d_e[:-1]) / MM).round(3).tolist(), p_d=_profile(dist, f[own], d_e)))
        print(f"roll finger {d / MM:.1f} mm: F {fingers[-1]['F']:.2f} N, radius {fingers[-1]['rad_mm']:.2f} mm", flush=True)
    return dict(roll_plate=plates, roll_finger=fingers)


def ball_profiles(h_plate=0.8e-3, h_finger=0.4e-3):
    b = json.load(open("deform/out/ball_t45.json"))
    R = b["params"]["R_mm"] * MM
    rig = Rig(b["c"], R, h=h_plate)
    g_e = np.radians(np.arange(0, 60.01, 3.0))
    plates = []
    for d in (0.5, 1, 2, 3, 5, 7.5, 10, 12.5):
        d *= MM
        def g(P, d=d):
            return np.minimum(R - d / 2 - P[:, 2], R - d / 2 + P[:, 2])
        cand, Cc, A = rig.solve(None, g)
        f, _, _ = lcp(Cc, g(R * rig.X[cand]), A, reg=1e-9)
        top = rig.X[cand, 2] > 0
        gam = np.arccos(np.clip(rig.X[cand][top, 2], -1, 1))
        act = f[top] > 0
        plates.append(dict(approach_mm=d / MM, F=float(f[top].sum()), rad_mm=float(R * gam[act].max() / MM) if act.any() else 0.0,
                           g_deg=np.degrees(0.5 * (g_e[1:] + g_e[:-1])).round(3).tolist(), p_g=_profile(gam, f[top], g_e)))
        print(f"ball plate {d / MM:.1f} mm: F {plates[-1]['F']:.2f} N, radius {plates[-1]['rad_mm']:.2f} mm, {len(cand)} candidates", flush=True)
    rig = Rig(b["c"], R, h=h_finger)
    fingers = []
    d_e = np.arange(0, 8.01, 0.4) * MM
    e = [np.array([0, 0, 1.0]), np.array([0, 0, -1.0])]
    for d in (0.2, 0.5, 1, 2, 3, 4, 5):
        d *= MM
        gf = rig.finger_gap(e, [d, d])
        cand, Cc, A = rig.solve(None, gf)
        P = R * rig.X[cand]
        f, _, _ = lcp(Cc, gf(P), A, reg=1e-9)
        top = P[:, 2] > 0
        dist = np.linalg.norm(P[top] - np.array([0, 0, R]), axis=1)
        act = f[top] > 0
        fingers.append(dict(depth_mm=d / MM, F=float(f[top].sum()), rad_mm=float(dist[act].max() / MM) if act.any() else 0.0,
                            d_mm=(0.5 * (d_e[1:] + d_e[:-1]) / MM).round(3).tolist(), p_d=_profile(dist, f[top], d_e)))
        print(f"ball finger {d / MM:.1f} mm: F {fingers[-1]['F']:.2f} N, radius {fingers[-1]['rad_mm']:.2f} mm", flush=True)
    return dict(ball_plate=plates, ball_finger=fingers)


if __name__ == "__main__":
    out = ball_profiles()
    out.update(roll_profiles("deform/out/roll_Et12.G.npy"))
    json.dump(out, open(sys.argv[1], "w"))
    print("wrote", sys.argv[1], {k: len(v) for k, v in out.items()})
