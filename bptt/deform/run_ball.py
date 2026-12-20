"""Squash-ball reference and reduced-model fit: calibrate E to Lewis's plate curve, then tests and fits per mode count.

python -m deform.run_ball --t 4.5 --nu 0.49 --out deform/out/ball_t45.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from deform.ball import compliances, cap_factor
from deform.ballrig import Rig, tripod

R = 0.02
LEWIS = [(2.5e-3, 7.5), (5e-3, 18.3)]          # slow loading (Lewis 2011 Fig. 4/5); the 1 mm point is the toe
DEPTHS = (0.5e-3, 1e-3, 2e-3, 3e-3)
PSIS = (30, 45, 60, 90, 120)


def fit_layer(c, L, lfit=150, n=36, max_decay=None):
    """Surface layer 1 / (k + T lam + D lam^2) + cw for l > L, breathing (l = 0) left to its mode, every mode l = 2..L
    kept non-negative; patch-weighted log error (grid search)."""
    l = np.arange(len(c))
    lam = l * (l + 1) / R ** 2
    sel = (l > L) & (l <= lfit)
    low = np.array(list(range(2, L + 1)) or [L + 1])
    w = ((2 * l + 1) * cap_factor(len(c) - 1, 1.5e-3 / R) ** 2 * c)[sel]
    w /= w.sum()
    lc, cr = np.log(c[sel]), c[sel]
    K = np.exp(np.linspace(np.log(1 / cr.max()) - 6, np.log(1 / cr.min()) + 4, n))
    T = np.concatenate([[0], np.exp(np.linspace(np.log(1 / (cr.max() * lam[sel].max())) - 4,
                                                np.log(1 / (cr.min() * lam[sel].min())) + 6, n - 1))])
    D = np.concatenate([[0], np.exp(np.linspace(np.log(1 / (cr.max() * lam[sel].max() ** 2)) - 4,
                                                np.log(1 / (cr.min() * lam[sel].min() ** 2)) + 6, n - 1))])
    CW = np.concatenate([[0], np.exp(np.linspace(np.log(cr.min()) - 3, np.log(cr.max()), n - 1))])
    best = (np.inf,)
    for cw in CW:
        for d in D:
            m = 1 / (K[:, None, None] + T[None, :, None] * lam[sel] + d * lam[sel] ** 2) + cw
            e = np.sum(w * (np.log(m) - lc) ** 2, -1)
            ml = 1 / (K[:, None, None] + T[None, :, None] * lam[low] + d * lam[low] ** 2) + cw
            e = np.where(np.all(ml <= c[low], -1), e, np.inf)
            if max_decay is not None:                       # a local layer: membrane and bending lengths capped
                reach = np.maximum(np.sqrt(T[None, :] / K[:, None]), (d / K[:, None]) ** 0.25 + 0 * T[None, :])
                e = np.where(reach <= max_decay, e, np.inf)
            i = np.unravel_index(np.argmin(e), e.shape)
            if e[i] < best[0]:
                best = (e[i], K[i[0]], T[i[1]], d, cw)
    e, k, Tt, d, cw = best
    loc = 1 / (k + Tt * lam + d * lam ** 2) + cw
    red = loc.copy()
    red[:L + 1] = c[:L + 1]
    red[0] = c[0]
    return red, dict(k=k, T=Tt, D=d, cw=cw, rms_log=float(np.sqrt(e)), decay_mm=float(np.sqrt(Tt / k) * 1e3) if k else None)


def metrics(rig, field=1500):
    p = rig.press([(0, 0, 1), (0, 0, -1)], [np.full(2, d) for d in DEPTHS], field=field)
    return dict(F=[float(o["F"][0]) for o in p], rad_mm=[float(o["rad"][0] * 1e3) for o in p],
                bulge_mm=[float(o["bulge"] * 1e3) for o in p],
                K=[rig.stiffness(tripod(np.radians(s)), 1e-3).tolist() for s in PSIS])


def compare(m, r):
    eF = [m["F"][i] / r["F"][i] - 1 for i in range(len(DEPTHS))]
    eK = [float(np.abs(np.array(a) - np.array(b)).max() / np.abs(np.array(b)).max()) for a, b in zip(m["K"], r["K"])]
    eB = [m["bulge_mm"][i] / r["bulge_mm"][i] - 1 for i in range(len(DEPTHS))]
    return dict(F_err=eF, K_err=eK, bulge_err=eB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=4.5, help="wall, mm")
    ap.add_argument("--nu", type=float, default=0.49)
    ap.add_argument("--rho", type=float, default=1400.0)
    ap.add_argument("--air", type=int, default=1)
    ap.add_argument("--h", type=float, default=0.5, help="reference surface spacing, mm")
    ap.add_argument("--L", default="2,3")
    ap.add_argument("--local_L", default="", help="mode counts to fit with a local layer (reach <= --reach mm)")
    ap.add_argument("--reach", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = a.t * 1e-3
    # calibrate E: the plate force is ~ 1/E apart from the air; two passes
    E = 2.5e6
    for _ in range(3):
        c, _, _ = compliances(R, t, E, a.nu, a.rho, lmax=250, n_wall=16, n_arc=1440, wall_power=1.8, air=bool(a.air))
        F = Rig(c, R, h=0.6e-3).plates([d for d, _ in LEWIS])
        s = sum(f * y for f, (_, y) in zip(F, LEWIS)) / sum(f * f for f in F)
        E *= s
        if abs(s - 1) < 2e-3:
            break
    c, res, _ = compliances(R, t, E, a.nu, a.rho, lmax=250, n_wall=16, n_arc=1440, wall_power=1.8, air=bool(a.air), check=True)
    plates_mm = [1, 2.5, 5]
    Fp = Rig(c, R, h=0.6e-3).plates([d * 1e-3 for d in plates_mm])
    out = dict(params=dict(R_mm=20, t_mm=a.t, nu=a.nu, rho=a.rho, air=a.air, E_MPa=E / 1e6, degree_residual=res),
               plates=dict(depth_mm=plates_mm, F=Fp.tolist(), lewis=[[1, 1.0], [2.5, 7.5], [5, 18.3]]),
               c=c.tolist())
    rig = Rig(c, R, h=a.h * 1e-3)
    ref = metrics(rig)
    out["reference"] = ref
    out["reduced"] = {}
    for L in [int(x) for x in a.L.split(",")]:
        red, prm = fit_layer(c, L)
        m = metrics(Rig(red, R, h=a.h * 1e-3))
        nm = 1 + sum(2 * l + 1 for l in range(2, L + 1))
        out["reduced"][str(L)] = dict(modes=nm, layer=prm, metrics=m, errors=compare(m, ref),
                                      modal_compliance=[float(c[0])] + [float(c[l] - (1 / (prm["k"] + prm["T"] * l * (l + 1) / R ** 2
                                                        + prm["D"] * (l * (l + 1) / R ** 2) ** 2) + prm["cw"])) for l in range(2, L + 1)])
    out["reduced_local"] = {}
    for L in [int(x) for x in a.local_L.split(",") if x]:
        red, prm = fit_layer(c, L, max_decay=a.reach * 1e-3)
        m = metrics(Rig(red, R, h=a.h * 1e-3))
        out["reduced_local"][str(L)] = dict(modes=1 + sum(2 * l + 1 for l in range(2, L + 1)), layer=prm, metrics=m,
                                            errors=compare(m, ref))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    p = out["params"]
    print(f"t {a.t} mm nu {a.nu} air {a.air}: E {p['E_MPa']:.3f} MPa  plates {np.round(Fp, 2)} N at {plates_mm} mm (Lewis 1.0, 7.5, 18.3)")
    print(f"  pinch F {np.round(ref['F'], 2)} N at {[d * 1e3 for d in DEPTHS]} mm, patch radius {np.round(ref['rad_mm'], 2)} mm, "
          f"bulge {np.round(ref['bulge_mm'], 3)} mm")
    for L, r in out["reduced"].items():
        e = r["errors"]
        print(f"  L={L} ({r['modes']} modes): F err {np.round(np.array(e['F_err']) * 100, 1)}%  K err {np.round(np.array(e['K_err']) * 100, 1)}% "
              f"at {PSIS} deg  bulge err {np.round(np.array(e['bulge_err']) * 100, 1)}%  layer decay {r['layer']['decay_mm']:.1f} mm")
    for L, r in out["reduced_local"].items():
        e = r["errors"]
        print(f"  local layer L={L} ({r['modes']} modes): F err {np.round(np.array(e['F_err']) * 100, 1)}%  K err "
              f"{np.round(np.array(e['K_err']) * 100, 1)}%  bulge err {np.round(np.array(e['bulge_err']) * 100, 1)}%  "
              f"k {r['layer']['k']:.2e} T {r['layer']['T']:.2e} D {r['layer']['D']:.2e} cw {r['layer']['cw']:.2e}")


if __name__ == "__main__":
    main()
