"""Toilet-roll reference: calibrate the paper's radial modulus to the P&G firmness test, then the contact tests.

Firmness (P&G US12516476B2): a 19 mm probe with a 9.5 mm hemispherical tip pressed into the roll on a shaft through the
core; firmness is the penetration at 7 N (claimed 2.5-15 mm, preferred 6-9 mm; Kimberly-Clark rolls 7.5-8 mm).

python -m deform.run_roll --Et 1.2 --out deform/out/roll_Et12.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from deform.roll import RollRef, RollRig, paper

FIRM_N, FIRM_MM = 7.0, 7.5
DEPTHS = (1e-3, 2e-3, 3e-3, 5e-3)
PSIS = (30, 45, 60, 90)
SEPS = (15, 30, 45)


def firmness(Er, a, n_max, n_z, h):
    pap = paper(a.Et * 1e6, a.Ez_ratio * a.Et * 1e6, Er, G_r=a.G_ratio * Er)
    ref = RollRef(pap, n_max=n_max, n_z=n_z, supported=True)
    rig = RollRig(ref, h=h)
    ds = np.linspace(4e-3, 11e-3, 8)
    F = np.array([o["F"][0] for o in rig.press([(0.0, 0.0)], [np.array([d]) for d in ds], r_probe=0.0095)])
    return float(np.interp(FIRM_N, F, ds) * 1e3), F, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Et", type=float, default=1.2, help="hoop (machine-direction) modulus, MPa")
    ap.add_argument("--Ez_ratio", type=float, default=0.5, help="axial (cross-direction) / hoop")
    ap.add_argument("--G_ratio", type=float, default=0.3, help="interlayer shear modulus / radial modulus")
    ap.add_argument("--Er", type=float, default=0.0, help="radial modulus kPa (0: calibrate to firmness)")
    ap.add_argument("--n_max", type=int, default=120)
    ap.add_argument("--h", type=float, default=1.0, help="surface spacing, mm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.Er > 0:
        Er = a.Er * 1e3
    else:
        # secant on log Er for firmness = FIRM_MM (coarse harmonics and points)
        lo, hi = np.log(20e3), np.log(200e3)
        flo = firmness(np.exp(lo), a, 80, 40, 1.5e-3)[0] - FIRM_MM
        fhi = firmness(np.exp(hi), a, 80, 40, 1.5e-3)[0] - FIRM_MM
        for _ in range(8):
            mid = hi - fhi * (hi - lo) / (fhi - flo)
            fm = firmness(np.exp(mid), a, 80, 40, 1.5e-3)[0] - FIRM_MM
            lo, flo, hi, fhi = hi, fhi, mid, fm
            if abs(fm) < 0.05:
                break
        Er = float(np.exp(hi))
    firm_mm, Ff, dsf = firmness(Er, a, a.n_max, 50, a.h * 1e-3)
    print(f"Er {Er / 1e3:.1f} kPa: firmness {firm_mm:.2f} mm at {FIRM_N} N ({time.time() - t0:.0f} s)")
    pap = paper(a.Et * 1e6, a.Ez_ratio * a.Et * 1e6, Er, G_r=a.G_ratio * Er)
    ref = RollRef(pap, n_max=a.n_max, n_z=50, supported=False)
    rig = RollRig(ref, h=a.h * 1e-3)
    pin = rig.press([(0.0, 0.0), (np.pi, 0.0)], [np.full(2, d) for d in DEPTHS], field=3000)
    plates = RollRig(ref, h=2.5e-3).plates([2e-3, 4e-3])
    th = [rig.stiffness([(np.pi, 0.0), (np.radians(p / 2), 0.0), (-np.radians(p / 2), 0.0)], 2e-3).tolist() for p in PSIS]
    ax = [rig.stiffness([(np.pi, 0.0), (0.0, s / 2e3), (0.0, -s / 2e3)], 2e-3).tolist() for s in SEPS]
    out = dict(params=dict(Et_MPa=a.Et, Ez_MPa=a.Ez_ratio * a.Et, Er_kPa=Er / 1e3, G_r_kPa=a.G_ratio * Er / 1e3,
                           n_max=a.n_max, h_mm=a.h),
               firmness=dict(mm_at_7N=firm_mm, F=Ff.tolist(), depth_mm=(dsf * 1e3).tolist()),
               pinch=dict(depth_mm=[d * 1e3 for d in DEPTHS], F=[float(o["F"][0]) for o in pin],
                          rad_mm=[float(o["rad"][0] * 1e3) for o in pin], bulge_mm=[float(o["bulge"] * 1e3) for o in pin]),
               plates=dict(depth_mm=[2, 4], F=plates.tolist(), column_model_3mm=1.23),
               K_theta=dict(psi_deg=list(PSIS), K=th), K_axial=dict(sep_mm=list(SEPS), K=ax))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(Path(a.out).with_suffix(".G.npy"), ref.G)
    Path(a.out).write_text(json.dumps(out, indent=1))
    p = out["pinch"]
    print(f"  pinch F {np.round(p['F'], 2)} N at {p['depth_mm']} mm, patch {np.round(p['rad_mm'], 1)} mm, bulge {np.round(p['bulge_mm'], 3)} mm")
    print(f"  plates {np.round(plates, 2)} N at 2, 4 mm (column model 1.23 N at 3 mm)")
    for p_, K in zip(PSIS, th):
        K = np.array(K)
        print(f"  thumb + fingers {p_} deg apart: K (N/mm) diag {np.round(np.diag(K) / 1e3, 3)} finger-finger {K[1, 2] / 1e3:.3f}")
    for s, K in zip(SEPS, ax):
        K = np.array(K)
        print(f"  fingers {s} mm apart along the axis: diag {np.round(np.diag(K) / 1e3, 3)} finger-finger {K[1, 2] / 1e3:.3f}")
    print(f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
