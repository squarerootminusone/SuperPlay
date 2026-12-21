"""The roll's ovalization modes and the contact laws that go with them, fitted to the FE reference (firm roll).

A squeeze across the roll flattens it along the squeeze and widens it across (FE, two plates: 12 mm of approach widen
the roll 2 x 2.56 mm, the bore 2 x 2.14 mm). The reduced roll: rigid, plus the two n = 2 ring modes along the whole length,
outward normal displacement u = W (q_c cos 2 theta + q_s sin 2 theta) with W the radial part of the outward normal (1 on
the outer side, -b on the bore, 0 on the end faces), stiffness K each, plus a power law per contact on the depth after
the modes. K from the plates' widening; the side laws refitted to what the modes leave (the fingertip and thumb pairs,
and the plates as the engine holds them: three points along the line, each a third of the force).

python -m deform.roll_modes   (reads deform/out/roll_Et12{,_laws}.json and the plate table below)
"""
import json
from pathlib import Path

import numpy as np

from deform.ball_model import power_law

# FE plates (deform.plate_contact, mode plate, on roll_Et12): approach (both plates, m), force (N), outer surface's outward
# motion at 90 deg and the bore's toward 90 deg (m). Each point is pushed along the plates' normal. The earlier table
# (scratch roll_plates_bulge.py: 7.30, 18.13, 47.48, 86.56 N) pushed points along the body's normal, so the end faces
# near the rims took axial pushes no plate can give, a third of the force at 12 mm.
PLATES = dict(approach=np.array([2, 4, 8, 12]) * 1e-3, F=np.array([5.94, 13.75, 32.69, 55.26]),
              out90=np.array([0.256, 0.589, 1.389, 2.326]) * 1e-3, bore90=np.array([0.234, 0.537, 1.259, 2.092]) * 1e-3)
NPT = 3          # the engine's points along a flat on the side (the two lowest rim points and the side point)


def fit_K():
    """K (N/m) of each mode: widening at 90 deg = 2 F / K, least squares through the origin over the four approaches."""
    F, w = PLATES["F"], PLATES["out90"]
    return 2 * float(F @ w) / float(w @ w)


def local_law(dep, F, K, npt=1):
    """(a, p) of the law on the depth the modes leave: an opposed pair (or two plates of npt points) moves each side
    q_c = -2 F / K inward, so the law sees dep - 2 F / K with npt points sharing F."""
    return power_law(dep - 2 * F / K, F / npt)


class Reduced:
    """Fingers (radius-law pairs) pressed radially on the outer side at mid-length: rigid motion w (x, y), modes q,
    forces F_i = a (delta_i + w . e_i + u_i)^p."""

    def __init__(self, K, law, modes=True):
        self.K, self.law, self.modes = K, law, modes

    def solve(self, th, dep):
        th, dep = np.asarray(th, float), np.asarray(dep, float)
        e = np.stack([np.cos(th), np.sin(th)], 1)
        psi = np.stack([np.cos(2 * th), np.sin(2 * th)], 1)
        a, p = self.law
        x = np.zeros(4)                         # w (2), q (2)

        def res(x):
            w, q = x[:2], x[2:] if self.modes else np.zeros(2)
            d = dep + e @ w + psi @ q
            F = a * np.maximum(d, 0) ** p
            r = np.concatenate([e.T @ F, self.K * q + psi.T @ F if self.modes else q])
            return r, F

        for _ in range(60):
            r, F = res(x)
            J = np.zeros((4, 4))
            for j in range(4):
                dx = np.zeros(4)
                dx[j] = 1e-9
                J[:, j] = (res(x + dx)[0] - r) / 1e-9
            x = x - np.linalg.lstsq(J, r, rcond=None)[0]
            if np.abs(r).max() < 1e-10:
                break
        return res(x)[1], x

    def stiffness(self, th, d0, eps=0.05e-3):
        k = len(th)
        Kmat = np.zeros((k, k))
        for j in range(k):
            dp, dm = np.full(k, d0), np.full(k, d0)
            dp[j] += eps
            dm[j] -= eps
            Kmat[:, j] = (self.solve(th, dp)[0] - self.solve(th, dm)[0]) / (2 * eps)
        return Kmat


def main():
    base = Path(__file__).parent / "out"
    fe = json.loads((base / "roll_Et12.json").read_text())
    laws = json.loads((base / "roll_Et12_laws.json").read_text())
    K = fit_K()
    b = float(np.mean(PLATES["bore90"] / PLATES["out90"]))
    print(f"K {K:.0f} N/m per mode; bore / outer {b:.3f}")
    for F, a, w in zip(PLATES["F"], PLATES["approach"], PLATES["out90"]):
        print(f"  plates {a * 1e3:.0f} mm, {F:.1f} N: widening 2 x {w * 1e3:.3f} mm (FE), 2 x {2 * F / K * 1e3:.3f} mm (K)")
    dep = np.array([1, 2, 3, 5]) * 1e-3
    out = dict(K=K, bore_ratio=b, laws={})
    for key, r in (("side_r7.5mm", 0.0075), ("side_r9.5mm", 0.0095)):
        F = np.array(laws[key]["F"])
        a, p = local_law(dep, F, K)
        a0, p0 = laws[key]["a"], laws[key]["p"]
        out["laws"][r] = (a, p)
        print(f"  {key}: without modes {a0:.4g} d^{p0:.4f}, with modes {a:.4g} d^{p:.4f}")
    dpl = PLATES["approach"] / 2
    a, p = local_law(dpl, PLATES["F"], K, NPT)
    out["laws"][0.0] = (a, p)
    a1, p1 = power_law(dpl, PLATES["F"] / NPT)
    Fm = [NPT * a * (d - 2 * F / K) ** p for d, F in zip(dpl, PLATES["F"])]
    print(f"  flat on the side, {NPT} points: with modes {a:.4g} d^{p:.4f} each (no modes {a1:.4g} d^{p1:.4f}); "
          f"self-check F {np.round(Fm, 2)} vs FE {PLATES['F']}")
    # three fingers at 2 mm: the FE's stiffness against the reduced roll with and without the modes
    lw = out["laws"][0.0075]
    lw0 = (laws["side_r7.5mm"]["a"], laws["side_r7.5mm"]["p"])
    print("  thumb at 180 deg, fingers at +-psi/2, 2 mm each: finger-finger K (N/mm) and finger diagonal, FE / modes / "
          "no modes")
    for psi, Kfe in zip(fe["K_theta"]["psi_deg"], fe["K_theta"]["K"]):
        th = [np.pi, np.radians(psi / 2), -np.radians(psi / 2)]
        Km = Reduced(K, lw).stiffness(th, 2e-3)
        K0 = Reduced(K, lw0, modes=False).stiffness(th, 2e-3)
        Kfe = np.array(Kfe)
        print(f"    {psi:3d} deg: ff {Kfe[1, 2] / 1e3:.3f} / {Km[1, 2] / 1e3:.3f} / {K0[1, 2] / 1e3:.3f}   "
              f"diag {Kfe[1, 1] / 1e3:.3f} / {Km[1, 1] / 1e3:.3f} / {K0[1, 1] / 1e3:.3f}   thumb {Kfe[0, 0] / 1e3:.3f} / "
              f"{Km[0, 0] / 1e3:.3f} / {K0[0, 0] / 1e3:.3f}")
    # a fingertip pinch: how far the sides move out
    for d in (2e-3, 5e-3):
        F, x = Reduced(K, lw).solve([0.0, np.pi], [d, d])
        print(f"  pinch {d * 1e3:.0f} mm: F {F[0]:.2f} N, sides out {-x[2] * 1e3:.3f} mm (FE field max at 5 mm: "
              f"{fe['pinch']['bulge_mm'][-1]:.3f})")
    out["laws"] = {str(k): v for k, v in out["laws"].items()}
    (base / "roll_Et12_modes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
