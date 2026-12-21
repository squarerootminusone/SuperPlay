"""Diagnostic: the roll's plate test three ways (the LCP's own compliance, deform/field with the LCP's nodal forces,
deform/field with the binned profile)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deform import field as fe  # noqa: E402
from deform.contact import lcp  # noqa: E402
from deform.roll import RollRef, RollRig, paper  # noqa: E402
import tools.dent_field as D  # noqa: E402

MM = 1e-3
pap = paper(1.2e6, 0.6e6, 109.63e3, G_r=32.889e3)
G = np.load("deform/out/roll_Et12.G.npy")
ref = RollRef(pap, n_max=120, n_z=50, supported=False, G=G)
rig = RollRig(ref, h=1.5e-3)
R = ref.r_out
st = D.worker_state("tube")
b, surf = st["b"], st["surf"]
N = 120
pts = fe.Points(b, [(R, 0.0), (fe.ROLL["r_in"], 0.0)])
P90 = dict(m=np.array([ref.side_off["s1"] + int(np.argmin(np.abs(ref.mz[ref.side_off["s1"]:ref.side_off["s1"] + 101])))] * 2),
           th=np.array([np.pi / 2, 0.0]), dth=np.array([1e-3, 1e-3]))
for d in (2.0, 12.0):
    d *= MM
    def g(X, d=d):
        return np.minimum(R - d / 2 - X[:, 0], R - d / 2 + X[:, 0])
    cand, Cc, A = rig._solve(None, g)
    f, w, gap = lcp(Cc, g(rig.P["X"][cand]), A, reg=1e-9)
    Pc = {k: v[cand] for k, v in rig.P.items()}
    # (a) the LCP's compliance: inward displacement at (R, 90 deg, z=0) and (R, 0, z=0)
    Pall = dict(m=np.concatenate([P90["m"], Pc["m"]]), th=np.concatenate([P90["th"], Pc["th"]]),
                dth=np.concatenate([P90["dth"], Pc["dth"]]))
    Cx = ref.C(Pall, np.arange(2), np.arange(2, 2 + len(cand)))
    ua = Cx @ f
    # (b) deform.field with the LCP's nodal forces: each point a nodal force at its meridian node, its angle's patch
    node = np.concatenate([ref.side_nodes[s] for s in ("s1", "t1", "t0", "s0")])[Pc["m"]]
    nr, nz = ref.mn[Pc["m"], 0], ref.mn[Pc["m"], 1]
    n = np.arange(N + 1)
    sn = np.sinc(n[None, :] * Pc["dth"][:, None] / (2 * np.pi))
    Fc = np.zeros((3 * b.nn, N + 1)); Fs = np.zeros((3 * b.nn, N + 1))
    for comp, nv in ((0, nr), (1, nz)):
        np.add.at(Fc, 3 * node + comp, (-nv * f)[:, None] * np.cos(n[None, :] * Pc["th"][:, None]) * sn)
        np.add.at(Fs, 3 * node + comp, (-nv * f)[:, None] * np.sin(n[None, :] * Pc["th"][:, None]) * sn)
    Fs[:, 0] = 0
    rows = np.arange(3 * b.nn)
    S, Uu, _ = fe.spectra(b, None, pts, rows, [(Fc, Fs)], N)
    ub90 = fe.at_angles(Uu, np.array([np.pi / 2]))[0, 0, 0]
    ub0 = fe.at_angles(Uu, np.array([0.0]))[0, 0, 0]
    # (c) the binned profile at this force
    F = float(f[rig.P["X"][cand, 0] > 0].sum())
    pth = D.prof_at(D.profiles()["roll_plate"], F, "th_deg", "p_th", 0.5, 1.0, np.pi / 180)
    pz = D.prof_at(D.profiles()["roll_plate"], F, "z_mm", "q_z", 0.0, 1.0, MM)
    pat = [dict(kind="strip", th=0.0, prof_th=pth, prof_z=pz, f=np.array([-F, 0, 0])),
           dict(kind="strip", th=np.pi, prof_th=pth, prof_z=pz, f=np.array([F, 0, 0]))]
    S, Uu, _ = fe.spectra(b, None, pts, st["rows"], [fe.frame_loads(surf, 480, pat, N)], N)
    uc90 = fe.at_angles(Uu, np.array([np.pi / 2]))[0, 0, 0]
    uc0 = fe.at_angles(Uu, np.array([0.0]))[0, 0, 0]
    top = (rig.P["X"][cand, 0] > 0)
    zs = rig.P["X"][cand][top, 2]
    print(f"approach {d / MM:.0f} mm, F {F:.2f} N, {int((f > 0).sum())} loaded points, rim share "
          f"{f[top][np.abs(zs) > 0.049].sum() / F:.3f}, end-face share {f[top][np.abs(rig.P['N'][cand][top, 2]) > 0.5].sum() / F:.3f}")
    print(f"  (a) LCP compliance: out at 90 deg {-ua[0] * 1e3:.3f} mm, in at the plate {ua[1] * 1e3:.3f} mm")
    print(f"  (b) field, LCP nodal forces: out at 90 deg {ub90 * 1e3:.3f} mm, in at the plate {-ub0 * 1e3:.3f} mm")
    print(f"  (c) field, binned profile: out at 90 deg {uc90 * 1e3:.3f} mm, in at the plate {-uc0 * 1e3:.3f} mm", flush=True)
