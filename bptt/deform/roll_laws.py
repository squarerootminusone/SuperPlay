"""Per-contact laws of the roll from its reference: a fingertip (r 7.5 mm), a thumb (9.5 mm) and a flat (a sphere of
radius 0.5 m stands in) pressed on the curved side at mid-height and on an end face at mid-annulus, in opposed pairs
(so no rigid motion). F = a d^p fitted over 1-5 mm.

python -m deform.roll_laws deform/out/roll_Et12.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from deform.ball_model import power_law
from deform.roll import RollRef, RollRig, paper

DEP = np.array([1, 2, 3, 5]) * 1e-3


def main(path):
    d = json.loads(Path(path).read_text())
    p = d["params"]
    G = np.load(Path(path).with_suffix(".G.npy"))
    ref = RollRef(paper(p["Et_MPa"] * 1e6, p["Ez_MPa"] * 1e6, p["Er_kPa"] * 1e3, G_r=p["G_r_kPa"] * 1e3), n_max=p["n_max"],
                  n_z=50, G=G)
    out = {}
    for h, rads in ((1e-3, (0.0075, 0.0095)), (2.5e-3, (0.5,))):
        rig = RollRig(ref, h=h)
        Ro, H = ref.r_out, ref.half_h
        for r in rads:
            side = lambda ds, r=r: [np.array([Ro + r - ds[0], 0, 0]), np.array([-(Ro + r - ds[1]), 0, 0])]
            rm = 0.5 * (0.021 + Ro)
            end = lambda ds, r=r: [np.array([rm, 0, H + r - ds[0]]), np.array([rm, 0, -(H + r - ds[1])])]
            for name, fn in (("side", side), ("end", end)):
                res = rig.press_at(fn, [r, r], [np.full(2, x) for x in DEP])
                F = np.array([o["F"][0] for o in res])
                a, pw = power_law(DEP, F)
                key = f"{name}_r{r * 1e3:.1f}mm"
                out[key] = dict(F=F.tolist(), rad_mm=[float(o["rad"][0] * 1e3) for o in res], a=a, p=pw)
                print(f"{key}: F {np.round(F, 3)} N at {DEP * 1e3} mm -> F = {a:.4g} d^{pw:.3f}  patch "
                      f"{np.round([o['rad'][0] * 1e3 for o in res], 1)} mm", flush=True)
    Path(path).with_name(Path(path).stem + "_laws.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
