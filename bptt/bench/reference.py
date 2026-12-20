"""The reference fingertip: a bench file (bench_template.json's format) built from published values, for when no real
Sharpa hand is available. Writes bench/reference.json; tools/benchmatch.py fits and checks against it exactly as against
measurements, and refits from a real bench file whenever one exists.

  python bench/reference.py bench/reference.json [--squeeze KITCHEN.json]

--squeeze merges the kitchen-scale squeezes and masses (bench/KITCHEN.md) into the objects.

What each number is and where it comes from (also written into the file's "sources"):
- Friction coefficient mu. Liu and Howe, "Beyond Coulomb: Stochastic Friction Models for Practical Grasping and
  Manipulation" (IEEE, NSF PAR 10485527): a hemispherical fingertip, 17 mm rigid core under 3 mm of Dragon Skin 30
  silicone, slid on paper; mu spreads over 1 to 2 and never slips below Ft/Fn 0.89, always above 1.55 (their Fig. 1D).
  The middle of that band, 1.2, is the paper-faced toilet roll's. No published silicone-fingertip value was found for wood
  or polyurethane foam: the spatula and the ball take the Sharpa model's own fingertip friction, 1.0
  (assets/sharpa_left_hand.xml, class sharpa_collision), and say so.
- Gel stiffness. Sharpa's fingertips are camera-gel sensors whose gel modulus is not published; a GelSight Mini gel
  measured by spherical indentation and a Hertz fit gives E = 124 to 133 kPa, mean 129 kPa (arXiv 2509.11385). Poisson
  ratio 0.5 (silicone is nearly incompressible).
- Fingertip radius. The Sharpa model's index fingertip capsule, 8.15 mm (left_index_DP_c).
- Contact patch radius a: Hertz, a = (3 F R / (4 E*))^(1/3), E* = E / (1 - nu^2) against a much stiffer object, R the
  relative radius of fingertip and object (a sphere on a cylinder: the geometric mean of the two principal radii).
- Spin (torsional) slip torque per finger: (3 pi / 16) mu F a, the Hertz pressure with shear = mu p at every point
  (Johnson, Contact Mechanics, 1985, sec. 7.4; the same result in Xydas and Kao, IJRR 1999). The two fingers of a pinch
  add.
- Twist stiffness per finger before slip: (16 / 3) G a^3, G = E / (2 (1 + nu)), the torsion of a bonded circular
  contact (Lubkin 1951; Johnson sec. 7.4). Two fingers act in parallel.

Known limits, written into the file: a camera gel is a thin layer on a rigid core, which makes the patch smaller than
the half-space Hertz value once a nears the layer thickness (a is 3.6 to 4.6 mm here); mu varies about +-0.2 from stroke to
stroke (Liu and Howe); a soft foam ball enlarges the patch beyond the gel-only value used here.
"""
import argparse
import json
import math
from pathlib import Path

G_ACC = 9.81
E_GEL, NU = 129e3, 0.5
R_TIP = 0.00815
MU = {"tproll": 1.2, "stressball": 1.0, "spatula": 1.0}
MU_SRC = {"tproll": "Liu and Howe (silicone fingertip on paper: 1 to 2, never slips below 0.89, always above 1.55)",
          "stressball": "Sharpa model fingertip friction 1.0 (no published silicone-on-rubber value found; the ball is a "
                        "Dunlop squash ball since 20 Dec)",
          "spatula": "Sharpa model fingertip friction 1.0 (no published silicone-on-wood value found)"}
# object surface radii at the pinch (principal radii; inf = flat)
OBJ_R = {"tproll": (0.055, math.inf), "stressball": (0.020, 0.020), "spatula": (math.inf, math.inf)}
OBJECTS = ("tproll", "stressball")    # the spatula is out of the bench (the user's call, 20 Dec)
MASS = {"tproll": 0.13, "stressball": 0.024, "spatula": 0.057}     # model masses until weighed (handplay/soft_objects.py)
SLIP_N = (1.0, 2.0, 4.0)
TWIST_N = (1.5, 2.0, 3.0)


def rel_radius(kind):
    r1 = [1 / (1 / R_TIP + (0 if math.isinf(r) else 1 / r)) for r in OBJ_R[kind]]
    return math.sqrt(r1[0] * r1[1])


def patch(F, R):
    return (3 * F * R / (4 * E_GEL / (1 - NU ** 2))) ** (1 / 3)


def build(squeeze=None):
    G_mod = E_GEL / (2 * (1 + NU))
    objs = {}
    for kind in OBJECTS:
        mu, R, m = MU[kind], rel_radius(kind), MASS[kind]
        twist = []
        for F in TWIST_N:
            a = patch(F, R)
            twist.append({"press_N": F, "slip_torque_Nm": round(2 * 3 * math.pi / 16 * mu * F * a, 7),
                          "stiffness_Nm_rad": round(2 * 16 / 3 * G_mod * a ** 3, 7), "patch_radius_mm": round(1e3 * a, 3)})
        objs[kind] = {
            "mass_kg": m,
            "slip": [{"press_N": F, "pull_N": round(2 * mu * F - m * G_ACC, 5)} for F in SLIP_N],
            "creep": [{"press_N": 2.0, "pull_N": round(0.5 * (2 * mu * 2.0) - m * G_ACC, 5), "slide_mm": 0.0,
                       "seconds": 10}],
            "twist": twist,
            "squeeze": [],
            "mu_source": MU_SRC[kind], "relative_radius_mm": round(1e3 * R, 3)}
    if squeeze:
        for kind, v in json.loads(Path(squeeze).read_text())["objects"].items():
            if v.get("mass_kg"):
                old = objs[kind]["mass_kg"]
                objs[kind]["mass_kg"] = v["mass_kg"]
                for s in objs[kind]["slip"] + objs[kind]["creep"]:       # keep the friction force mu * 2F
                    s["pull_N"] = round(s["pull_N"] + (old - v["mass_kg"]) * G_ACC, 5)
            objs[kind]["squeeze"] = v.get("squeeze", [])
            if v.get("soft_params"):
                objs[kind]["soft_params"] = v["soft_params"]
    return {
        "hand": "reference Sharpa fingertip (published values; no real hand)",
        "date": "2026-12-19", "who": "bench/reference.py",
        "notes": "pull_N = 2 mu F - m g (a two-finger pinch lifting against gravity); creep is held at half the slip "
                 "load; twist: both fingers",
        "sources": {
            "mu": MU_SRC, "gel_E_Pa": "129e3, GelSight Mini gel by spherical indentation (arXiv 2509.11385)",
            "nu": "0.5 (silicone, nearly incompressible)", "tip_radius_m": "0.00815, Sharpa model left_index_DP_c",
            "patch": "Hertz a = (3 F R / 4 E*)^(1/3)",
            "spin_slip_torque": "(3 pi/16) mu F a per finger (Johnson 1985 sec. 7.4; Xydas and Kao, IJRR 1999)",
            "twist_stiffness": "(16/3) G a^3 per finger (Lubkin 1951; Johnson 1985 sec. 7.4)",
            "limits": "thin gel on a rigid core shrinks a near the layer thickness; mu varies about +-0.2 per stroke "
                      "(Liu and Howe); a foam object enlarges a"},
        "objects": objs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--squeeze", default="")
    a = ap.parse_args()
    d = build(a.squeeze or None)
    Path(a.out).write_text(json.dumps(d, indent=1))
    for k, v in d["objects"].items():
        print(k, "mu", MU[k], "twist", [(t["press_N"], t["patch_radius_mm"], t["slip_torque_Nm"], t["stiffness_Nm_rad"])
                                         for t in v["twist"]])
