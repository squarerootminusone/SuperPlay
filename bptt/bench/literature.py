"""Reference squeeze curves for the three soft objects from published measurements (no kitchen squeezes).

  python bench/literature.py bench/literature.json
  python bench/reference.py bench/reference.json --squeeze bench/literature.json

Writes the PROTOCOL.md test-4 format (per object: squeeze = [{speed_mm_s, down, up, set_mm}]) from material laws
measured in the papers below, put through each object's geometry in the squeeze rig (tools/soft_squeeze.py):

  stress ball  70 mm foam sphere between plates, to 10 mm. Vertical foam columns (open-cell foam, Poisson ~0, so the
               columns act alone): a column at radius r is 2 sqrt(R^2 - r^2) tall. Each column follows the measured
               compression curve of an open-cell polyurethane foam (Del Piero and Pampolini 2010, Fig. 2a: loading
               to strain 0.7 at three rates, first cycle). Unloading from a strain past the plateau drops elastically
               to the measured lower (unloading) branch, as the paper's inner loops (Fig. 4) show.
  toilet roll  110 mm roll (21 mm core) lying on its side between plates, to 12 mm. Vertical columns through the
               paper (the core rigid). Tissue thickness compression P = K1 (exp(K2 e) - 1): K2 from the shape of a
               measured tissue-stack squeeze (US11274398 Table 1: 8.1 -> 5.5 mm at 4.9 kPa, compression work
               5.4 gf cm/cm^2), K1 set so the same model gives the whole-roll flat squeeze of US10463204 (102 mm
               coreless roll, 201 N at 50 mm). Each column unloads returning 47.7% of its work (the stack's recovery RC); no
               rate data, so both speeds share the curve.
  spatula      silicone blade bent by a probe 8 mm from its tip: a cantilever, F = 3 E I d / a^3, E from Shore A 50
               (Hoster et al. 2026 eq. 13, measured silicone; Gent 1958 gives 2.46 MPa). Loop: 1 - rebound
               resilience of Shore A 50 silicones (ISO 4662, Wacker ELASTOSIL datasheets).

The roll's and the spatula's unloading shapes are not in their sources (only the work they return), so their `up`
branches carry up_gate: false: benchmatch checks their loop, not their unloading force point by point.

No source gives the height lost 10 s after the squeeze (the protocol's set) for any of the three, so set_mm is left
out and the set gate does not run.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

SPEEDS = (2.0, 10.0)          # mm/s, PROTOCOL.md test 4 (slow, fast)
STEP_MM = 1.5

# ---------------------------------------------------------------- foam (Del Piero and Pampolini 2010)
# Fig. 2a, 5 mm/min (strain rate 1.7e-3 1/s), first cycle, read from the PDF's vector paths: strain, kPa
FOAM_LOAD = [(0.0, 0.0), (0.0071, 1.24), (0.014, 2.70), (0.021, 3.91), (0.0281, 4.74), (0.0351, 5.18), (0.042, 5.34),
             (0.0491, 5.36), (0.1, 5.27), (0.2, 5.55), (0.3, 5.70), (0.5, 6.24), (0.6, 6.52), (0.7, 8.70)]
FOAM_LOWER = [(0.026, 0.0), (0.034, 0.41), (0.055, 0.93), (0.076, 1.07), (0.098, 1.12), (0.14, 1.18), (0.2, 1.26),
              (0.3, 1.40), (0.5, 2.05), (0.6, 3.39), (0.7, 8.70)]
FOAM_E0 = 185.0               # kPa, the initial slope of FOAM_LOAD (1.24 kPa at 0.0071, 2.70 at 0.014)
FOAM_YIELD = 0.035            # strain where the plateau starts; a column that stays below it unloads elastically
# Rate: at 100 mm/min (3.3e-2 1/s) the loading curve is 1.13x and the lower branch 1.30x the 5 mm/min one (Fig. 2a
# at strain 0.05-0.3). The squeeze's slow speed, 2 mm/s on a 70 mm ball, is 2.9e-2 1/s: that curve. The fast one,
# 10 mm/s (0.14 1/s), is 0.63 decades past the fastest test: extrapolated at the measured 0.60 kPa per decade
# (plateau 5.27 -> 6.04 kPa from 1.7e-3 to 3.3e-2 1/s), 1.063x the 100 mm/min curve.
FOAM_RATE = {2.0: (1.13, 1.30), 10.0: (1.13 * 1.063, 1.30 * 1.063)}
BALL_R = 0.035


def _interp(tab, x):
    xs, ys = zip(*tab)
    return np.interp(x, xs, ys)


def ball_curve(depth_mm, speed):
    fl, fu = FOAM_RATE[speed]
    R = BALL_R
    r = np.linspace(0.0, R, 3000)
    h = 2 * np.sqrt(np.maximum(R * R - r * r, 0.0))

    def strain(d):
        return np.where(h > 1e-9, np.maximum(d - (2 * R - h), 0.0) / np.maximum(h, 1e-9), 0.0)

    def force(stress_kpa):
        return float(np.trapezoid(stress_kpa * 1e3 * 2 * np.pi * r, r))

    dm = depth_mm / 1e3
    em = strain(dm)
    smax = fl * _interp(FOAM_LOAD, em)
    steps = np.arange(0.0, depth_mm + 1e-9, STEP_MM)
    down = [[round(float(d), 2), round(force(fl * _interp(FOAM_LOAD, strain(d / 1e3))), 4)] for d in steps]
    up = []
    for d in steps[::-1]:
        e = strain(d / 1e3)
        el = smax - fl * FOAM_E0 * (em - e)                  # elastic drop from the turning point
        lo = fu * _interp(FOAM_LOWER, e)
        s = np.where(em <= FOAM_YIELD, fl * _interp(FOAM_LOAD, e), np.maximum(el, lo))   # down to the lower branch
        up.append([round(float(d), 2), round(force(np.maximum(s, 0.0)), 4)])
    return down, up


# ---------------------------------------------------------------- tissue (US11274398, US10463204)
STACK_PM, STACK_EM = 4.903, (8.1 - 5.5) / 8.1     # kPa (50 gf/cm^2), strain at Pm
STACK_WC = 5.4 * 9.80665e-3 * 1e-2 / 1e-4         # J/m^2 (5.4 gf cm/cm^2)
STACK_RC = 0.477                                  # recovered / compression work
RCT = dict(R=0.051, rc=0.019, L=0.098, d=0.050, F=201.0)    # US10463204 Table, coreless roll
ROLL = dict(R=0.055, rc=0.021, L=0.10)            # handplay/soft_objects.py tproll


def _bisect(f, a, b, n=200):
    fa = f(a)
    for _ in range(n):
        m = 0.5 * (a + b)
        if (f(m) > 0) == (fa > 0):
            a, fa = m, f(m)
        else:
            b = m
    return 0.5 * (a + b)


def _mean_ratio(x):                                 # mean / max of exp(x t) - 1 over t in [0, 1]
    return ((math.exp(x) - 1) / x - 1) / (math.exp(x) - 1)


def tissue_law():
    x = _bisect(lambda x: _mean_ratio(x) - STACK_WC / (STACK_EM * 8.1e-3) / 1e3 / STACK_PM, 1e-3, 30.0)
    K2 = x / STACK_EM
    return K2


def _roll_cols(g, d):
    x = np.linspace(0.0, g["R"], 4000)
    h = 2 * np.sqrt(np.maximum(g["R"] ** 2 - x * x, 0.0))
    hp = h - 2 * np.sqrt(np.maximum(g["rc"] ** 2 - x * x, 0.0))
    e = np.where(hp > 1e-9, np.maximum(d - (2 * g["R"] - h), 0.0) / np.maximum(hp, 1e-9), 0.0)
    return x, e


def roll_force(g, d, K1, K2):
    x, e = _roll_cols(g, d)
    return 2 * float(np.trapezoid(K1 * 1e3 * (np.exp(K2 * e) - 1) * g["L"], x))


def roll_curve(depth_mm):
    K2 = tissue_law()
    K1 = RCT["F"] / roll_force(RCT, RCT["d"], 1.0, K2)
    steps = np.arange(0.0, depth_mm + 1e-9, STEP_MM)
    down = [[round(float(d), 2), round(roll_force(ROLL, d / 1e3, K1, K2), 4)] for d in steps]
    _, em = _roll_cols(ROLL, depth_mm / 1e3)
    pm = K1 * (np.exp(K2 * em) - 1)
    # each column unloads as P(em) (e / em)^n, n set so it returns RC of its own loading work (the stack's recovery)
    wl = K1 * ((np.exp(K2 * em) - 1) / K2 - em)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.where(em > 1e-9, pm * em / np.maximum(STACK_RC * wl, 1e-30) - 1, 1.0)
    up = []
    for d in steps[::-1]:
        x, e = _roll_cols(ROLL, d / 1e3)
        with np.errstate(invalid="ignore", divide="ignore"):
            pu = np.where(em > 1e-9, pm * (e / np.maximum(em, 1e-12)) ** n, 0.0)
        up.append([round(float(d), 2), round(2 * float(np.trapezoid(pu * 1e3 * ROLL["L"], x)), 4)])
    return down, up, dict(K1_kPa=round(K1, 4), K2=round(K2, 4), loop_fraction=round(1 - STACK_RC, 4))


# ---------------------------------------------------------------- silicone (spatula)
def shore_a_to_E(H):            # Hoster et al., Polymers 18 (2026) 620, eq. 13 (25 <= H <= 67), MPa
    return math.exp(-15.18 + 1.072 * H - 2.863e-2 * H ** 2 + 3.526e-4 * H ** 3 - 1.623e-6 * H ** 4)


SHORE = 50.0
REBOUND = (0.62, 0.69)          # ELASTOSIL R plus 4060/50 MH (50 A), R 865/50 S (48 A), ISO 4662


def spatula_curve(depth_mm, p):
    E = shore_a_to_E(SHORE) * 1e6
    w, t = 2 * p["blade_y"], 2 * p["blade_z"]
    a = 2 * p["blade_x"] * p["n_blade"] - 0.008               # the probe sits 8 mm in from the tip (soft_squeeze)
    k = 3 * E * (w * t ** 3 / 12) / a ** 3
    loss = 1 - sum(REBOUND) / 2
    steps = np.arange(0.0, depth_mm + 1e-9, STEP_MM)
    down = [[round(float(d), 2), round(k * d / 1e3, 5)] for d in steps]
    # the unloading branch k D (d / D)^(1+n), with int_0^1 x^(1+n) = (1 - loss) int_0^1 x
    n = 2 / (1 - loss) - 2
    up = [[round(float(d), 2), round(k * depth_mm / 1e3 * (d / depth_mm) ** (1 + n), 5)] for d in steps[::-1]]
    return down, up, dict(E_MPa=round(E / 1e6, 4), tip_stiffness_N_m=round(k, 4), lever_m=round(a, 4),
                          loop_fraction=round(loss, 4))


# ---------------------------------------------------------------- squash ball (the stress ball's reference, 20 Dec)
# Lewis, Arnold and Griffiths, Am. J. Phys. 79 (2011) 291: Dunlop double-yellow squash ball (40 mm, 24 g) between steel
# plates, 23 C, first cycle discarded. Read off the raster figures (+-1 N flat, +-3 N steep).
#   slow: Fig. 4/5, 100 mm/min (1.67 mm/s), to 20 mm; the text: 82 N at 20 mm. Energy loss 23.3% (Table I).
#   fast: Fig. 6, 1000 mm/min (16.7 mm/s); its load leaves zero at 2 mm, so deflection here is counted from there
#         (as the rig counts from first contact): peak 115 N at 22.2 mm. Energy loss 28.3% (Table I).
SQUASH = {
    100 / 60: dict(down=[(0, 0), (1, 1.0), (2.5, 7.5), (5, 18.3), (7.5, 29.8), (10, 40.7), (12.5, 50.2), (15, 59.4),
                         (17.5, 69.6), (20, 82.5)],
                   up=[(20, 82.5), (17.5, 62.6), (15, 50.0), (12.5, 38.7), (10, 28.4), (7.5, 18.4), (5, 9.4),
                       (2.5, 1.7), (1.8, 0.0)]),
    1000 / 60: dict(down=[(0, 0), (3, 13.0), (8, 38.5), (13, 60.7), (18, 84.7), (20.5, 103), (22.2, 115)],
                    up=[(22.2, 115), (20.5, 93), (18, 65.2), (13, 35.0), (8, 14.7), (3, 0.9)]),
}
SQUASH_PARAMS = "radius=0.02,mass=0.024,core=0.007,spoke=0.009,travel=0.014,out=0.003,k_vol=0"   # 40 mm, 24 g


def build():
    objs, notes = {}, {}
    # gate_mm 15 (the user's call, 20 Dec): the force gate takes the loading branch to 15 mm, the depth a hand reaches
    # (10 N is about 2.5 mm); the 12-spoke model walls at 18-20 mm. The loop and unloading start at 20 mm, so they
    # are reported, not gated.
    objs["stressball"] = {"mass_kg": 0.024, "soft_params": SQUASH_PARAMS, "squeeze": [
        dict(speed_mm_s=round(v, 4), down=[list(x) for x in t["down"]], up=[list(x) for x in t["up"]], gate_mm=15.0)
        for v, t in SQUASH.items()]}
    notes["stressball"] = {"item": "Dunlop Pro double-yellow squash ball (the user's choice, 20 Dec)",
                           "foam_ball_reference": "ball_curve() (Del Piero foam) kept in the code, not used"}
    sq = []
    for s in SPEEDS:
        down, up, info = roll_curve(12.0)
        sq.append(dict(speed_mm_s=s, down=down, up=up, up_gate=False))
    objs["tproll"] = {"squeeze": sq}
    notes["tproll"] = info
    # the spatula is out of the bench (the user's call, 20 Dec); spatula_curve() stays in the code
    return {
        "who": "bench/literature.py", "date": "2026-12-19",
        "notes": "reference curves from published measurements; no set_mm (no source); masses unchanged",
        "derived": notes,
        "sources": {
            "foam": "G. Del Piero, G. Pampolini, Technische Mechanik 30 (2010) 75-89, Fig. 2a (three rates) and "
                    "Fig. 4 (inner loops); https://journals.ub.ovgu.de/index.php/techmech/article/download/781/757/2011",
            "tissue_stack": "US11274398B2 Table 1 (KES-G5, 40 plies of 14 g/m^2 facial tissue)",
            "roll_squeeze": "US10463204B2 col. 9-10 and Table (flat compression between plates at 60 mm/min, "
                            "force at 20 and 50 mm; the model gives 150-204 N at 50 mm from the stack law and roll "
                            "densities alone, so the Table's 201 N is read as the 50 mm value)",
            "roll_density": "US6893535B2 Ex. 1-3 (roll bulk 11.7-13.2 cc/g)",
            "silicone_E": "Hoster et al., Polymers 18 (2026) 620, eq. 13; Gent, Rubber Chem. Technol. 31 (1958) 896",
            "silicone_loss": "Wacker ELASTOSIL R plus 4060/50 MH (rebound 62%), R 865/50 S (69%), ISO 4662",
            "squash_ball": "Lewis, Arnold, Griffiths, Am. J. Phys. 79 (2011) 291, Figs. 4-6 and Table I; "
                           "https://pubs.aip.org/aapt/ajp/article-pdf/79/3/291/13092444/291_1_online.pdf; World Squash "
                           "ball specification 2015 (3.2 +- 0.4 N/mm, 40.0 mm, 24.0 g)",
        },
        "objects": objs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    d = build()
    Path(a.out).write_text(json.dumps(d, indent=1))
    for k, v in d["objects"].items():
        for t in v["squeeze"]:
            print(k, t["speed_mm_s"], "down", t["down"][-1], "up", t["up"][len(t["up"]) // 2], "...")
    print(json.dumps(d["derived"]))
