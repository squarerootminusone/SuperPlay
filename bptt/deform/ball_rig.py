"""Quasi-static squeeze rig of the ball model (6 modes + per-contact soft law), for the deep, rate-dependent fit.

Two steel plates close at a set speed, then open. Modes follow c q' + kappa q + k3 q^3 + air(q) + friction = -sum_i f_i
psi_k(e_i) (backward Euler; friction is the m24 law: a dry force up to floss + eta |spring force| per mode). Contact law
with a plate: F = a d^p up to d1, then a straight line of slope s1 (the shell flattening and turning in under a plate).
The air: isothermal, p V = p0 V0, on the breathing mode, linearised to the reference's air stiffness.

python -m deform.ball_rig --fit
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from deform.ball_model import modes_at

R = 0.02
P0 = 101325.0
# the reference (deform/out/ball_t45_local.json, deform.ball_law): degree compliances and the plate law
C0_RUBBER, C0_AIR, C2_MODE = 5.4895e-09, 4.6979e-09, None
LEWIS = {"slow": dict(v=100 / 60 * 1e-3, down=[(1, 1.0), (2.5, 7.5), (5, 18.3), (7.5, 29.8), (10, 40.7), (12.5, 50.2), (15, 59.4),
                                                (17.5, 69.6), (20, 82.5)],
                      up=[(17.5, 62.6), (15, 50.0), (12.5, 38.7), (10, 28.4), (7.5, 18.4), (5, 9.4), (2.5, 1.7), (1.8, 0.0)],
                      peak=20.0, loss=0.233),
         "fast": dict(v=1000 / 60 * 1e-3, down=[(3, 13.0), (8, 38.5), (13, 60.7), (18, 84.7), (20.5, 103), (22.2, 115)],
                      up=[(20.5, 93), (18, 65.2), (13, 35.0), (8, 14.7), (3, 0.9)], peak=22.2, loss=0.283)}
GATE_MM = 15.0


class Ball:
    def __init__(self, ref_json="deform/out/ball_t45_local.json", plate=(7.878e5, 1.623)):
        d = json.loads(Path(ref_json).read_text())
        c = np.array(d["c"])
        lay = d["reduced_local"]["2"]["layer"]
        lam2 = 6 / R ** 2
        cloc2 = 1 / (lay["k"] + lay["T"] * lam2 + lay["D"] * lam2 ** 2) + lay["cw"]
        k0_rub = R ** 2 / C0_RUBBER
        k0_tot = R ** 2 / c[0]
        self.k_air = k0_tot - k0_rub                               # modal air stiffness at rest
        self.kappa = np.array([k0_rub] + [R ** 2 / (c[2] - cloc2)] * 5)
        self.V0 = 4 / 3 * np.pi * (R - 0.0045) ** 3
        self.beta = np.sqrt(self.k_air / (P0 * self.V0))           # dV / V0 per unit q0 (modal units)
        self.a, self.p = plate

    linear_air = False

    def air(self, q0):
        """Generalised force of the air on the breathing mode (outward positive): p0 V0 beta (1/(1 + s) - 1), s = beta q0
        (linear_air: -k_air q0, what the engine holds as part of the breathing stiffness)."""
        if self.linear_air:
            return -self.k_air * q0
        s = self.beta * q0
        return P0 * self.V0 * self.beta * (1 / max(1 + s, 0.05) - 1)

    def law(self, d, d1, qx=1.0):
        """Plate law a d^p / (1 + (d / d1)^(p - qx)): the reference's power law, bending over to d^qx past d1 as the
        shell flattens and turns in under a plate. Returns force and its derivative."""
        if d <= 0:
            return 0.0, 0.0
        a, p = self.a, self.p
        r = (d / d1) ** (p - qx)
        g = 1 + r
        f = a * d ** p / g
        df = f * (p / d - (p - qx) * r / (d * g))
        return f, df


def run(ball, prm, v, peak_mm, h=None, n_up=True):
    """Plate force against total approach for one load-unload cycle at speed v (m/s). prm: d1, s1, k3, c0, c2, eta, floss."""
    d1, qx, k3, c0, c2, eta, floss = prm
    air_scale = 1.0
    E = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    Psi = modes_at(E)                                              # (6, 2)
    act = [0, 3]                                                   # breathing and Y20 (the rest stay 0 by symmetry)
    P = Psi[act]
    kap = ball.kappa[act]
    k3v = np.array([0.0, k3])
    cv = np.array([c0, c2])
    h = h or 0.1e-3 / v                                            # 0.1 mm per step
    peak = peak_mm * 1e-3
    q = np.zeros(2)
    out = []
    t_path = list(np.arange(0, peak + 1e-12, v * h)) + (list(np.arange(peak, -1e-12, -v * h)) if n_up else [])
    for k, D in enumerate(t_path):
        qp = q.copy()

        def forces(q):
            u = P.T @ q
            fd = [ball.law(x, d1, qx) for x in D / 2 + u]
            f = np.array([x[0] for x in fd])
            df = np.array([x[1] for x in fd])
            spring = kap * q + k3v * q ** 3
            Q = -(P @ f) + np.array([air_scale * ball.air(q[0]), 0.0])
            res = Q - spring - cv * (q - qp) / h
            J = -(P * df[None, :]) @ P.T - np.diag(kap + 3 * k3v * q ** 2 + cv / h)
            J[0, 0] += -ball.k_air if ball.linear_air else -air_scale * P0 * ball.V0 * ball.beta ** 2 / max(1 + ball.beta * q[0], 0.05) ** 2
            lim = floss + eta * np.abs(spring)
            dlim = eta * np.sign(spring) * (kap + 3 * k3v * q ** 2)
            return res, J, lim, dlim

        res0, _, lim0, _ = forces(qp)
        stick = np.abs(res0) <= lim0                              # the dry friction holds each mode at its start
        for _outer in range(6):
            sgn = np.sign(res0)
            q = qp.copy()
            sl = ~stick
            for _ in range(40):
                if not sl.any():
                    break
                res, J, lim, dlim = forces(q)
                G = res[sl] - sgn[sl] * lim[sl]
                if np.max(np.abs(G)) < 1e-10:
                    break
                Js = J[np.ix_(sl, sl)] - np.diag(sgn[sl] * dlim[sl])
                q[sl] = q[sl] + np.linalg.solve(Js, -G)
            res, _, lim, _ = forces(q)
            moved_back = sl & ((q - qp) * sgn < 0)                # a slipping mode that moved against its force sticks
            held_over = stick & (np.abs(res) > lim * (1 + 1e-9) + 1e-12)
            if not moved_back.any() and not held_over.any():
                break
            stick = (stick & ~held_over) | moved_back
            res0 = np.where(held_over, res, res0)
        u = P.T @ q
        f0 = ball.law(D / 2 + u[0], d1, qx)[0]
        out.append((D * 1e3, f0, k <= len(t_path) // 2 if n_up else True))
    return out


def loss_fraction(curve):
    D = np.array([c[0] for c in curve])
    F = np.array([c[1] for c in curve])
    i = int(np.argmax(D))
    w_load = np.trapezoid(F[:i + 1], D[:i + 1])
    w_un = -np.trapezoid(F[i:], D[i:])
    return 1 - w_un / max(w_load, 1e-12)


def compare(curve, ref, gate=GATE_MM):
    D = np.array([c[0] for c in curve])
    F = np.array([c[1] for c in curve])
    i = int(np.argmax(D))
    dl, fl = D[:i + 1], F[:i + 1]
    pts = [(x, y) for x, y in ref["down"] if x <= gate + 1e-9 and y >= 0.1 * max(yy for xx, yy in ref["down"] if xx <= gate)]
    err = [np.interp(x, dl, fl) / y - 1 for x, y in pts]
    return np.array(err), loss_fraction(curve)


def objective(x, ball):
    prm = decode(x)
    e = 0.0
    for name, ref in LEWIS.items():
        off = 2.0 if name == "fast" else 0.0              # Lewis's fast curve counts from 2 mm (first load)
        curve = run(ball, prm, ref["v"], ref["peak"])
        curve = [(c[0], c[1], c[2]) for c in curve]
        err, loss = compare(curve, ref)
        e += np.mean(err ** 2) + 0.25 * (loss / ref["loss"] - 1) ** 2
    return e


def decode(x):
    d1, qx, c, eta = np.exp(x)
    return d1, qx, 0.0, c, c, min(eta, 0.9), 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--out", default="deform/out/ball_rig_fit.json")
    ap.add_argument("--linear_air", action="store_true")
    ap.add_argument("--start", default="", help="json of a previous fit to start from")
    a = ap.parse_args()
    ball = Ball()
    ball.linear_air = a.linear_air
    x0 = np.log([5e-3, 0.8, 1800.0, 0.27])
    if a.start:
        pr = json.loads(Path(a.start).read_text())["params"]
        x0 = np.log([pr["d1"], pr["qx"], pr["c0"], pr["eta"]])
    if a.fit:
        r = minimize(objective, x0, args=(ball,), method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-3, fatol=1e-6))
        x0 = r.x
        print("fit", r.fun, r.nit)
    prm = decode(x0)
    res = {}
    for name, ref in LEWIS.items():
        curve = run(ball, prm, ref["v"], ref["peak"])
        err, loss = compare(curve, ref)
        res[name] = dict(err=err.tolist(), loss=loss, loss_ref=ref["loss"])
        D = np.array([c[0] for c in curve])
        F = np.array([c[1] for c in curve])
        i = int(np.argmax(D))
        print(f"{name}: force err to {GATE_MM} mm {np.round(err * 100, 1)}%  loop loss {loss:.3f} (Lewis {ref['loss']})  "
              f"F at 5/10/15 mm {np.round(np.interp([5, 10, 15], D[:i + 1], F[:i + 1]), 1)} N")
    print("params d1 %.3g m  qx %.3g  k3 %.4g  c0 %.4g  c2 %.4g  eta %.3f  floss %.4g" % prm)
    Path(a.out).write_text(json.dumps(dict(params=dict(zip(["d1", "qx", "k3", "c0", "c2", "eta", "floss"], map(float, prm))),
                                           kappa=ball.kappa.tolist(), k_air=ball.k_air, plate=[ball.a, ball.p], res=res),
                                      indent=1))


if __name__ == "__main__":
    main()
