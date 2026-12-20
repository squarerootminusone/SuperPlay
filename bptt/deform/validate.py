"""Textbook checks of axifem: Lame sphere and tube (n = 0), thin ring under cos(n th) pressure (n = 2, 3), Hertz."""
import sys

import numpy as np

from deform.axifem import Solver, iso
from deform.contact import lcp
from deform.shapes import roll, sphere_shell


def edge_force(body, side, p, c_n):
    """Generalised forces of an inward pressure p(node) on a side, angular factor c_n."""
    e = body.edge(side)
    W = body.edge_weights(side)
    nr, nz = body.edge_normals(side)
    F = np.zeros(3 * body.nn)
    F[3 * e] = -c_n * W * p * nr
    F[3 * e + 1] = -c_n * W * p * nz
    return F, e, nr, nz


def lame_sphere(nu):
    E, R, ri = 1e6, 0.02, 0.015
    b = sphere_shell(R, ri, iso(E, nu, 1000.0), n_wall=4, n_arc=120)
    F, e, nr, nz = edge_force(b, "s1", np.ones(b.Nt), 2 * np.pi)
    U = Solver(b, 0).solve(F)[:, 0]
    un = U[3 * e] * nr + U[3 * e + 1] * nz
    a3, b3 = ri ** 3, R ** 3
    ex = (-b3 / (b3 - a3)) * (1 - 2 * nu) * R / E + (-a3 * b3 / (b3 - a3)) * (1 + nu) / (2 * E * R * R)
    return un.mean(), un.std(), ex


def lame_tube(nu):
    E = 1e6
    m = iso(E, nu, 1000.0)
    b = roll(0.020, 0.021, 0.055, 0.05, m, m, n_core=1, n_paper=6, n_z=10)
    F, e, nr, nz = edge_force(b, "s1", np.ones(b.Nt), 2 * np.pi)
    U = Solver(b, 0).solve(F)[:, 0]
    a2, b2 = 0.02 ** 2, 0.055 ** 2
    ex = (1 - nu) * (-b2) * 0.055 / (E * (b2 - a2)) + (1 + nu) * (-1) * a2 * b2 / (E * (b2 - a2) * 0.055)
    ur = U[3 * e]
    return ur.mean(), ur.std(), ex


def thin_ring(n):
    E, t, Ro = 1e6, 0.001, 0.05
    m = iso(E, 0.0, 1000.0)
    b = roll(Ro - t, Ro - t / 2, Ro, 0.1, m, m, n_core=1, n_paper=1, n_z=20)
    F, e, nr, nz = edge_force(b, "s1", np.ones(b.Nt), np.pi)
    U = Solver(b, n).solve(F)[:, 0]
    w = -U[3 * e]
    Rm, I = Ro - t / 2, t ** 3 / 12
    ex = Ro * Rm ** 3 / (E * I * (n * n - 1) ** 2)
    return w.mean(), w.std(), ex


def hertz(nu=0.3):
    E, R, ri, Ri = 1e6, 0.02, 0.005, 0.0075
    b = sphere_shell(R, ri, iso(E, nu, 1000.0), n_wall=20, n_arc=480, wall_power=1.8)
    sol = Solver(b, 0)
    e = b.edge("s1")
    nr, nz = b.edge_normals("s1")
    alpha = np.arctan2(b.r[e], b.z[e])
    cand = np.where(alpha < 0.12)[0]
    F = np.zeros((3 * b.nn, len(cand)))
    for k, c in enumerate(cand):
        F[3 * e[c], k] = -nr[c]
        F[3 * e[c] + 1, k] = -nz[c]
    U = sol.solve(F)
    C = -(U[3 * e[cand]] * nr[cand, None] + U[3 * e[cand] + 1] * nz[cand, None])
    C = 0.5 * (C + C.T)
    Reff = 1 / (1 / Ri + 1 / R)
    Es = E / (1 - nu * nu)
    out = []
    for d in (0.02e-3, 0.05e-3, 0.1e-3):
        cz = R + Ri - d
        x, z = b.r[e[cand]], b.z[e[cand]]
        g0 = np.hypot(x, z - cz) - Ri
        f, _, _ = lcp(C, g0)
        Fh = 4 / 3 * Es * np.sqrt(Reff) * d ** 1.5
        act = cand[f > 0]
        a_fe = R * alpha[act].max() if len(act) else 0.0
        out.append((d, f.sum(), Fh, a_fe, np.sqrt(Reff * d)))
    return out


if __name__ == "__main__":
    ok = True
    for nu in (0.3, 0.49):
        m, s, ex = lame_sphere(nu)
        print(f"Lame sphere nu={nu}: u(R) {m:.6e} (spread {s:.1e}) exact {ex:.6e}  err {m / ex - 1:+.2e}")
        ok &= abs(m / ex - 1) < 1e-3
        m, s, ex = lame_tube(nu)
        print(f"Lame tube   nu={nu}: u(b) {m:.6e} (spread {s:.1e}) exact {ex:.6e}  err {m / ex - 1:+.2e}")
        ok &= abs(m / ex - 1) < 1e-3
    for n in (2, 3):
        m, s, ex = thin_ring(n)
        print(f"thin ring n={n}: w {m:.6e} (spread {s:.1e}) ring theory {ex:.6e}  err {m / ex - 1:+.2e}")
        ok &= abs(m / ex - 1) < 0.02
    for d, F, Fh, a, ah in hertz():
        print(f"Hertz d={d * 1e3:.2f} mm: F {F:.5f} N  Hertz {Fh:.5f}  err {F / Fh - 1:+.3f}   a {a * 1e3:.3f} mm  Hertz {ah * 1e3:.3f}")
        ok &= abs(F / Fh - 1) < 0.06
    print("ALL OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
