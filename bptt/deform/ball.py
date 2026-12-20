"""Squash ball reference: a thick rubber spherical shell with the air sealed inside (isothermal), by axifem (n = 0).

A spherical body answers a degree-l normal pressure P_l(cos a) with a degree-l normal displacement c_l P_l(cos a), so
the compliances c_l (inward displacement per unit inward pressure) give every normal-load response: a unit force spread
over a cap of angular radius b at x_j moves x_i inward by sum_l c_l s_l(b) (2l+1)/(4 pi R^2) P_l(x_i . x_j / R^2), with
s_l(b) = (P_{l-1}(cos b) - P_{l+1}(cos b)) / ((2l+1)(1 - cos b)) the cap's Legendre factor. Air stiffens l = 0 only.
"""
import numpy as np

from deform.axifem import Solver, iso
from deform.shapes import sphere_shell

P_ATM = 101325.0


def legendre(lmax, x):
    """P_0..P_lmax at x (array): shape (lmax + 1,) + x.shape."""
    x = np.asarray(x, float)
    P = np.empty((lmax + 1,) + x.shape)
    P[0] = 1.0
    if lmax:
        P[1] = x
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * x * P[l] - l * P[l - 1]) / (l + 1)
    return P


def cap_factor(lmax, beta):
    if beta <= 0:
        return np.ones(lmax + 1)
    P = legendre(lmax + 1, np.cos(beta))
    s = np.ones(lmax + 1)
    l = np.arange(1, lmax + 1)
    s[1:] = (P[l - 1] - P[l + 1]) / ((2 * l + 1) * (1 - np.cos(beta)))
    return s


def shell(R, t, E, nu, rho, n_wall=12, n_arc=720, wall_power=1.6):
    return sphere_shell(R, R - t, iso(E, nu, rho), n_wall=n_wall, n_arc=n_arc, wall_power=wall_power)


def air_vector(b, R, t):
    """a with a' U = the cavity's volume increase (inner side s0, normals out of the rubber point into the cavity)."""
    ei = b.edge("s0")
    W = b.edge_weights("s0")
    nr, nz = b.edge_normals("s0")
    a = np.zeros(3 * b.nn)
    a[3 * ei] = -2 * np.pi * W * nr
    a[3 * ei + 1] = -2 * np.pi * W * nz
    return a


def compliances(R, t, E, nu, rho, P0=P_ATM, lmax=250, n_wall=12, n_arc=720, air=True, check=False, wall_power=1.6):
    """c_0..c_lmax (m/Pa; c_1 from inertia relief) and the largest non-degree-l residual (relative)."""
    b = shell(R, t, E, nu, rho, n_wall, n_arc, wall_power)
    extra = None
    if air:
        V0 = 4 / 3 * np.pi * (R - t) ** 3
        extra = (P0 / V0, air_vector(b, R, t))
    sol = Solver(b, 0, extra=extra)
    eo = b.edge("s1")
    W = b.edge_weights("s1")
    nr, nz = b.edge_normals("s1")
    al = np.arctan2(b.r[eo], b.z[eo])
    P = legendre(lmax, np.cos(al))                                   # (l, nodes)
    F = np.zeros((3 * b.nn, lmax + 1))
    F[3 * eo] = (-2 * np.pi * W * nr)[:, None] * P.T
    F[3 * eo + 1] = (-2 * np.pi * W * nz)[:, None] * P.T
    U = sol.solve(F)
    d = -(U[3 * eo] * nr[:, None] + U[3 * eo + 1] * nz[:, None])      # (nodes, l)
    # projection on P_l: (2l+1)/2 int d P_l sin a da (trapezoid on the node grid)
    wq = np.zeros(len(al))
    da = np.diff(al)
    wq[:-1] += da / 2
    wq[1:] += da / 2
    wq *= np.sin(al)
    c = np.array([(2 * l + 1) / 2 * np.sum(wq * d[:, l] * P[l]) for l in range(lmax + 1)])
    res = 0.0
    if check:
        for l in range(lmax + 1):
            r = d[:, l] - c[l] * P[l]
            res = max(res, np.abs(r).max() / max(np.abs(c[l]), 1e-30))
    return c, res, b


def kernel(c, gamma, beta, l_skip=(1,)):
    """Inward normal displacement at angular distance gamma per unit force spread over a cap of radius beta (both the
    load and the receiving point averaged over such caps), R folded into c via the caller's 1 / (4 pi R^2)."""
    lmax = len(c) - 1
    s = cap_factor(lmax, beta) ** 2
    w = c * s * (2 * np.arange(lmax + 1) + 1)
    for l in l_skip:
        w[l] = 0.0
    P = legendre(lmax, np.cos(gamma))
    return np.tensordot(w, P, axes=(0, 0))
