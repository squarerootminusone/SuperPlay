"""Frictionless small-strain contact against rigid indenters: the linear complementarity problem of a compliance matrix.

Unknowns: compressive nodal forces f >= 0 (pushing the body inward along -n_i) and, when A is given, the body's rigid
displacement w (A' f = 0 is equilibrium; A w the rigid motion's outward normal displacement at each node). Gaps after
loading: g = g0 + C f - A w >= 0, f g = 0. C is the inward normal displacement per unit inward force.

Block principal pivoting (all infeasible indices swap at once), falling back to single swaps if it cycles.
"""
import numpy as np


def _kkt(C, g0, A, S, reg, scale):
    m = len(S)
    nA = 0 if A is None else A.shape[1]
    Kk = np.zeros((m + nA, m + nA))
    Kk[:m, :m] = C[np.ix_(S, S)]
    rhs = np.zeros(m + nA)
    rhs[:m] = -g0[S]
    if nA:
        Kk[:m, m:] = -A[S]
        Kk[m:, :m] = A[S].T
        Kk[m:, m:] = -reg * scale * np.eye(nA)
    try:
        x = np.linalg.solve(Kk, rhs)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(Kk, rhs, rcond=None)[0]
    return x[:m], x[m:]


def lcp(C, g0, A=None, reg=1e-12, tol=1e-10, it=300):
    n = len(g0)
    nA = 0 if A is None else A.shape[1]
    scale = max(np.abs(np.diag(C)).max(), 1e-30)
    act = g0 < 0
    if nA and not act.any():
        act[np.argmin(g0)] = True
    best, single = None, False
    for k in range(it):
        S = np.where(act)[0]
        f = np.zeros(n)
        w = np.zeros(nA)
        if len(S):
            fS, w = _kkt(C, g0, A, S, reg, scale)
            f[S] = fS
        g = g0 + C @ f - (A @ w if nA else 0)
        bad_f = act & (f < -tol * scale)
        bad_g = (~act) & (g < -tol * scale * 1e-3 - 1e-15)
        nbad = int(bad_f.sum() + bad_g.sum())
        if nbad == 0:
            return f, w, g
        if best is None or nbad < best:
            best, stall = nbad, 0
        else:
            stall += 1
            if stall > 3:
                single = True
        if single:
            # one swap: the worst violation
            cand_f = np.where(bad_f)[0]
            cand_g = np.where(bad_g)[0]
            vf = f[cand_f] / scale if len(cand_f) else np.array([])
            vg = g[cand_g] if len(cand_g) else np.array([])
            if len(cand_f) and (not len(cand_g) or vf.min() * scale < vg.min() * 1e3):
                act[cand_f[np.argmin(vf)]] = False
            else:
                act[cand_g[np.argmin(vg)]] = True
        else:
            act[bad_f] = False
            act[bad_g] = True
    raise RuntimeError("lcp did not converge")
