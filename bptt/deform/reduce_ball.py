"""The ball's reduced model in spectral form: shape modes up to degree L plus a local layer, against the reference.

Local layer: a skin on springs k (per area) with neighbour coupling T (a membrane), compliance 1 / (k + T lam_l), with
lam_l = l (l + 1) / R^2; its kernel is positive everywhere, so it only dents inward under contact. Modes: degree l <= L
(2 l + 1 shapes each, l = 1 is rigid), each with compliance c_l - 1 / (k + T lam_l) so that l <= L is exact.
"""
import numpy as np

from deform.ball import cap_factor


def local_spectrum(k, T, R, lmax, cw=0.0):
    """Membrane on springs (k, T) in series with a skin of flat compliance cw (per-node contact softness)."""
    l = np.arange(lmax + 1)
    return 1.0 / (k + T * l * (l + 1) / R ** 2) + cw


def fit_local(c, R, L, beta_patch, lfit=150, skin=True, n=90):
    """k, T (and cw) minimising the patch-weighted log error of the local spectrum over L < l <= lfit, with every
    mode's compliance c_l - c_loc(l) >= 0 for l <= L (grid search). Returns k, T, cw, rms log error."""
    l = np.arange(len(c))
    sel = (l > L) & (l <= lfit)
    low = np.array([0] + list(range(2, L + 1)), int)
    w = ((2 * l + 1) * cap_factor(len(c) - 1, beta_patch) ** 2 * c)[sel]
    w = w / w.sum()
    lam = (l * (l + 1) / R ** 2)
    lc = np.log(c[sel])
    c_ref = c[sel]
    K = np.exp(np.linspace(np.log(1 / c_ref.max()) - 6, np.log(1 / c_ref.min()) + 4, n))
    T = np.exp(np.linspace(np.log(1 / (c_ref.max() * lam[sel].max())) - 4, np.log(1 / (c_ref.min() * lam[sel].min())) + 6, n))
    CW = np.concatenate([[0.0], np.exp(np.linspace(np.log(c_ref.min()) - 3, np.log(c_ref.max()), n - 1))]) if skin else np.zeros(1)
    best = (np.inf, None, None, None)
    for cw in CW:
        m = 1 / (K[:, None, None] + T[None, :, None] * lam[sel][None, None]) + cw          # (nk, nt, l)
        e = np.sum(w * (np.log(m) - lc) ** 2, -1)
        ml = 1 / (K[:, None, None] + T[None, :, None] * lam[low][None, None]) + cw
        ok = np.all(ml <= c[low][None, None], -1)
        e = np.where(ok, e, np.inf)
        i = np.unravel_index(np.argmin(e), e.shape)
        if e[i] < best[0]:
            best = (e[i], K[i[0]], T[i[1]], cw)
    return best[1], best[2], best[3], np.sqrt(best[0])


def reduced_spectrum(c, R, L, k, T, cw=0.0):
    """The reduced model's total degree compliance: exact for l <= L, the local layer above."""
    cl = local_spectrum(k, T, R, len(c) - 1, cw)
    out = cl.copy()
    out[:L + 1] = c[:L + 1]
    modal = c[:L + 1] - cl[:L + 1]
    return out, modal
