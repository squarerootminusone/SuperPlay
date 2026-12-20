"""The roll's reduced model per circumferential harmonic: a surface layer plus shape modes, against the reference G_n.

Layer on the surface's normal displacement w (per unit area: springs k, membrane tensions T_m along the meridian and
T_t around, bending D), in series with a skin of stiffness kappa per area (per-node contact softness). For harmonic n
its stiffness on the meridian nodes is c_n [k W + T_m L + T_t n^2 W / r^2 + D B_n] (c_0 = 2 pi, else pi; W the nodes'
r ds weights, L the meridian Laplacian with weight r, B_n the discrete biharmonic), so the layer's harmonic compliance is
its inverse plus diag(1 / (c_n kappa W)). Modes: harmonics n <= n_modes keep the top K eigenvectors (W-weighted) of the
residual G_n - layer_n; each counts once for n = 0 and twice (cos, sin) above.
"""
import numpy as np
from scipy.optimize import minimize

SIDES = ("s1", "t1", "t0", "s0")


def chains(ref):
    """Meridian node chains per side (indices into G) and each node's r ds weight."""
    W = np.zeros(ref.S)
    L = np.zeros((ref.S, ref.S))
    for s in SIDES:
        o, n = ref.side_off[s], len(ref.side_nodes[s])
        idx = np.arange(o, o + n)
        r, z = ref.mr[idx], ref.mz[idx]
        ds = np.hypot(np.diff(r), np.diff(z))
        rb = 0.5 * (r[1:] + r[:-1])
        w = np.zeros(n)
        w[:-1] += 0.5 * ds * rb
        w[1:] += 0.5 * ds * rb
        W[idx] = w
        for j in range(n - 1):
            a, b = idx[j], idx[j + 1]
            g = rb[j] / ds[j]
            L[a, a] += g
            L[b, b] += g
            L[a, b] -= g
            L[b, a] -= g
    return W, L


class Layer:
    def __init__(self, ref):
        self.ref = ref
        self.W, self.L = chains(ref)
        self.r = np.maximum(ref.mr, 1e-4)

    def compliance(self, n, k, Tm, Tt, D, kappa):
        cn = 2 * np.pi if n == 0 else np.pi
        W = self.W
        Wr = np.diag(W * n * n / self.r ** 2)
        A = self.L + Wr
        B = A.T @ (A / np.maximum(W, 1e-12)[:, None])
        K = cn * (np.diag(k * W) + Tm * self.L + Tt * Wr + D * B)
        C = np.linalg.inv(K) if k > 0 else np.zeros_like(K)            # no springs: the skin alone
        if kappa > 0:
            C = C + np.diag(1.0 / (cn * kappa * np.maximum(W, 1e-12)))
        return C


def patch_weights(ref, patch=5e-3):
    n = np.arange(ref.n_max + 1)
    return np.sinc(n * patch / ref.r_out / (2 * np.pi)) ** 2


def fit_layer(ref, n_modes, x0=None, iters=400):
    """Layer parameters minimising the W-weighted relative error of the harmonic compliances above n_modes (patch
    weighted), with the layer no softer than the reference where modes take over (its residual's negative part
    penalised)."""
    lay = Layer(ref)
    sw = np.sqrt(lay.W)
    pw = patch_weights(ref)
    Gw = [sw[:, None] * ref.G[n] * sw[None, :] for n in range(ref.n_max + 1)]
    norms = [np.linalg.norm(g) for g in Gw]
    ns = list(range(0, 21)) + list(range(22, ref.n_max + 1, 3))

    def obj(x):
        k, Tm, Tt, D, kap = np.exp(x)
        e = 0.0
        for n in ns:
            Cl = sw[:, None] * lay.compliance(n, k, Tm, Tt, D, kap) * sw[None, :]
            R = Gw[n] - Cl
            if n > n_modes:
                e += pw[n] * (np.linalg.norm(R) / norms[n]) ** 2
            else:
                ev = np.linalg.eigvalsh(0.5 * (R + R.T))
                e += 10 * pw[n] * (np.sum(np.minimum(ev, 0) ** 2) / norms[n] ** 2)
        return e / sum(pw[n] for n in ns)

    if x0 is None:
        Er = ref.G.shape  # unused; a scale guess from the n_max compliance
        g = np.median(np.diag(ref.G[ref.n_max])) * np.pi * np.median(lay.W)
        x0 = np.log([1.0 / g, 1.0, 1.0, 1e-4, 1.0 / g])
    r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=iters, xatol=1e-3, fatol=1e-6))
    return np.exp(r.x), float(r.fun), lay


def reduced_G(ref, lay, prm, n_modes, K):
    """Reduced harmonic compliances and the mode count."""
    k, Tm, Tt, D, kap = prm
    sw = np.sqrt(lay.W)
    G = np.zeros_like(ref.G)
    count = 0
    for n in range(ref.n_max + 1):
        Cl = lay.compliance(n, k, Tm, Tt, D, kap)
        G[n] = Cl
        if n <= n_modes and K > 0:
            R = sw[:, None] * (ref.G[n] - Cl) * sw[None, :]
            ev, V = np.linalg.eigh(0.5 * (R + R.T))
            top = np.argsort(ev)[::-1][:K]
            top = top[ev[top] > 0]
            for j in top:
                phi = V[:, j] / sw
                G[n] += ev[j] * np.outer(phi, phi)
                count += 1 if n == 0 else 2
    return G, count


class ReducedRoll:
    """A RollRef stand-in with the reduced harmonic compliances (for RollRig)."""

    def __init__(self, ref, G):
        for a in ("r_out", "half_h", "side_nodes", "side_normals", "side_off", "S", "mr", "mz", "mn", "supported", "n_max"):
            setattr(self, a, getattr(ref, a))
        self.G = G

    points = None


def _bind():
    from deform.roll import RollRef
    ReducedRoll.points = RollRef.points
    ReducedRoll.C = RollRef.C


_bind()
