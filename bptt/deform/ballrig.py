"""Contact tests on the ball from its degree compliances c_l: plates, a fingertip pinch, a thumb-and-two-finger grip.

The surface is a Fibonacci point set (spacing h); each point carries a cap of its area. Fingertips are rigid spheres
(radius rf) pushed toward the centre; plates are half-spaces. The ball is free: its translation w comes out of the LCP
(normal forces on a sphere have no moment). A model is any degree-compliance array (the reference, or a reduced model's
spectrum), so the same tests compare them.
"""
import numpy as np

from deform.ball import kernel, legendre, cap_factor
from deform.contact import lcp


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


class Rig:
    def __init__(self, c, R, h=0.4e-3, rf=0.0075):
        self.c, self.R, self.rf = np.asarray(c, float), R, rf
        self.n = int(round(4 * np.pi * R * R / (h * h)))
        self.X = fib_sphere(self.n)
        self.beta = np.arccos(1 - 2 / self.n)

    def C(self, I, J=None):
        J = I if J is None else J
        cosg = np.clip(self.X[I] @ self.X[J].T, -1, 1)
        return kernel(self.c, np.arccos(cosg), self.beta) / (4 * np.pi * self.R ** 2)

    def solve(self, gap_fn, depth_max_gap, extra_cand=None):
        """gap_fn(points) -> initial gaps (m); candidates: points whose gap at the deepest setting is < 0.3 mm."""
        g_deep = depth_max_gap(self.R * self.X)
        cand = np.where(g_deep < 0.3e-3)[0]
        Cc = self.C(cand)
        A = self.X[cand]                                               # outward normals; equilibrium sum f n = 0
        return cand, Cc, A

    # ------------------------------------------------------------------ indenters
    def finger_gap(self, dirs, deltas):
        """Gaps of the surface points to fingertip spheres along unit dirs, each pressed delta toward the centre."""
        def g(P):
            out = np.full(len(P), np.inf)
            for e, d in zip(dirs, deltas):
                cen = (self.R + self.rf - d) * np.asarray(e)
                out = np.minimum(out, np.linalg.norm(P - cen, axis=1) - self.rf)
            return out
        return g

    def press(self, dirs, deltas_list, field=0, finger_normals=False, held=False):
        """Solve each deltas setting; returns per setting: finger forces (N), patch radii (m), max outward normal
        displacement on `field` random surface points (m, the bulge; 0 = skipped), translation w."""
        dirs = [np.asarray(e, float) / np.linalg.norm(e) for e in dirs]
        dmax = np.max(np.array(deltas_list), 0)
        cand, Cc, A = self.solve(None, self.finger_gap(dirs, dmax))
        P = self.R * self.X[cand]
        own = np.argmin(np.stack([np.linalg.norm(P - (self.R + self.rf) * e, axis=1) for e in dirs]), 0)
        if finger_normals:
            # the gap's change under a rigid shift w is u . w, u the unit vector from the fingertip centre to the point
            # (exact to first order; the ball normal alone misses the tangential term of a curved indenter), and the
            # forces act along the same directions (virtual work)
            cen = np.array([(self.R + self.rf - d) * e for e, d in zip(dirs, dmax)])[own]
            A = (cen - P) / np.linalg.norm(cen - P, axis=1)[:, None]
        out = []
        rng = np.random.default_rng(0)
        fld = rng.choice(self.n, field, replace=False) if field else None
        for deltas in deltas_list:
            g0 = self.finger_gap(dirs, deltas)(P)
            f, w, _ = lcp(Cc, g0, None if held else A, reg=1e-9)
            F = np.array([f[own == k].sum() for k in range(len(dirs))])
            rad = []
            for k, e in enumerate(dirs):
                act = (own == k) & (f > 0)
                rad.append(self.R * np.arccos(np.clip(self.X[cand[act]] @ e, -1, 1)).max() if act.any() else 0.0)
            bulge = 0.0
            if field:
                u = self.C(fld, cand) @ f                              # inward
                bulge = max(0.0, -u.min())
            out.append(dict(F=F, rad=np.array(rad), bulge=bulge, w=w, nact=int((f > 0).sum())))
        return out

    def plates(self, approaches):
        """Two plates normal to z, each moved approach/2 toward the centre; total force vs total approach."""
        res = []
        for d in approaches:
            def g(P, d=d):
                return np.minimum(self.R - d / 2 - P[:, 2], self.R - d / 2 + P[:, 2])
            cand, Cc, A = self.solve(None, g)
            f, w, _ = lcp(Cc, g(self.R * self.X[cand]), A, reg=1e-9)
            top = self.X[cand, 2] > 0
            res.append(f[top].sum())
        return np.array(res)

    def stiffness(self, dirs, delta0, eps=0.05e-3, finger_normals=False, held=False):
        """Finger stiffness matrix dF_i / d delta_j at all fingers pressed delta0 (central differences)."""
        k = len(dirs)
        sets = []
        for j in range(k):
            for s in (+1, -1):
                d = np.full(k, delta0)
                d[j] += s * eps
                sets.append(d)
        out = self.press(dirs, sets, finger_normals=finger_normals, held=held)
        K = np.zeros((k, k))
        for j in range(k):
            K[:, j] = (out[2 * j]["F"] - out[2 * j + 1]["F"]) / (2 * eps)
        return K


def tripod(psi):
    """Thumb at -z, two fingers at +-psi/2 from +z in the xz plane."""
    return [(0, 0, -1), (np.sin(psi / 2), 0, np.cos(psi / 2)), (-np.sin(psi / 2), 0, np.cos(psi / 2))]
