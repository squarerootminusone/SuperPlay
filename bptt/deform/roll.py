"""Toilet-roll reference: wound tissue (cylindrically orthotropic: soft radially, stiff around and along) on a cardboard
core, by axifem with circumferential harmonics, and contact tests on its surface.

Surface points are (side, meridian node, angle) on the outer cylinder (s1), the two ends (t0, t1) and the core's bore
(s0). The response to a unit inward force at point q, read at point p: C(p, q) = sum_n G_n[m_p, m_q] cos(n (th_p - th_q))
s_n(p) s_n(q), with G_n the inward normal response of harmonic n to a unit inward nodal force and s_n = sinc(n dth / 2)
the angular patch factor of each point.
"""
import numpy as np

from deform.axifem import Solver, iso
from deform.contact import lcp
from deform.shapes import roll as roll_mesh

SIDES = ("s1", "t1", "t0", "s0")


def paper(E_t, E_z, E_r, nu_rt=0.01, nu_rz=0.01, nu_tz=0.3, G_r=None, rho=160.0):
    G_r = 0.3 * E_r if G_r is None else G_r
    return dict(Er=E_r, Ez=E_z, Et=E_t, nu_rz=nu_rz, nu_rt=nu_rt, nu_zt=nu_tz * E_z / E_t, Grz=G_r, Grt=G_r,
                Gzt=np.sqrt(E_t * E_z) / (2 * (1 + nu_tz)), rho=rho)


class RollRef:
    def __init__(self, pap, r_in=0.0204, r_core=0.021, r_out=0.055, half_h=0.05, core_E=3e9, n_max=160, n_paper=14,
                 n_z=50, supported=False, G=None):
        self.r_out, self.half_h = r_out, half_h
        core = iso(core_E, 0.3, 700.0)
        self.b = b = roll_mesh(r_in, r_core, r_out, half_h, pap, core, n_core=1, n_paper=n_paper, n_z=n_z, r_power=1.4)
        self.side_nodes, self.side_normals, self.side_off = {}, {}, {}
        off = 0
        for s in SIDES:
            e = b.edge(s)
            self.side_nodes[s] = e
            self.side_normals[s] = np.stack(b.edge_normals(s), 1)
            self.side_off[s] = off
            off += len(e)
        self.S = off
        nodes = np.concatenate([self.side_nodes[s] for s in SIDES])
        nrm = np.concatenate([self.side_normals[s] for s in SIDES])
        self.mr, self.mz = b.r[nodes], b.z[nodes]
        self.mn = nrm
        F = np.zeros((3 * b.nn, self.S))
        F[3 * nodes, np.arange(self.S)] = -nrm[:, 0]
        F[3 * nodes + 1, np.arange(self.S)] = -nrm[:, 1]
        fixed = b.edge("s0") if supported else None
        self.supported = supported
        self.G = np.zeros((n_max + 1, self.S, self.S)) if G is None else np.asarray(G)
        for n in (range(n_max + 1) if G is None else []):
            U = Solver(b, n, fixed_nodes=fixed).solve(F)
            G = -(U[3 * nodes] * nrm[:, :1] + U[3 * nodes + 1] * nrm[:, 1:])
            self.G[n] = 0.5 * (G + G.T)
        self.n_max = n_max

    # ------------------------------------------------------------------ surface points
    def points(self, h=1e-3, sides=("s1", "t1", "t0")):
        """3D surface points: dict with side index, meridian index (into G), angle, angular patch, position, normal."""
        rows = []
        for s in sides:
            for k, node in enumerate(self.side_nodes[s]):
                m = self.side_off[s] + k
                r = self.mr[m]
                if r < 1e-9:
                    continue
                nt = max(8, int(round(2 * np.pi * r / h)))
                th = 2 * np.pi * (np.arange(nt) + 0.5 * (k % 2)) / nt
                for t in th:
                    rows.append((m, t, 2 * np.pi / nt))
        m = np.array([r[0] for r in rows])
        th = np.array([r[1] for r in rows])
        dth = np.array([r[2] for r in rows])
        r, z = self.mr[m], self.mz[m]
        X = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
        nr, nz = self.mn[m, 0], self.mn[m, 1]
        N = np.stack([nr * np.cos(th), nr * np.sin(th), nz], 1)
        return dict(m=m, th=th, dth=dth, X=X, N=N)

    def C(self, P, I, J=None):
        J = I if J is None else J
        mi, mj = P["m"][I], P["m"][J]
        dth = P["th"][I][:, None] - P["th"][J][None, :]
        out = np.zeros(dth.shape)
        c1, s1 = np.cos(dth), np.sin(dth)
        cn, sn = np.ones_like(dth), np.zeros_like(dth)                 # cos(n dth), sin(n dth) by recurrence
        for n in range(self.n_max + 1):
            si = np.sinc(n * P["dth"][I] / (2 * np.pi))                 # np.sinc(x) = sin(pi x)/(pi x)
            sj = np.sinc(n * P["dth"][J] / (2 * np.pi))
            out += self.G[n][np.ix_(mi, mj)] * cn * si[:, None] * sj[None, :]
            cn, sn = cn * c1 - sn * s1, sn * c1 + cn * s1
        return out


class RollRig:
    """Contact tests: fingertip spheres (radius rf) pushed along their direction toward the roll's axis, plates."""

    def __init__(self, ref, h=1e-3, rf=0.0075):
        self.ref, self.rf = ref, rf
        self.P = ref.points(h)

    def _solve(self, gfun, gdeep, eq=True):
        X = self.P["X"]
        cand = np.where(gdeep(X) < 0.5e-3)[0]
        Cc = self.ref.C(self.P, cand)
        A = None
        if eq and not self.ref.supported:
            Xc, Nc = X[cand], self.P["N"][cand]
            A = np.concatenate([Nc, np.cross(Xc, Nc)], 1)
        return cand, Cc, A

    @staticmethod
    def sphere_gap(cens, rads):
        def g(X):
            out = np.full(len(X), np.inf)
            for c, r in zip(cens, rads):
                out = np.minimum(out, np.linalg.norm(X - c, axis=1) - r)
            return out
        return g

    def finger_centres(self, fingers, deltas, r_probe=None):
        """fingers: (theta, z) on the outer surface; each pressed delta radially inward."""
        rp = self.rf if r_probe is None else r_probe
        return [np.array([(self.ref.r_out + rp - d) * np.cos(t), (self.ref.r_out + rp - d) * np.sin(t), z])
                for (t, z), d in zip(fingers, deltas)]

    def press(self, fingers, deltas_list, r_probe=None, field=0):
        rp = self.rf if r_probe is None else r_probe
        dmax = np.max(np.array(deltas_list), 0)
        cand, Cc, A = self._solve(None, self.sphere_gap(self.finger_centres(fingers, dmax, rp), [rp] * len(fingers)))
        X = self.P["X"][cand]
        own = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in self.finger_centres(fingers, np.zeros(len(fingers)), rp)]), 0)
        rng = np.random.default_rng(0)
        fld = rng.choice(len(self.P["m"]), field, replace=False) if field else None
        out = []
        for deltas in deltas_list:
            cens = self.finger_centres(fingers, deltas, rp)
            g0 = self.sphere_gap(cens, [rp] * len(fingers))(X)
            f, w, _ = lcp(Cc, g0, A, reg=1e-9)
            F = np.array([f[own == k].sum() for k in range(len(fingers))])
            rad = []
            for k, (t, z) in enumerate(fingers):
                act = (own == k) & (f > 0)
                c0 = np.array([self.ref.r_out * np.cos(t), self.ref.r_out * np.sin(t), z])
                rad.append(np.linalg.norm(X[act] - c0, axis=1).max() if act.any() else 0.0)
            bulge = 0.0
            if field:
                u = self.ref.C(self.P, fld, cand) @ f
                bulge = max(0.0, -u.min())
            out.append(dict(F=F, rad=np.array(rad), bulge=bulge, nact=int((f > 0).sum())))
        return out

    def press_at(self, cens_fn, radii, deltas_list):
        """Spheres whose centres are cens_fn(deltas) (a list of points) with the given radii: total force on each, patch
        radius (the largest distance from the sphere's first touch point among loaded points)."""
        dmax = np.max(np.array(deltas_list), 0)
        cand, Cc, A = self._solve(None, self.sphere_gap(cens_fn(dmax), radii))
        X = self.P["X"][cand]
        c0 = cens_fn(np.zeros(len(radii)))
        own = np.argmin(np.stack([np.linalg.norm(X - c, axis=1) for c in c0]), 0)
        out = []
        for deltas in deltas_list:
            g0 = self.sphere_gap(cens_fn(deltas), radii)(X)
            f, w, _ = lcp(Cc, g0, A, reg=1e-9)
            F = np.array([f[own == k].sum() for k in range(len(radii))])
            rad = [np.linalg.norm(X[(own == k) & (f > 0)] - X[(own == k)][np.argmin(g0[own == k])], axis=1).max()
                   if ((own == k) & (f > 0)).any() else 0.0 for k in range(len(radii))]
            out.append(dict(F=F, rad=np.array(rad)))
        return out

    def stiffness(self, fingers, delta0, eps=0.05e-3):
        k = len(fingers)
        sets = []
        for j in range(k):
            for s in (+1, -1):
                d = np.full(k, delta0)
                d[j] += s * eps
                sets.append(d)
        out = self.press(fingers, sets)
        K = np.zeros((k, k))
        for j in range(k):
            K[:, j] = (out[2 * j]["F"] - out[2 * j + 1]["F"]) / (2 * eps)
        return K

    def plates(self, approaches):
        """Two plates normal to x (diametral squeeze), each moved approach/2."""
        res = []
        R = self.ref.r_out
        for d in approaches:
            def g(X, d=d):
                return np.minimum(R - d / 2 - X[:, 0], R - d / 2 + X[:, 0])
            cand, Cc, A = self._solve(None, g)
            f, _, _ = lcp(Cc, g(self.P["X"][cand]), A, reg=1e-9)
            res.append(f[self.P["X"][cand, 0] > 0].sum())
        return np.array(res)
