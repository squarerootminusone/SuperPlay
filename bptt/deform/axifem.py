"""Bodies of revolution by finite elements with circumferential harmonics (semi-analytical FE), small strain.

Displacement u_r = U_r(r, z) cos(n th), u_z = U_z(r, z) cos(n th), u_th = U_th(r, z) sin(n th): one 2D problem in the
(r, z) section per harmonic n, exact for an axisymmetric body under any load (the loads' Fourier series). 9-node
quadrilaterals on a structured grid (s, t) mapped to (r, z), 3 x 3 Gauss points. Materials are cylindrically
orthotropic (axes r, th, z) or isotropic. SI units.

Generalised forces: with u = sum_n U_n cos(n th), the energy is sum_n 1/2 U_n' K_n U_n - F_n' U_n, K_n = pi int B'DB r
(2 pi for n = 0), and a load q(s, th) = p(s) Theta(th) gives F_n = c_n(Theta) int p N r ds with c_0 = int Theta dth,
c_n = int Theta cos(n th) dth (a uniform patch of angle w: c_n = w sinc(n w / 2)); a point force P at th = 0 on node k
gives F_n = P e_k for every n.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

GP = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
GW = np.array([5 / 9, 8 / 9, 5 / 9])


def _L(x):
    return np.stack([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2], -1)


def _dL(x):
    return np.stack([x - 0.5, -2 * x, x + 0.5], -1)


def iso(E, nu, rho):
    return dict(Er=E, Ez=E, Et=E, nu_rz=nu, nu_rt=nu, nu_zt=nu, Grz=E / (2 * (1 + nu)), Grt=E / (2 * (1 + nu)),
                Gzt=E / (2 * (1 + nu)), rho=rho)


def D_matrix(m):
    """6 x 6 stiffness for strains (rr, zz, tt, rz, rt, zt); nu_ij = -eps_j / eps_i under stress along i."""
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / m["Er"], 1 / m["Ez"], 1 / m["Et"]
    S[0, 1] = S[1, 0] = -m["nu_rz"] / m["Er"]
    S[0, 2] = S[2, 0] = -m["nu_rt"] / m["Er"]
    S[1, 2] = S[2, 1] = -m["nu_zt"] / m["Ez"]
    S[3, 3], S[4, 4], S[5, 5] = 1 / m["Grz"], 1 / m["Grt"], 1 / m["Gzt"]
    return np.linalg.inv(S)


@dataclass
class Body:
    """A structured 9-node mesh: s (2 ns + 1 values), t (2 nt + 1 values), mapf(S, T) -> (r, z); mat(si, ti) -> material
    index per element (element indices along s and t); mats a list of material dicts."""
    s: np.ndarray
    t: np.ndarray
    mapf: object
    mats: list
    mat: object = None
    fix_axis: bool = False          # nodes at r = 0 (the ball's poles)
    _cache: dict = field(default_factory=dict)

    def __post_init__(self):
        S, T = np.meshgrid(self.s, self.t, indexing="ij")
        self.R, self.Z = self.mapf(S, T)
        self.Ns, self.Nt = S.shape
        self.nn = self.Ns * self.Nt
        es, et = (self.Ns - 1) // 2, (self.Nt - 1) // 2
        idx = np.arange(self.nn).reshape(self.Ns, self.Nt)
        A, B = np.meshgrid(np.arange(es), np.arange(et), indexing="ij")
        A, B = A.ravel(), B.ravel()
        self.conn = np.stack([idx[2 * A + i, 2 * B + j] for i in range(3) for j in range(3)], 1)   # (ne, 9)
        self.ea, self.eb = A, B
        mi = np.zeros(len(A), int) if self.mat is None else np.array([self.mat(a, b) for a, b in zip(A, B)])
        self.emat = mi
        self.r, self.z = self.R.ravel(), self.Z.ravel()
        self._geom()

    def node(self, i, j):
        return i * self.Nt + j

    def _geom(self):
        # shape functions at the 9 Gauss points: N (9 gp, 9 nodes), derivatives in (xi, eta)
        xi, eta = np.meshgrid(GP, GP, indexing="ij")
        xi, eta = xi.ravel(), eta.ravel()
        w = np.outer(GW, GW).ravel()
        Lx, Le, dLx, dLe = _L(xi), _L(eta), _dL(xi), _dL(eta)
        N = np.einsum("gi,gj->gij", Lx, Le).reshape(9, 9)
        Nx = np.einsum("gi,gj->gij", dLx, Le).reshape(9, 9)
        Ne = np.einsum("gi,gj->gij", Lx, dLe).reshape(9, 9)
        rr, zz = self.r[self.conn], self.z[self.conn]                       # (ne, 9)
        J11, J12 = rr @ Nx.T, zz @ Nx.T                                    # d r/d xi, d z/d xi   (ne, gp)
        J21, J22 = rr @ Ne.T, zz @ Ne.T
        det = J11 * J22 - J12 * J21
        if not (np.all(det > 0) or np.all(det < 0)):
            raise ValueError("inverted or degenerate element")
        # dN/dr = ( J22 Nx - J12 Ne)/det, dN/dz = (-J21 Nx + J11 Ne)/det
        self.Nr = (J22[..., None] * Nx[None] - J12[..., None] * Ne[None]) / det[..., None]
        self.Nz = (-J21[..., None] * Nx[None] + J11[..., None] * Ne[None]) / det[..., None]
        self.N = np.broadcast_to(N, self.Nr.shape)
        self.rg = rr @ N.T                                                 # r at Gauss points
        self.dV = np.abs(det) * w[None] * self.rg                                  # r dr dz weights

    def _B(self, n):
        ne = len(self.conn)
        B = np.zeros((ne, 9, 6, 27))
        r = self.rg[..., None]
        N, Nr, Nz = self.N, self.Nr, self.Nz
        B[:, :, 0, 0::3] = Nr
        B[:, :, 1, 1::3] = Nz
        B[:, :, 2, 0::3] = N / r
        B[:, :, 2, 2::3] = n * N / r
        B[:, :, 3, 0::3] = Nz
        B[:, :, 3, 1::3] = Nr
        B[:, :, 4, 0::3] = -n * N / r
        B[:, :, 4, 2::3] = Nr - N / r
        B[:, :, 5, 1::3] = -n * N / r
        B[:, :, 5, 2::3] = Nz
        return B

    def dofs(self):
        return (3 * self.conn[:, :, None] + np.arange(3)[None, None]).reshape(len(self.conn), 27)

    def K(self, n):
        key = ("K", n)
        if key not in self._cache:
            B = self._B(n)
            Ds = np.stack([D_matrix(m) for m in self.mats])[self.emat]       # (ne, 6, 6)
            fac = 2 * np.pi if n == 0 else np.pi
            Ke = fac * np.einsum("egik,eij,egjl,eg->ekl", B, Ds, B, self.dV, optimize=True)
            d = self.dofs()
            I = np.repeat(d, 27, 1).ravel()
            Jx = np.tile(d, (1, 27)).ravel()
            self._cache[key] = sp.csc_matrix((Ke.ravel(), (I, Jx)), shape=(3 * self.nn, 3 * self.nn))
        return self._cache[key]

    def M(self, n):
        key = ("M", n)
        if key not in self._cache:
            rho = np.array([m["rho"] for m in self.mats])[self.emat]
            fac = 2 * np.pi if n == 0 else np.pi
            Me1 = fac * np.einsum("egk,egl,eg,e->ekl", self.N, self.N, self.dV, rho)   # scalar mass (ne, 9, 9)
            d = self.dofs()
            rows, cols, vals = [], [], []
            for c in range(3):
                dc = d[:, c::3]
                rows.append(np.repeat(dc, 9, 1).ravel())
                cols.append(np.tile(dc, (1, 9)).ravel())
                vals.append(Me1.ravel())
            self._cache[key] = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                             shape=(3 * self.nn, 3 * self.nn))
        return self._cache[key]

    def rigid(self, n):
        """Rigid modes of harmonic n (columns, 3 nn): n = 0 axial translation; n = 1 x translation, rotation about y."""
        R = []
        if n == 0:
            v = np.zeros((self.nn, 3)); v[:, 1] = 1; R.append(v.ravel())
        elif n == 1:
            v = np.zeros((self.nn, 3)); v[:, 0] = 1; v[:, 2] = -1; R.append(v.ravel())
            v = np.zeros((self.nn, 3)); v[:, 0] = self.z; v[:, 2] = -self.z; v[:, 1] = -self.r; R.append(v.ravel())
        return np.array(R).T if R else np.zeros((3 * self.nn, 0))

    # ------------------------------------------------------------------ edges and surface loads
    def edge(self, side):
        """Node indices along a side: 's0', 's1' (s = first/last value, running along t) or 't0', 't1'."""
        I = np.arange(self.nn).reshape(self.Ns, self.Nt)
        return {"s0": I[0, :], "s1": I[-1, :], "t0": I[:, 0], "t1": I[:, -1]}[side]

    def edge_normals(self, side):
        """Outward unit normals (r, z) at the nodes of a side, from the tangent of the node line."""
        e = self.edge(side)
        r, z = self.r[e], self.z[e]
        tr, tz = np.gradient(r), np.gradient(z)
        L = np.hypot(tr, tz)
        tr, tz = tr / L, tz / L
        nr, nz = tz, -tr
        # orient away from the body: compare with a step into the body from the side
        I = np.arange(self.nn).reshape(self.Ns, self.Nt)
        inner = {"s0": I[1, :], "s1": I[-2, :], "t0": I[:, 1], "t1": I[:, -2]}[side]
        sgn = np.sign((r - self.r[inner]) * nr + (z - self.z[inner]) * nz)
        sgn[sgn == 0] = 1
        return nr * sgn, nz * sgn

    def edge_weights(self, side):
        """Consistent nodal weights W (n_edge nodes) with int f N r ds ~ sum_k W_k f_k for smooth f, by 3-point
        Gauss over each quadratic segment."""
        e = self.edge(side)
        r, z = self.r[e], self.z[e]
        W = np.zeros(len(e))
        for k in range(0, len(e) - 2, 2):
            rk, zk = r[k:k + 3], z[k:k + 3]
            for g, wg in zip(GP, GW):
                Nn, dN = _L(g), _dL(g)
                rg, ds = Nn @ rk, np.hypot(dN @ rk, dN @ zk)
                W[k:k + 3] += wg * Nn * rg * ds
        return W


class Solver:
    """K_n factored with the constraints that remove rigid motion (statically determinate, so equilibrated loads leave
    no reactions) and the body's fixed dofs (u_th for n = 0; the axis for fix_axis); solutions are projected
    mass-orthogonal to the rigid modes. extra: optional (kappa, a) rank-one stiffness kappa a a' (enclosed gas, n = 0)."""

    def __init__(self, body, n, extra=None, fixed_nodes=None):
        self.b, self.n = body, n
        K, M = body.K(n), body.M(n)
        nd = 3 * body.nn
        fixed = set()
        if n == 0:
            fixed |= set(range(2, nd, 3))                                   # u_th (torsion) not used
        if body.fix_axis:
            ax = np.where(body.r < 1e-12)[0]
            fixed |= set(3 * ax)                                            # U_r = 0 on the axis (n = 0 only)
            if n != 0:
                raise ValueError("fix_axis is written for n = 0")
        self.Rg = body.rigid(n)
        if fixed_nodes is not None:                                        # supported body: no rigid motion
            fixed |= set((3 * np.asarray(fixed_nodes)[:, None] + np.arange(3)).ravel().tolist())
            self.Rg = np.zeros((nd, 0))
        # a determinate support: n = 0: U_z at the node farthest from the axis; n = 1: U_z there and U_r at a node with
        # a different z
        far = int(np.argmax(body.r))
        if fixed_nodes is not None:
            pass
        elif n == 0:
            fixed.add(3 * far + 1)
        elif n == 1:
            fixed.add(3 * far + 1)
            other = int(np.argmax(np.abs(body.z - body.z[far]) * (body.r > 0.5 * body.r.max())))
            fixed.add(3 * other)
        self.free = np.array(sorted(set(range(nd)) - fixed))
        Kf = K[self.free][:, self.free]
        self.lu = spl.splu(sp.csc_matrix(Kf))
        self.M = M
        if len(self.Rg):
            MR = M @ self.Rg
            self.RtMR = self.Rg.T @ MR
            self.MR = MR
        self.extra = None
        if extra is not None:
            kap, a = extra
            af = a[self.free]
            z = self.lu.solve(af)
            self.extra = (kap, af, z, 1 + kap * af @ z)

    def relieve(self, F):
        """Inertia relief: subtract the rigid-body (d'Alembert) part, leaving an equilibrated load."""
        if not len(self.Rg):
            return F
        return F - self.MR @ np.linalg.solve(self.RtMR, self.Rg.T @ F)

    def solve(self, F, relieve=True):
        F = np.atleast_2d(F.T).T if F.ndim == 1 else F
        if relieve:
            F = self.relieve(F)
        y = self.lu.solve(np.ascontiguousarray(F[self.free]))
        if self.extra is not None:
            kap, af, z, den = self.extra
            y = y - np.outer(z, kap * (af @ y) / den)
        U = np.zeros((3 * self.b.nn,) + F.shape[1:])
        U[self.free] = y
        if len(self.Rg):
            U = U - self.Rg @ np.linalg.solve(self.RtMR, self.MR.T @ U)
        return U
