"""Stress and displacement through the dent objects under given contact loads, by their harmonic finite-element
references (axifem: the firm roll roll_Et12, the squash ball ball_t45 with its sealed air), for the clips page.

The engine computes no such field: its objects are rigid shapes with a few whole-body modes and a force law per contact,
fitted to these references. Here each frame's contact forces, as the engine computed them, load the reference body
(linear elastic, small strain), balanced by the body's own inertia (inertia relief: a free body under unbalanced loads
accelerates; the field is what deforms it). Each contact's force is spread over a patch on the undeformed surface:
a Hertz-shaped disc of radius sqrt(R_eff depth) for a fingertip, or, for a flat partner (table, plate) on the roll, a
strip along the line (side) or a sector of the end face, which the engine holds as a few points sharing the force.
Twisting about the body's axis (torsion, harmonic 0's u_theta) is left out.

Harmonics: u_r = U_r cos(n th), u_z = U_z cos(n th), u_th = U_th sin(n th) (the cos system) and the same turned by
pi / (2 n) (the sin system: sin, sin, -cos); each solves with K_n. The ball's section mesh reaches the axis (r = 0):
there U_r = 0 (n = 0), U_z = 0 and U_th = -U_r (n = 1), all zero (n >= 2).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from deform.axifem import D_matrix, _L, _dL, iso
from deform.ball import P_ATM, air_vector
from deform.roll import paper
from deform.shapes import roll as roll_mesh, sphere_shell

ROLL = dict(r_in=0.0204, r_core=0.021, R=0.055, h=0.05)
BALL = dict(R=0.02, t=0.0045)


def roll_body(n_paper=14, n_z=50):
    """The firm roll (deform/out/roll_Et12.json): wound tissue (E_t 1.2 MPa, E_z 0.6 MPa, E_r 110 kPa) on a card core."""
    pap = paper(1.2e6, 0.6e6, 109.63e3, G_r=32.889e3)
    core = iso(3e9, 0.3, 700.0)
    b = roll_mesh(ROLL["r_in"], ROLL["r_core"], ROLL["R"], ROLL["h"], pap, core, n_core=1, n_paper=n_paper, n_z=n_z,
                  r_power=1.4)
    return b, None


def ball_body(n_wall=6, n_arc=180):
    """The squash ball (deform/out/ball_t45.json): a 4.5 mm rubber shell, E 2.50 MPa, nu 0.49, air sealed inside."""
    R, t = BALL["R"], BALL["t"]
    b = sphere_shell(R, R - t, iso(2.4996e6, 0.49, 1400.0), n_wall=n_wall, n_arc=n_arc, wall_power=1.6)
    V0 = 4 / 3 * np.pi * (R - t) ** 3
    return b, (P_ATM / V0, air_vector(b, R, t))


class AxSolver:
    """K_n with rigid motion removed (a determinate support, then inertia relief and a mass-orthogonal projection, as
    axifem.Solver) and the axis conditions of a mesh that reaches r = 0; extra: the air's rank-one term (n = 0)."""

    def __init__(self, b, n, extra=None):
        self.b, self.n = b, n
        nd = 3 * b.nn
        K, M = b.K(n), b.M(n)
        fixed = set()
        if n == 0:
            fixed |= set(range(2, nd, 3))
        ax = np.where(b.r < 1e-12)[0]
        tie = np.array([], int)
        if len(ax):
            if n == 0:
                fixed |= set((3 * ax).tolist())
            elif n == 1:
                fixed |= set((3 * ax + 1).tolist())
                tie = ax
            else:
                fixed |= set((3 * ax[:, None] + np.arange(3)).ravel().tolist())
        T = sp.identity(nd, format="lil")
        for a in tie:
            T[3 * a + 2, 3 * a + 2] = 0.0
            T[3 * a + 2, 3 * a] = -1.0
        fixed |= set((3 * tie + 2).tolist())
        self.T = T.tocsr()
        self.Rg = b.rigid(n)
        far = int(np.argmax(b.r))
        if n == 0:
            fixed.add(3 * far + 1)
        elif n == 1:
            fixed.add(3 * far + 1)
            other = int(np.argmax(np.abs(b.z - b.z[far]) * (b.r > 0.5 * b.r.max())))
            fixed.add(3 * other)
        self.free = np.array(sorted(set(range(nd)) - fixed))
        Kt = (self.T.T @ K @ self.T).tocsc()
        self.lu = spl.splu(sp.csc_matrix(Kt[self.free][:, self.free]))
        self.M = M
        if self.Rg.shape[1]:
            self.MR = M @ self.Rg
            self.RtMR = self.Rg.T @ self.MR
        self.extra = None
        if extra is not None and n == 0:
            kap, a = extra
            af = (self.T.T @ a)[self.free]
            z = self.lu.solve(af)
            self.extra = (kap, a, af, z, 1 + kap * af @ z)

    def solve(self, F):
        """U (3 nn, m) for loads F (3 nn, m)."""
        if self.Rg.shape[1]:
            F = F - self.MR @ np.linalg.solve(self.RtMR, self.Rg.T @ F)
        y = self.lu.solve(np.ascontiguousarray((self.T.T @ F)[self.free]))
        if self.extra is not None:
            kap, a, af, z, den = self.extra
            y = y - np.outer(z, kap * (af @ y) / den)
        x = np.zeros((3 * self.b.nn, F.shape[1]))
        x[self.free] = y
        U = self.T @ x
        if self.Rg.shape[1]:
            U = U - self.Rg @ np.linalg.solve(self.RtMR, self.MR.T @ U)
        return U

    def air_dp(self, U):
        """The air's pressure rise (Pa) for n = 0 solutions U (3 nn, m): kappa times the cavity's volume increase."""
        if self.extra is None:
            return np.zeros(U.shape[1])
        kap, a = self.extra[:2]
        return -kap * (a @ U)


# ---------------------------------------------------------------------------------------------- points in the section
def _inv_quad(x, x3):
    """xi in [-1, 1] with sum_i L_i(xi) x3_i = x (quadratic Lagrange on nodes at -1, 0, 1)."""
    a = (x3[0] + x3[2]) / 2 - x3[1]
    bq = (x3[2] - x3[0]) / 2
    c = x3[1] - x
    if abs(a) < 1e-14 * max(1e-30, abs(bq)):
        xi = -c / bq
    else:
        d = np.sqrt(max(bq * bq - 4 * a * c, 0.0))
        r1, r2 = (-bq + d) / (2 * a), (-bq - d) / (2 * a)
        xi = r1 if abs(r1) <= abs(r2) else r2
    return float(np.clip(xi, -1, 1))


class Points:
    """Points of the (s, t) section (each in the element that holds it): the stress amplitude of harmonic n is
    (SA + n SB) U, six components (rr, zz, tt, rz, rt, zt) per point; the displacement amplitude NU U (r, z, th)."""

    def __init__(self, b, st):
        st = np.asarray(st, float)
        es, et = (b.Ns - 1) // 2, (b.Nt - 1) // 2
        Ds = [D_matrix(m) for m in b.mats]
        dofs = b.dofs()
        rows_a, rows_b, rows_u = [], [], []
        P = len(st)
        self.r = np.zeros(P)
        self.z = np.zeros(P)
        for p, (s, t) in enumerate(st):
            ia = int(np.clip(np.searchsorted(b.s, s) - 1, 0, 2 * es - 1)) // 2
            ib = int(np.clip(np.searchsorted(b.t, t) - 1, 0, 2 * et - 1)) // 2
            e = ia * et + ib
            xi = _inv_quad(s, b.s[2 * ia:2 * ia + 3])
            eta = _inv_quad(t, b.t[2 * ib:2 * ib + 3])
            Lx, Le, dLx, dLe = _L(np.array([xi]))[0], _L(np.array([eta]))[0], _dL(np.array([xi]))[0], _dL(np.array([eta]))[0]
            N = np.outer(Lx, Le).ravel()
            Nx = np.outer(dLx, Le).ravel()
            Ne = np.outer(Lx, dLe).ravel()
            rr, zz = b.r[b.conn[e]], b.z[b.conn[e]]
            J11, J12, J21, J22 = rr @ Nx, zz @ Nx, rr @ Ne, zz @ Ne
            det = J11 * J22 - J12 * J21
            Nr = (J22 * Nx - J12 * Ne) / det
            Nz = (-J21 * Nx + J11 * Ne) / det
            r = max(float(rr @ N), 1e-9)
            self.r[p], self.z[p] = r, float(zz @ N)
            Ba, Bb = np.zeros((6, 27)), np.zeros((6, 27))
            Ba[0, 0::3] = Nr
            Ba[1, 1::3] = Nz
            Ba[2, 0::3] = N / r
            Ba[3, 0::3] = Nz
            Ba[3, 1::3] = Nr
            Ba[4, 2::3] = Nr - N / r
            Ba[5, 2::3] = Nz
            Bb[2, 2::3] = N / r
            Bb[4, 0::3] = -N / r
            Bb[5, 1::3] = -N / r
            D = Ds[b.emat[e]]
            rows_a.append((p, D @ Ba, dofs[e]))
            rows_b.append((p, D @ Bb, dofs[e]))
            Nu = np.zeros((3, 27))
            Nu[0, 0::3], Nu[1, 1::3], Nu[2, 2::3] = N, N, N
            rows_u.append((p, Nu, dofs[e]))
        nd = 3 * b.nn

        def mat(rows, k):
            I, J, V = [], [], []
            for p, A, d in rows:
                I.append(np.repeat(k * p + np.arange(k), 27))
                J.append(np.tile(d, k))
                V.append(A.ravel())
            return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(k * P, nd))
        self.SA, self.SB, self.NU = mat(rows_a, 6), mat(rows_b, 6), mat(rows_u, 3)
        self.P = P


def von_mises(s):
    """von Mises stress of components (..., 6): rr, zz, tt, rz, rt, zt."""
    a, b_, c = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(0.5 * ((a - b_) ** 2 + (b_ - c) ** 2 + (c - a) ** 2) + 3 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


# ---------------------------------------------------------------------------------------------- surface loads
class Surface:
    """The loaded sides' nodes: position (r, z), outward normal (n_r, n_z), consistent weight W (int N r ds)."""

    def __init__(self, b, sides):
        k, r, z, nr, nz, W = [], [], [], [], [], []
        for s in sides:
            e = b.edge(s)
            a, c = b.edge_normals(s)
            k.append(e); r.append(b.r[e]); z.append(b.z[e]); nr.append(a); nz.append(c); W.append(b.edge_weights(s))
        self.node = np.concatenate(k)
        self.r, self.z = np.concatenate(r), np.concatenate(z)
        self.nr, self.nz = np.concatenate(nr), np.concatenate(nz)
        self.W = np.concatenate(W)
        self.nn = b.nn


def patch_weights(surf, th, X, Nrm, p):
    """A patch's weights on the (node, angle) grid (len(node), len(th)): p = dict(kind 'disc' | 'strip' | 'sector', and
    its centre c, normal n, radius a, and for strips/sectors the extents)."""
    if p["kind"] == "disc":           # a pressure profile against the distance from the centre (prof: (d, p)), else Hertz
        d = np.sqrt(np.sum((X - p["c"]) ** 2, -1))
        if "prof" in p:
            w = np.interp(d, p["prof"][0], p["prof"][1], right=0.0)
        else:
            w = np.sqrt(np.clip(1 - (d / p["a"]) ** 2, 0, None))
        return w * (np.sum(Nrm * p["n"], -1) > 0.3)
    if p["kind"] == "strip":          # on the side r = R: a profile across (angle about the axis, prof_th: (rad, p)) and
        side = ((np.abs(surf.r - ROLL["R"]) < 1e-9) & (surf.nr > 0.5))[:, None]      # along (prof_z: (z, p)), else
        dth = np.angle(np.exp(1j * (th[None, :] - p["th"])))                          # uniform on [z0, z1]
        if "prof_th" in p:
            w = np.interp(dth, p["prof_th"][0], p["prof_th"][1], left=0.0, right=0.0)
        else:
            w = np.sqrt(np.clip(1 - (ROLL["R"] * dth / p["a"]) ** 2, 0, None))
        if "prof_z" in p:
            inz = np.interp(surf.z, p["prof_z"][0], p["prof_z"][1])[:, None]
        else:
            inz = ((surf.z >= p["z0"] - 1e-9) & (surf.z <= p["z1"] + 1e-9))[:, None]
        return w * side * inz
    if p["kind"] == "sector":         # an end face z = +-h: uniform over the paper's annulus in [th0 - w/2, th0 + w/2]
        face = (np.abs(surf.z - p["zf"]) < 1e-9) & (surf.r >= ROLL["r_core"] - 1e-9) & (surf.nz * np.sign(p["zf"]) > 0.5)
        dth = np.angle(np.exp(1j * (th[None, :] - p["th"])))
        return (np.abs(dth) <= p["w"] / 2) * face[:, None] * 1.0
    raise ValueError(p["kind"])


def frame_loads(surf, M, patches, N):
    """The cos and sin systems' loads of one frame on the surface rows (rows, values (len(rows), N + 1) each; rows
    repeat where sides share a node): patches with their force f (FE frame). scatter() makes the load vectors."""
    th = 2 * np.pi * np.arange(M) / M
    c, s = np.cos(th), np.sin(th)
    X = np.stack([surf.r[:, None] * c, surf.r[:, None] * s, np.broadcast_to(surf.z[:, None], (len(surf.r), M))], -1)
    Nrm = np.stack([surf.nr[:, None] * c, surf.nr[:, None] * s, np.broadcast_to(surf.nz[:, None], (len(surf.r), M))], -1)
    dth = 2 * np.pi / M
    t = np.zeros((len(surf.r), M, 3))
    for p in patches:
        w = patch_weights(surf, th, X, Nrm, p)
        tot = np.sum(w * surf.W[:, None]) * dth
        if tot <= 0:
            continue
        t += (w / tot)[..., None] * np.asarray(p["f"])[None, None, :]
    tr = t[..., 0] * c + t[..., 1] * s
    tt = -t[..., 0] * s + t[..., 1] * c
    tz = t[..., 2]
    R = [np.fft.rfft(x, axis=1)[:, :N + 1] * dth for x in (tr, tz, tt)]   # int x e^{-i n th} dth
    W = surf.W[:, None]
    Fc = np.concatenate([W * R[0].real, W * R[1].real, W * -R[2].imag])
    Fs = np.concatenate([W * -R[0].imag, W * -R[1].imag, W * -R[2].real])
    Fc[2 * len(surf.r):, 0] = 0.0          # torsion left out
    Fs[:, 0] = 0.0
    return Fc.astype(np.float32), Fs.astype(np.float32)


def load_rows(surf):
    return np.concatenate([3 * surf.node, 3 * surf.node + 1, 3 * surf.node + 2])


def scatter(rows, vals, nd):
    """Load vectors (nd, m) from surface-row values (len(rows), m)."""
    out = np.zeros((nd, vals.shape[1]))
    np.add.at(out, rows, vals)
    return out


def spectra(b, extra, pts, rows, loads, N, log=None):
    """Harmonic amplitudes at the points for a chunk of frames: loads a list of frame_loads() per frame.
    Returns stress S (N + 1, 2, P, 6, F) (cos, sin system), displacement Uu (N + 1, 2, P, 3, F), the air's rise (F,)."""
    F = len(loads)
    P = pts.P
    S = np.zeros((N + 1, 2, P, 6, F), np.float32)
    Uu = np.zeros((N + 1, 2, P, 3, F), np.float32)
    dp = np.zeros(F)
    for n in range(N + 1):
        sol = AxSolver(b, n, extra)
        V = np.concatenate([np.stack([L[0][:, n] for L in loads], 1), np.stack([L[1][:, n] for L in loads], 1)], 1)
        U = sol.solve(scatter(rows, V.astype(np.float64), 3 * b.nn))
        b._cache.clear()
        Sn = (pts.SA + n * pts.SB) @ U
        S[n] = Sn.reshape(P, 6, 2, F).transpose(2, 0, 1, 3)
        Uu[n] = (pts.NU @ U).reshape(P, 3, 2, F).transpose(2, 0, 1, 3)
        if n == 0:
            dp = sol.air_dp(U[:, :F])
        if log and n % 16 == 0:
            log(f"  harmonic {n}/{N}")
    return S, Uu, dp


def synth(S, M, shift=0.0):
    """Components on an angle grid th_m = (m + shift) 2 pi / M from the cos/sin systems' amplitudes S (N + 1, 2, ..., k):
    rr, zz, tt, rz (k < 4) go as cos/sin, rt, zt as sin/-cos (for displacement: k = 0, 1 as cos/sin and k = 2 as
    sin/-cos). S (N + 1, 2, P, k, F) -> (P, k, F, M)."""
    N1 = S.shape[0]
    A, B = S[:, 0].astype(np.float64), S[:, 1].astype(np.float64)
    k = A.shape[-2]
    sh = np.ones(k, bool)
    sh[[4, 5] if k == 6 else [2]] = False                # components that go as sin in the cos system
    sh = sh.reshape((1,) * (A.ndim - 2) + (k, 1))
    P = np.where(sh, A, -B)
    Q = np.where(sh, B, A)
    n = np.arange(N1).reshape((N1,) + (1,) * (A.ndim - 1))
    X = (P - 1j * Q) * np.exp(1j * n * shift * 2 * np.pi / M)
    X = np.moveaxis(X, 0, -1)                             # (..., k, F, N1)
    spec = np.zeros(X.shape[:-1] + (M // 2 + 1,), complex)
    spec[..., :N1] = X * (M / 2)
    spec[..., 0] = X[..., 0] * M
    return np.fft.irfft(spec, M, axis=-1)                 # (..., k, F, M)


def at_angles(S, th):
    """Components at given angles th (F,) per frame (one angle per frame): S (N + 1, 2, P, k, F) -> (P, k, F)."""
    N1 = S.shape[0]
    A, B = S[:, 0].astype(np.float64), S[:, 1].astype(np.float64)
    k = A.shape[-2]
    sh = np.ones(k, bool)
    sh[[4, 5] if k == 6 else [2]] = False
    sh = sh[None, None, :, None]
    P = np.where(sh, A, -B)
    Q = np.where(sh, B, A)
    n = np.arange(N1)[:, None, None, None]
    return np.sum(P * np.cos(n * th[None, None, None, :]) + Q * np.sin(n * th[None, None, None, :]), 0)
