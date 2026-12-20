"""The ball as the engine will hold it: a rigid sphere, 6 whole-body modes and a soft law per contact.

Modes: breathing (l = 0, with the air) and the five quadrupole shapes (l = 2), outward normal displacement
u(x) = sum_k q_k psi_k(x / R) with psi_k the real orthonormal spherical harmonics, stiffness kappa_l = R^2 / c_mode(l),
where c_mode(0) = c_0 and c_mode(2) = c_2 - c_loc(2) (the local layer's share of degree 2 belongs to the contact law).
Contact i at direction e_i: rigid penetration d_i (the indenter's overlap with the rest sphere), local depth
delta_i = d_i + u(e_i), force f_i = F_loc(delta_i; partner radius); the modes take -sum_i f_i psi_k(e_i).
F_loc comes from the local layer alone (the reduced model's surface layer, its degree 0 left to breathing), pressed by
a sphere of the partner's radius (a plate: radius inf).
"""
import json
from pathlib import Path

import numpy as np

from deform.ballrig import Rig

R = 0.02


def real_sh(l, x):
    """Real orthonormal spherical harmonics of degree 0 or 2 at unit vectors x (n, 3): (2l+1, n)."""
    x, y, z = x[:, 0], x[:, 1], x[:, 2]
    if l == 0:
        return np.full((1, len(x)), 0.5 / np.sqrt(np.pi))
    c = 0.5 * np.sqrt(15 / np.pi)
    return np.stack([c * x * y, c * y * z, 0.25 * np.sqrt(5 / np.pi) * (3 * z * z - 1), c * x * z,
                     0.5 * c * (x * x - y * y)])


def modes_at(e):
    return np.concatenate([real_sh(0, e), real_sh(2, e)])          # (6, n)


class BallModel:
    def __init__(self, fit_json, h=0.4e-3):
        d = json.loads(Path(fit_json).read_text())
        self.c = np.array(d["c"])
        lay = d["reduced_local"]["2"]["layer"]
        self.layer = lay
        l = np.arange(len(self.c))
        lam = l * (l + 1) / R ** 2
        self.cloc = 1 / (lay["k"] + lay["T"] * lam + lay["D"] * lam ** 2) + lay["cw"]
        self.cloc[0] = 0.0
        cm0, cm2 = self.c[0], self.c[2] - self.cloc[2]
        self.kappa = np.array([R ** 2 / cm0] + [R ** 2 / cm2] * 5)
        self.h = h
        self.laws = {}

    def local_law(self, r_ind, depths):
        """Local layer alone pressed by a sphere of radius r_ind (np.inf: a plate) at each depth: force and patch radius."""
        key = (r_ind, tuple(np.round(np.asarray(depths) * 1e6).astype(int)))
        if key in self.laws:
            return self.laws[key]
        rig = Rig(self.cloc, R, h=self.h, rf=0.0075 if not np.isfinite(r_ind) else r_ind)
        if np.isfinite(r_ind):
            out = rig.press([(0, 0, 1), (0, 0, -1)], [np.full(2, d) for d in depths])
            F, a = np.array([o["F"][0] for o in out]), np.array([o["rad"][0] for o in out])
        else:
            F = rig.plates([2 * d for d in depths])
            a = np.full(len(depths), np.nan)
        self.laws[key] = (F, a)
        return F, a

    def press_free(self, dirs, deltas, laws, rf=0.0075):
        """Quasi-static, the ball floating (as the FE rig): fingertip spheres of radius rf whose centres sit at
        (R + rf - delta_i) e_i, the ball's translation t and modes q in equilibrium. Normals follow the line of centres
        (as the engine's sphere-sphere contact), so a sideways shift turns them. Newton with a numerical Jacobian.
        Returns forces, local depths, q, t, normals."""
        E = np.array([np.asarray(e, float) / np.linalg.norm(e) for e in dirs])
        cen = (R + rf - np.asarray(deltas, float))[:, None] * E

        def state(x):
            q, t = x[:6], x[6:]
            v = cen - t
            dist = np.linalg.norm(v, axis=1)
            n = v / dist[:, None]
            dl = R + rf - dist + modes_at(n).T @ q
            f = np.array([law(z) for law, z in zip(laws, dl)])
            return np.concatenate([self.kappa * q + modes_at(n) @ f, n.T @ f]), f, dl, n

        x = np.zeros(9)
        for _ in range(60):
            r = state(x)[0]
            J = np.zeros((9, 9))
            for k in range(9):
                e = np.zeros(9); e[k] = 1e-9
                J[:, k] = (state(x + e)[0] - state(x - e)[0]) / 2e-9
            dx = np.linalg.lstsq(J, -r, rcond=1e-12)[0]
            x = x + dx
            if np.max(np.abs(dx)) < 1e-14:
                break
        _, f, dl, n = state(x)
        return f, dl, x[:6], x[6:], n

    def press(self, dirs, rigid_depths, laws):
        """Quasi-static: contacts along unit dirs with rigid penetrations (m) and force laws f(delta) -> N. Returns forces,
        local depths and mode amplitudes. Equilibrium of the ball's translation is the caller's (symmetric presses)."""
        E = np.array([np.asarray(e, float) / np.linalg.norm(e) for e in dirs])
        Psi = modes_at(E)                                            # (6, nc)
        d = np.asarray(rigid_depths, float)
        q = np.zeros(6)
        for _ in range(200):
            u = Psi.T @ q
            dl = np.maximum(d + u, 0.0)
            f = np.array([law(x) for law, x in zip(laws, dl)])
            q_new = -(Psi @ f) / self.kappa
            if np.max(np.abs(q_new - q)) < 1e-12:
                q = q_new
                break
            q = 0.5 * q + 0.5 * q_new
        u = Psi.T @ q
        return f, d + u, q


def power_law(depths, F):
    """F = a delta^p through the points (log fit)."""
    p, la = np.polyfit(np.log(depths), np.log(F), 1)
    return np.exp(la), p
