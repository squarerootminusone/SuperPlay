"""Meshes of the two objects' sections: a thick spherical shell (ball) and a hollow cylinder with a core (roll)."""
import numpy as np

from deform.axifem import Body


def graded(n_el, a, b, power=1.0, dense_at="a"):
    """2 n_el + 1 node coordinates from a to b, denser near one end for power > 1."""
    u = np.linspace(0, 1, 2 * n_el + 1)
    if dense_at == "a":
        u = u ** power
    elif dense_at == "b":
        u = 1 - (1 - u) ** power
    return a + (b - a) * u


def sphere_shell(R, ri, mat, n_wall=4, n_arc=360, arc_power=1.0, wall_power=1.0):
    """Meridian section rho in [ri, R], polar angle alpha in [0, pi] (both poles on the axis): s = rho, t = alpha."""
    s = graded(n_wall, ri, R, wall_power, "b")
    t = graded(n_arc, 0.0, np.pi, arc_power, "a")
    return Body(s, t, lambda S, T: (S * np.sin(T), S * np.cos(T)), [mat], fix_axis=True)


def roll(r_in, r_core, r_out, half_h, paper, core, n_core=1, n_paper=10, n_z=40, z_power=1.0, r_power=1.0):
    """Section r in [r_in, r_out] (core tube r_in..r_core, paper r_core..r_out), z in [-half_h, half_h]."""
    sc = np.linspace(r_in, r_core, 2 * n_core + 1)
    sp_ = graded(n_paper, r_core, r_out, r_power, "b")
    s = np.concatenate([sc, sp_[1:]])
    u = np.linspace(-1, 1, 2 * n_z + 1)
    t = half_h * np.sign(u) * (1 - (1 - np.abs(u)) ** z_power)
    return Body(s, t, lambda S, T: (S, T), [core, paper], mat=lambda a, b: 0 if a < n_core else 1)
