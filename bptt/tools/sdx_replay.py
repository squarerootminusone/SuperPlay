"""The prescribed-hand replay of tools/handreplay.py in SuperDex Physics (Meta, superdex-physics on PyPI, Linux x86-64):
every hand geom a static actor moved to its recorded pose before each step (its velocity follows from the move), the
tool a free rigid body with the recording's mass, inertia and start state; no table, no other bodies.

  python tools/sdx_replay.py HANDREPLAY_NPZ OUT [--threads 8]

Per window and setting prints, at the 20 ms control steps, the tool's spin flipping (also per step), the hand-tool
normal force (sum over contact points of |force . normal|) flipping, p50, p95, max, the force change per control step
p50 and p95, how far the tool ends from the recording, and the Newton solver's iterations; writes OUT/sdx_replay.json.
Metrics skip the first 3 control steps (the start transient from MuJoCo's penetrations).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
import superdex.physics as sdp

BASE = 1.0 / 1500.0
SKIP = 3


def quat_of_mat(R):
    q = trimesh.transformations.quaternion_from_matrix(np.vstack([np.hstack([R, [[0], [0], [0]]]), [0, 0, 0, 1]]))
    return q                                             # w x y z


def mat_of_quat(q):
    return trimesh.transformations.quaternion_matrix(q)[:3, :3]


def tr(R, p):
    w, x, y, z = quat_of_mat(R)
    return sdp.TransformRT(rotation=sdp.Quaternion(x=x, y=y, z=z, w=w), translation=[float(v) for v in p])


def mk_shape(m):
    return sdp.create_tri_mesh_shape(coordinates=np.ascontiguousarray(np.asarray(m.vertices, np.float64).reshape(-1)),
                                     connectivity=np.ascontiguousarray(np.asarray(m.faces, np.int32).reshape(-1)))


EDGE = 0.002                                            # m: contact is integrated over surface samples per triangle


def fine(m, edge=None):
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=edge or EDGE)
    m2 = trimesh.Trimesh(v, f, process=True)
    m2.fix_normals()
    return m2


def shape_of(V, F):
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, int), process=True)
    if not m.is_watertight or not m.is_winding_consistent:
        m = m.convex_hull
    m.fix_normals()
    return m


def saw(D):
    D = np.asarray(D, float)
    if D.ndim == 1:
        D = D[:, None]
    return float(-np.mean((D[1:] * D[:-1]).sum(-1)) / max(np.mean((D ** 2).sum(-1)), 1e-12))


def run_window(z, w, dt, opts, threads_note):
    t0, t1 = (int(x) for x in z["windows"][w])
    n_hand, n_tool = int(z["n_hand"][0]), int(z["n_tool"][0])
    P, Rm = z[f"w{w}_hand_pos"], z[f"w{w}_hand_mat"]
    TQ, TV = z[f"w{w}_tool_q"], z[f"w{w}_tool_v"]
    scene = sdp.create_scene(f"replay w{w}")
    g = z["gravity"]
    scene.set_gravity([float(x) for x in g])
    sp = scene.get_solver_params()
    if "method" in opts:
        sp.integration_method = getattr(sdp.IntegrationMethod, opts["method"])
    if "tol" in opts:
        sp.non_linear_solver.abs_tol = opts["tol"]; sp.non_linear_solver.rel_tol = opts["tol"]
    scene.set_solver_params(sp)
    hands = []
    for k in range(n_hand):
        m = fine(shape_of(z[f"hand_V{k}"], z[f"hand_F{k}"]), opts.get("edge"))
        sh = mk_shape(m)
        a = scene.create_rigid_actor(name=f"hand{k}", shape=sh, is_static=True, world_from_local=tr(Rm[0, k].reshape(3, 3), P[0, k]))
        hands.append(a)
    parts = [shape_of(z[f"tool_V{k}"], z[f"tool_F{k}"]) for k in range(n_tool)]
    tm = parts[0] if len(parts) == 1 else trimesh.boolean.union(parts, engine="manifold")
    tm = fine(tm, opts.get("edge"))
    tsh = mk_shape(tm)
    q0 = TQ[0]
    Rt = mat_of_quat(q0[3:7])
    tool = scene.create_rigid_actor(name="tool", shape=tsh, is_static=False, world_from_local=tr(Rt, q0[:3]))
    Ri = mat_of_quat(z["tool_iquat"])
    I = Ri @ np.diag(z["tool_inertia"]) @ Ri.T
    tool.set_inertia_properties(float(z["tool_mass"][0]), [float(v) for v in z["tool_ipos"]],
                                [float(I[0, 0]), float(I[0, 1]), float(I[0, 2]), float(I[1, 1]), float(I[1, 2]), float(I[2, 2])])
    cp = tool.get_contact_params()
    for k, v in opts.get("contact", {}).items():
        setattr(cp, k, v)
    tool.set_contact_params(cp)
    for h, a in enumerate(hands):                       # MuJoCo's per-pair friction (the larger of the two geoms')
        ca = a.get_contact_params()
        for k, v in opts.get("contact", {}).items():
            setattr(ca, k, v)
        a.set_contact_params(ca)
        scene.set_contact_pair_params_override(tool.get_handle(), a.get_handle(),
                                               sdp.ContactPairParamsOverride(coulomb_friction_coefficient=float(z["friction"][h])))
    w_world = Rt @ TV[0, 3:6]
    v_com = TV[0, :3] + np.cross(w_world, Rt @ z["tool_ipos"])
    tool.set_velocity([float(x) for x in v_com], [float(x) for x in w_world])
    qh = [tool.register_query(sdp.QueryType.CONTACT_POINTS), tool.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)]
    ns = int(round(dt / BASE)); per = int(round(0.02 / BASE)) // ns
    assert per * ns * BASE - 0.02 < 1e-9, "dt must divide 20 ms in 1/1500 s units"
    F, W, Ws, Fz, iters, npts = [], [], [], [], [], []
    k = 0
    tw = time.time()
    for t in range(t0, t1):
        for j in range(per):
            k += ns
            for h, a in enumerate(hands):
                a.set_root_transform(tr(Rm[k, h].reshape(3, 3), P[k, h]))
            scene.step(dt)
            Ws.append(np.array(tool.get_angular_velocity(), float))
            st = scene.get_solver_stats()
            iters.append(getattr(st, "num_non_linear_iterations", getattr(st, "non_linear_iterations", -1)) if st is not None else -1)
        pts = tool.get_contact_points_world()
        fn = 0.0
        for c in pts:
            fn += abs(float(np.dot(np.array(c.force, float), np.array(c.normal, float))))
        F.append(fn); npts.append(len(pts))
        Fz.append(float(np.array(tool.get_contact_force_world(), float)[2]))
        W.append(np.array(tool.get_angular_velocity(), float))
    wall = time.time() - tw
    pos = np.array(tool.get_root_transform().translation, float)
    off = float(np.linalg.norm(pos - TQ[-1, :3]) * 100)
    sdp.destroy_scene(scene)
    F, W, Ws = np.array(F), np.array(W), np.array(Ws)
    Fs, Wss = F[SKIP:], W[SKIP:]
    dF = np.abs(np.diff(Fs))
    return dict(force=F.tolist(), spin=W.tolist(), flip_spin=saw(np.diff(Wss, axis=0)),
                flip_spin_sub=saw(np.diff(Ws[SKIP * per:], axis=0)) if per > 1 else None,
                flip_force=saw(np.diff(Fs)), f50=float(np.median(Fs)), f95=float(np.percentile(Fs, 95)), fmax=float(Fs.max()),
                jump50=float(np.median(dF)), jump95=float(np.percentile(dF, 95)), off_cm=off, wall_s=wall,
                points_median=float(np.median(npts)), fz_median=float(np.median(Fz[SKIP:])),
                weight=float(z["tool_mass"][0] * abs(z["gravity"][2])), iters=[int(x) for x in iters])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    z = dict(np.load(a.npz, allow_pickle=False))
    sdp.initialize(num_worker_threads=a.threads)
    s0 = sdp.create_scene("defaults"); sp = s0.get_solver_params()
    print(f"superdex-physics, double precision {sdp.uses_double_precision()}; default integration {sp.integration_method}, "
          f"Newton abs_tol {sp.non_linear_solver.abs_tol:g} rel_tol {sp.non_linear_solver.rel_tol:g} max_iter {sp.non_linear_solver.max_iter}",
          flush=True)
    cpd = sdp.ContactParams()
    print(f"default contact: penalty {cpd.penalty_coefficient:g} Pa/m, smoothing half distance {cpd.penalty_smoothing_half_distance:g} m, "
          f"threshold {cpd.penalty_threshold_default:g} m, normal damping {cpd.normal_viscous_damping_coefficient:g} s/m, "
          f"elasto-plastic {cpd.prefer_elasto_plastic_friction}, presliding {cpd.presliding_displacement:g} m; "
          f"pair friction MuJoCo's per hand geom {sorted(set(np.round(z['friction'], 3).tolist()))}", flush=True)
    sdp.destroy_scene(s0)
    settings = [("20 ms (its usual step)", 0.02, {}), ("6.67 ms (our substep)", 0.02 / 3, {}), ("2 ms", 0.002, {}),
                ("20 ms, BDF2", 0.02, dict(method="BDF2")),
                ("20 ms, velocity-regularized friction", 0.02, dict(contact=dict(prefer_elasto_plastic_friction=False))),
                ("20 ms, penalty x10", 0.02, dict(contact=dict(penalty_coefficient=cpd.penalty_coefficient * 10))),
                ("20 ms, penalty /10", 0.02, dict(contact=dict(penalty_coefficient=cpd.penalty_coefficient / 10)))]
    res = {}
    for w in range(len(z["windows"])):
        t0, t1 = (int(x) for x in z["windows"][w])
        print(f"\nwindow {w}: steps {t0}-{t1} ({t0 * .02:.2f}-{t1 * .02:.2f} s)", flush=True)
        res[f"w{w}"] = {}
        for name, dt, opts in settings:
            try:
                r = run_window(z, w, dt, opts, a.threads)
            except Exception as e:                       # report and go on
                print(f"  SuperDex {name:38s}: FAILED {type(e).__name__}: {e}", flush=True); continue
            res[f"w{w}"][name] = r
            sub = f", per step {r['flip_spin_sub']:.2f}" if r["flip_spin_sub"] is not None else ""
            it = [i for i in r["iters"] if i >= 0]
            print(f"  SuperDex {name:38s}: spin flip {r['flip_spin']:.2f}{sub}; force flip {r['flip_force']:.2f}, p50 {r['f50']:.1f} N, "
                  f"p95 {r['f95']:.1f} N, max {r['fmax']:.1f} N, change p50 {r['jump50']:.1f} p95 {r['jump95']:.1f} N; tool {r['off_cm']:.1f} cm off; "
                  f"{r['points_median']:.0f} contact points, net hand force z {r['fz_median']:.2f} N (weight {r['weight']:.2f}); "
                  f"Newton its p50 {np.median(it) if it else -1:.0f}; {r['wall_s']:.0f} s", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "sdx_replay.json").write_text(json.dumps(res))
    sdp.shutdown()


if __name__ == "__main__":
    main()
