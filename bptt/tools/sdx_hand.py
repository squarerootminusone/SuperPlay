"""The servoed-hand replay of tools/handtree.py in SuperDex Physics (Meta; superdex-physics, built from source on aarch64):
the Sharpa hand as one articulated actor (MuJoCo's bodies as links, hinges as revolute joints with the armature as joint
inertia, the position servos as a pose controller with MuJoCo's kp and kv, the elastic part saturated at the force
limit), its root a free joint tracked stiffly to the recorded palm path, the finger targets the recorded servo targets held over each
20 ms control step; the tool a free rigid body; MuJoCo's per-pair friction; no hand-hand contact, no table.

  python tools/sdx_hand.py HANDTREE_NPZ OUT [--windows 1,2,3,4] [--threads 16]

Per window and setting prints, at the control steps after the first 3, the tool's spin flipping, the hand-tool normal
force (sum over contact points of |force . normal|) flipping, change per control step p50 and p95, p50, max, the tool's
distance from the recording at the end, and the finger angles' gap to the recording; writes OUT/sdx_hand.json.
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
EDGE = 0.005
# SuperDex's defaults (Newton max_iter 4, force ramped in over 2 x 5 mm of penetration from 1 mm out) are for larger
# real-time scenes; at a fingertip grasp's millimetres they hold the tool with a few newtons and it slips. For the hand:
HAND_CONTACT = dict(penalty_smoothing_half_distance=0.0005, penalty_threshold_default=0.0)
HAND_SOLVER = dict(max_iter=50, tol=1e-6)


def quat_of_mat(R):
    M = np.eye(4); M[:3, :3] = R
    return trimesh.transformations.quaternion_from_matrix(M)        # w x y z


def mat_of_quat(q):
    return trimesh.transformations.quaternion_matrix(q)[:3, :3]


def sq(q):                                               # MuJoCo w x y z -> SuperDex
    return sdp.Quaternion(x=float(q[1]), y=float(q[2]), z=float(q[3]), w=float(q[0]))


def tr_q(q, p):
    return sdp.TransformRT(rotation=sq(q), translation=[float(v) for v in p])


def mesh(V, F, edge):
    m = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, int), process=True)
    if not m.is_watertight or not m.is_winding_consistent:
        m = m.convex_hull
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=edge)
    m = trimesh.Trimesh(v, f, process=True); m.fix_normals()
    return m


def shape(m):
    return sdp.create_tri_mesh_shape(coordinates=np.ascontiguousarray(np.asarray(m.vertices, np.float64).reshape(-1)),
                                     connectivity=np.ascontiguousarray(np.asarray(m.faces, np.int32).reshape(-1)))


def inertia6(iquat, diag):
    R = mat_of_quat(iquat); I = R @ np.diag(diag) @ R.T
    return [float(I[0, 0]), float(I[0, 1]), float(I[0, 2]), float(I[1, 1]), float(I[1, 2]), float(I[2, 2])]


def saw(D):
    D = np.asarray(D, float)
    D = D[:, None] if D.ndim == 1 else D
    return float(-np.mean((D[1:] * D[:-1]).sum(-1)) / max(np.mean((D ** 2).sum(-1)), 1e-12))


def run(z, w, dt, opts):
    t0, t1 = (int(x) for x in z["windows"][w])
    nb = int(z["n_body"][0]); edge = opts.get("edge", EDGE)
    scene = sdp.create_scene(f"hand w{w}")
    scene.set_gravity([float(x) for x in z["gravity"]])
    sp = scene.get_solver_params()
    if "method" in opts:
        sp.integration_method = getattr(sdp.IntegrationMethod, opts["method"])
    sp.non_linear_solver.max_iter = opts.get("max_iter", HAND_SOLVER["max_iter"])
    sp.non_linear_solver.abs_tol = opts.get("tol", HAND_SOLVER["tol"])
    if "rel_tol" in opts:
        sp.non_linear_solver.rel_tol = opts["rel_tol"]
    scene.set_solver_params(sp)
    contact = {**HAND_CONTACT, **opts.get("contact", {})}
    links, joints, mus = [], [], []
    for i in range(nb):
        L = sdp.ArticulatedLinkParams()
        L.name = str(z[f"b{i}_name"][0]); L.parent_link = int(z[f"b{i}_parent"][0]); L.layer = "hand"
        for k, v in contact.items():
            setattr(L.contact, k, v)
        ng = int(z[f"b{i}_ngeom"][0])
        if ng:
            parts = [mesh(z[f"b{i}_g{k}_V"], z[f"b{i}_g{k}_F"], edge) for k in range(ng)]
            mm = parts[0] if ng == 1 else trimesh.boolean.union(parts, engine="manifold")
            L.shape = shape(mm)
            mus.append(float(max(z[f"b{i}_g{k}_mu"][0] for k in range(ng))))
        else:
            L.is_colliding = False
            mus.append(None)
        L.mass = float(max(z[f"b{i}_mass"][0], 1e-6))
        L.center_of_mass = [float(v) for v in z[f"b{i}_ipos"]]
        L.moment_of_inertia = inertia6(z[f"b{i}_iquat"], np.maximum(z[f"b{i}_inertia"], 1e-10))
        if float(z[f"b{i}_gravcomp"][0]) >= 1.0:
            L.has_gravity = False
        J = sdp.ArticulatedJointParams()
        if i == 0:                                     # free, tracked stiffly to the recorded palm path (a moved
            J.type = sdp.ArticulatedJointType.FREE     # HARD root teleports and leaves the tool behind)
        else:
            J.type = sdp.ArticulatedJointType.REVOLUTE
            J.parent_link_from_joint = tr_q(z[f"b{i}_quat"], z[f"b{i}_pos"])
            ax = np.asarray(z[f"b{i}_axis"], float)
            J.axis = [float(v) for v in ax]
            lo, hi = (float(v) for v in z[f"b{i}_range"])
            J.min_limit = [float(v) for v in ax * lo]; J.max_limit = [float(v) for v in ax * hi]
            J.limit_stiffness = opts.get("limit_k", 1e3)
            J.inertia = float(z[f"b{i}_armature"][0])
        links.append(L); joints.append(J)
    P, R4 = z[f"w{w}_palm_pos"], z[f"w{w}_palm_quat"]
    hand = scene.create_articulated_actor(name="sharpa", world_from_root=tr_q(R4[0], P[0]), links=links, joints=joints)
    nd = hand.get_num_dofs()
    pc = sdp.PoseControllerParams()
    jt = []
    for i in range(nb):
        p = sdp.PoseTrackingParams()
        if i == 0:
            p.stiffness, p.damping = opts.get("root_k", 2e4), opts.get("root_c", 300.0)
        else:
            kp, kv = float(z[f"b{i}_kp"][0]), float(z[f"b{i}_kv"][0])
            p.stiffness, p.damping = kp, kv
            if not opts.get("noclamp"):
                p.saturation = float(np.max(np.abs(z[f"b{i}_flim"]))) / kp
        jt.append(p)
    pc.joint_tracking = jt
    # the palm (root link) held to its target by link tracking: joint tracking does not act on a Free root
    lp, lr = [], []
    for i in range(nb):
        q, r = sdp.PoseTrackingParams(), sdp.PoseTrackingParams()
        if i == 0:
            q.stiffness, q.damping = opts.get("root_k", 2e4), opts.get("root_c", 300.0)
            r.stiffness, r.damping = opts.get("root_kr", 500.0), opts.get("root_cr", 3.0)
        lp.append(q); lr.append(r)
    pc.link_pos_tracking, pc.link_rot_tracking = lp, lr
    hand.add_articulated_pose_controller(pc)
    fq0 = np.asarray(z[f"w{w}_fq"][0], float)
    assert nd == len(fq0) + 6, (nd, len(fq0))
    rd = np.zeros(6, np.float32)

    def root_dofs(k):
        sdp.experimental.get_articulated_root_dofs_from_link_transform(hand, tr_q(R4[k], P[k]), rd)
        return rd.astype(np.float64).copy()
    r0, r1 = root_dofs(0), root_dofs(1)
    hand.set_articulated_pose_from_joints(np.r_[r0, fq0].astype(np.float32))
    hand.set_articulated_joint_velocities(np.r_[(r1 - r0) / BASE, z[f"w{w}_fv"][0]].astype(np.float32))
    scene.enable_layer_contact_symmetric("hand", "hand", False)
    parts = [mesh(z[f"tool_V{k}"], z[f"tool_F{k}"], edge) for k in range(int(z["n_tool"][0]))]
    tm = parts[0] if len(parts) == 1 else trimesh.boolean.union(parts, engine="manifold")
    TQ, TV = z[f"w{w}_tool_q"], z[f"w{w}_tool_v"]
    tool = scene.create_rigid_actor(name="tool", shape=shape(tm), is_static=False, world_from_local=tr_q(TQ[0, 3:7], TQ[0, :3]))
    tool.set_inertia_properties(float(z["tool_mass"][0]), [float(v) for v in z["tool_ipos"]], inertia6(z["tool_iquat"], z["tool_inertia"]))
    Rt = mat_of_quat(TQ[0, 3:7]); ww = Rt @ TV[0, 3:6]
    tool.set_velocity([float(x) for x in TV[0, :3] + np.cross(ww, Rt @ z["tool_ipos"])], [float(x) for x in ww])
    cp = tool.get_contact_params()
    for k, v in contact.items():
        setattr(cp, k, v)
    tool.set_contact_params(cp)
    nested = list(hand.get_nested_link_actors())
    for i, h in enumerate(nested):
        if mus[i] is not None:
            scene.set_contact_pair_params_override(tool.get_handle(), h, sdp.ContactPairParamsOverride(coulomb_friction_coefficient=mus[i]))
    qh = tool.register_query(sdp.QueryType.CONTACT_POINTS)
    ns = int(round(dt / BASE)); per = int(round(0.02 / BASE)) // ns
    F, W, gap, palm_err = [], [], [], []
    k = 0; tw = time.time()
    pose = np.zeros(nd, np.float32)
    for ti, t in enumerate(range(t0, t1)):
        u = np.asarray(z[f"w{w}_ctrl"][ti], float)
        for j in range(per):
            ra, k = root_dofs(k), k + ns
            rb = root_dofs(k)
            hand.set_articulated_target_pose(np.r_[rb, u].astype(np.float32))
            hand.set_articulated_target_velocity(np.r_[(rb - ra) / dt, np.zeros(len(u))].astype(np.float32))
            scene.step(dt)
        fn = 0.0
        for c in tool.get_contact_points_world():
            fn += abs(float(np.dot(np.array(c.force, float), np.array(c.normal, float))))
        F.append(fn); W.append(np.array(tool.get_angular_velocity(), float))
        pl = scene.get_actor(nested[0]).get_root_transform()
        palm_err.append(np.linalg.norm(np.array(pl.translation, float) - P[k]) * 1000)
        hand.get_articulated_pose(pose); gap.append(np.abs(pose[6:] - z[f"w{w}_fq"][ti + 1]).mean())
    wall = time.time() - tw
    off = float(np.linalg.norm(np.array(tool.get_root_transform().translation, float) - TQ[-1, :3]) * 100)
    sdp.destroy_scene(scene)
    F, W = np.array(F)[SKIP:], np.array(W)[SKIP:]
    dF = np.abs(np.diff(F))
    return dict(force=F.tolist(), flip_spin=saw(np.diff(W, axis=0)), flip_force=saw(np.diff(F)), jump50=float(np.median(dF)),
                jump95=float(np.percentile(dF, 95)), f50=float(np.median(F)), fmax=float(F.max()), off_cm=off,
                gap_deg=float(np.degrees(np.mean(gap))), palm_mm=float(np.max(palm_err)), wall_s=wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("--windows", default="1,2,3,4")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--sweep", action="store_true", help="Newton iterations per step instead: exactly 1, 2, 3, 4, 6, 8 "
                    "(tolerances 0) and 50 at 1e-6, at 20 and 6.67 ms; each against the 50-iteration run of its step")
    a = ap.parse_args()
    z = dict(np.load(a.npz))
    sdp.initialize(num_worker_threads=a.threads)
    s0 = sdp.create_scene("defaults"); sp = s0.get_solver_params(); cpd = sdp.ContactParams()
    print(f"superdex-physics: double {sdp.uses_double_precision()}, integration {sp.integration_method}, Newton tol "
          f"{sp.non_linear_solver.abs_tol:g}/{sp.non_linear_solver.rel_tol:g}, max_iter {sp.non_linear_solver.max_iter}; contact "
          f"penalty {cpd.penalty_coefficient:g} Pa/m, smoothing {cpd.penalty_smoothing_half_distance:g} m, threshold "
          f"{cpd.penalty_threshold_default:g} m, normal damping {cpd.normal_viscous_damping_coefficient:g}, elasto-plastic "
          f"{cpd.prefer_elasto_plastic_friction}", flush=True)
    sdp.destroy_scene(s0)
    settings = [("20 ms", 0.02, {}), ("6.67 ms (our substep)", 0.02 / 3, {}),
                ("20 ms, its default contact and solver", 0.02, dict(contact=dict(penalty_smoothing_half_distance=0.005,
                 penalty_threshold_default=0.001), max_iter=4, tol=1e-3)),
                ("20 ms, velocity-regularized friction", 0.02, dict(contact=dict(prefer_elasto_plastic_friction=False))),
                ("20 ms, penalty x10", 0.02, dict(contact=dict(penalty_coefficient=cpd.penalty_coefficient * 10))),
                ("20 ms, BDF2", 0.02, dict(method="BDF2"))]
    if a.sweep:
        settings = [(f"{lab}, Newton {k}", dt, dict(max_iter=k, tol=0.0, rel_tol=0.0) if k < 50 else {})
                    for lab, dt in (("20 ms", 0.02), ("6.67 ms", 0.02 / 3)) for k in (1, 2, 3, 4, 6, 8, 50)]
    res = {}
    for w in [int(x) for x in a.windows.split(",")]:
        t0, t1 = (int(x) for x in z["windows"][w])
        print(f"\nwindow {w}: steps {t0}-{t1} ({t0 * .02:.2f}-{t1 * .02:.2f} s)", flush=True)
        res[f"w{w}"] = {}
        for name, dt, opts in settings:
            try:
                r = run(z, w, dt, opts)
            except Exception as e:
                print(f"  SuperDex {name:38s}: FAILED {type(e).__name__}: {e}", flush=True); continue
            res[f"w{w}"][name] = r
            print(f"  SuperDex {name:38s}: spin flip {r['flip_spin']:5.2f}; force flip {r['flip_force']:5.2f}, change p50 {r['jump50']:5.2f} "
                  f"p95 {r['jump95']:5.1f} N, p50 {r['f50']:5.1f} N, max {r['fmax']:5.1f} N; tool {r['off_cm']:4.1f} cm off; fingers "
                  f"{r['gap_deg']:.1f} deg from the recording, palm within {r['palm_mm']:.1f} mm; {r['wall_s']:.0f} s", flush=True)
        if a.sweep:     # each run's force against its step's 50-iteration run: rms difference / mean force
            for lab in ("20 ms", "6.67 ms"):
                ref = res[f"w{w}"].get(f"{lab}, Newton 50")
                for k in (1, 2, 3, 4, 6, 8):
                    r = res[f"w{w}"].get(f"{lab}, Newton {k}")
                    if ref and r:
                        f, f0 = np.array(r["force"]), np.array(ref["force"])
                        print(f"  {lab} Newton {k}: force off the converged one by {np.sqrt(np.mean((f - f0) ** 2)) / max(f0.mean(), 1e-9) * 100:5.1f}% rms, "
                              f"tool {r['off_cm']:.1f} cm vs {ref['off_cm']:.1f} cm off", flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "sdx_hand.json").write_text(json.dumps(res))
    sdp.shutdown()


if __name__ == "__main__":
    main()
