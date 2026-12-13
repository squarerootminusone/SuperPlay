"""The scene at its start pose, without the engine: compiles the MJCF with MuJoCo, solves the arm's start pose if
there is an arm, prints the numbers and draws stills from three sides. Runs on a login node (MUJOCO_GL=osmesa).

  python tools/still.py OUT [--arm iiwa14] [--arm-x -1.1] [--arm-z 0] [--shape box] [--half .03] [--half-y 0] [--half-z 0]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--arm", default="")
    ap.add_argument("--arm-x", type=float, default=-1.1)
    ap.add_argument("--arm-z", type=float, default=0.0)
    ap.add_argument("--shape", default="box")
    ap.add_argument("--half", type=float, default=0.03)
    ap.add_argument("--half-y", type=float, default=0.0)
    ap.add_argument("--half-z", type=float, default=0.0)
    ap.add_argument("--palm-z", type=float, default=0.13)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--hand", default="shadow")
    ap.add_argument("--arm-table", action="store_true")
    ap.add_argument("--visual", action="store_true", help="draw with the visual meshes (Sharpa, arm)")
    a = ap.parse_args()
    import mujoco
    from handplay import scene
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(half=a.half, shape=a.shape, half_y=a.half_y, half_z=a.half_z, arm=a.arm, arm_x=a.arm_x, arm_z=a.arm_z,
              hand=a.hand, arm_table=a.arm_table)
    xml = scene.compose(**kw)
    (out / "scene.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    L = scene.layout(m)
    q = scene.pose0(m, L)
    rec = dict(nq=m.nq, nv=m.nv, nu=m.nu, ngeom=m.ngeom, arm=bool(L["arm"]), mass=float(m.body_subtreemass[1]),
               rest_z=scene.obj_geom(a.shape, a.half, a.half_y, a.half_z)[1])
    if L["arm"]:
        home, ep, er = scene.arm_home(m, L, q, np.array([0.0, 0.0, a.palm_z]), scene.palm_down())
        q[L["base_q"]] = home
        lim = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in scene.ARM_JOINTS])
        rec.update(home=np.round(home, 3).tolist(), pos_err_mm=round(1e3 * ep, 3), rot_err_deg=round(float(np.degrees(er)), 3),
                   limit_margin_rad=round(float(np.min(np.minimum(home - lim[:, 0], lim[:, 1] - home))), 3))
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    lowest = {}                                        # the lowest point of each arm link's spheres (arm_table)
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if b.startswith("link") and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            lowest[b] = round(min(lowest.get(b, 9.0), float(d.geom_xpos[g][2] - m.geom_size[g][0])), 3)
    rec.update(arm_lowest_z=lowest, ncon_pairs=[(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)),
                                                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))) for c in d.contact[:d.ncon]])
    rec.update(palm=np.round(d.site_xpos[L["palm_site"]], 4).tolist(), ncon=int(d.ncon),
               tips_z=[round(float(d.xpos[b][2]), 3) for b in L["tip_bodies"]])
    # hold the pose for 1 s with the servos at their start targets: how far do the palm and the object move?
    d.ctrl[:] = np.clip(L["read"] @ q, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    p0 = np.array(d.site_xpos[L["palm_site"]])
    mujoco.mj_step(m, d, 500)
    rec.update(palm_drift_mm_1s=round(1e3 * float(np.linalg.norm(d.site_xpos[L["palm_site"]] - p0)), 2),
               obj_after_1s=np.round(d.xpos[L["obj_body"]], 4).tolist(), ncon_1s=int(d.ncon))
    print(json.dumps(rec))
    (out / "still.json").write_text(json.dumps(rec, indent=1))
    if a.no_render:
        return 0
    import imageio
    if a.visual:                                       # the drawing model: same joints, visual meshes
        m = mujoco.MjModel.from_xml_string(scene.compose(**kw, visual=True))
        d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    m.vis.global_.offheight, m.vis.global_.offwidth = 480, 640
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    views = [(90, -15, 2.0, (-0.4, 0, 0.3)), (150, -25, 2.0, (-0.4, 0, 0.3)), (115, -25, 0.6, (0, 0, 0.08))] if L["arm"] else [
        (115, -25, 0.6, (0, 0, 0.08)), (90, -10, 0.5, (0, 0, 0.08)), (180, -10, 0.5, (0, 0, 0.08))]
    tiles = []
    for az, el, dist, look in views:
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = look
        r.update_scene(d, cam)
        tiles.append(r.render().copy())
    imageio.imwrite(out / "still.png", np.concatenate(tiles, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
