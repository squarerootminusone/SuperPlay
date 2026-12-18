"""Side-by-side clips of recorded rollouts (bptt/tools/record.py, same seed: the same tools and starts).
  MUJOCO_GL=egl python clips.py OUT REC_A "label A" REC_B "label B" [--n 3] [--size 540 720]
Episodes: the n of REC_A nearest to its median number of goals within the clip, of distinct tool kinds. The goal is the pale tool
(green for 0.3 s when it is reached); the counter is the goals reached so far. One mp4 per episode and recording, 25
fps, real time."""
import argparse, json
from pathlib import Path
import mujoco, numpy as np, imageio
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("recs", nargs="+"); ap.add_argument("--n", type=int, default=3)
ap.add_argument("--size", type=int, nargs=2, default=[540, 720]); ap.add_argument("--view", type=float, nargs=3, default=[115, -22, 1.15])
ap.add_argument("--pick", type=int, nargs="*"); ap.add_argument("--seconds", type=float, default=20)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
recs = [(Path(a.recs[i]), a.recs[i + 1]) for i in range(0, len(a.recs), 2)]
meta = json.loads((recs[0][0] / "record.json").read_text())["episodes"]
G0 = np.load(recs[0][0] / "record.npz")["goals"]; g = G0[min(len(G0) - 1, int(a.seconds * 50))].astype(int); med = np.median(g); pick, kinds = [], set()
common = set.intersection(*[{e["env"] for e in json.loads((r / "record.json").read_text())["episodes"]} for r, _ in recs])  # scenes kept in every recording
for i in np.argsort(np.abs(g - med), kind="stable"):
    if meta[i]["env"] in common and meta[i]["kind"] not in kinds and len(pick) < a.n: pick.append(int(i)); kinds.add(meta[i]["kind"])
pick = a.pick or pick
print("median goals", med, "picked", [(i, meta[i]["kind"], int(g[i])) for i in pick], flush=True)
H, W = a.size
font = ImageFont.load_default(size=20)


def geoms_of(mm, ob):
    o = []
    for k in range(mm.ngeom):
        if int(mm.geom_bodyid[k]) == ob and (mm.geom_contype[k] or mm.geom_conaffinity[k]):
            R = np.zeros(9); mujoco.mju_quat2Mat(R, mm.geom_quat[k])
            o.append((int(mm.geom_type[k]), mm.geom_size[k].copy(), mm.geom_pos[k].copy(), R.reshape(3, 3), mm.geom_rgba[k].copy()))
    return o


def add(scn, t, size, pos, R, rgba):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], t, np.asarray(size, float), np.asarray(pos, float), np.asarray(R, float).ravel(), np.asarray(rgba, np.float32)); scn.ngeom += 1


m = mujoco.MjModel.from_binary_path(str(recs[0][0] / "model_vis.mjb"))
m.vis.global_.offheight, m.vis.global_.offwidth = H, W
ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
for k in range(m.ngeom):
    if int(m.geom_bodyid[k]) == ob: m.geom_rgba[k, 3] = 0.0
r, d, cam = mujoco.Renderer(m, H, W), mujoco.MjData(m), mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.azimuth, cam.elevation, cam.distance = a.view; cam.lookat[:] = [0.0, 0.0, 0.2]
for j, (rec, label) in enumerate(recs):
    z = np.load(rec / "record.npz"); info = json.loads((rec / "record.json").read_text())["episodes"]
    for env in [meta[i]["env"] for i in pick]:
        e = next(i for i, x in enumerate(info) if x["env"] == env)
        assert info[e]["oid"] == next(x["oid"] for x in meta if x["env"] == env), "the recordings do not share their tools"
        G = geoms_of(mujoco.MjModel.from_binary_path(str(rec / f"model_e{e}.mjb")), ob)
        q, gp, gR, n = z["qpos"][:, e], z["goal_pos"][:, e], z["goal_R"][:, e].reshape(-1, 3, 3), z["goals"][:, e]
        fr = []
        for t in range(0, min(len(q) - 1, int(a.seconds * 50)), 2):
            d.qpos[:] = q[t]; mujoco.mj_forward(m, d); r.update_scene(d, cam)
            p, R = d.xpos[ob].copy(), d.xmat[ob].reshape(3, 3).copy(); new = n[t] > n[max(0, t - 15)]
            for ty, s, gpos, gm, c in G:
                add(r.scene, ty, s, p + R @ gpos, R @ gm, [*c[:3], 1.0]); add(r.scene, ty, s, gp[t] + gR[t] @ gpos, gR[t] @ gm, [.2, .85, .3, .55] if new else [1, 1, 1, .35])
            im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, W, 32], fill=(30, 30, 30))
            dr.text((10, 5), f"{label}    goals: {int(n[t])}    {t * 0.02:4.1f} s", font=font, fill=(255, 255, 255)); fr.append(np.asarray(im))
        imageio.mimwrite(out / f"ep{env}_{j}.mp4", fr, fps=25, quality=7, macro_block_size=1)
        print("CLIP", env, label, info[e]["kind"], "goals", int(n[-1]), "in the clip", int(n[min(len(n) - 1, int(a.seconds * 50))]), len(fr), flush=True)
