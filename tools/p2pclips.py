"""Failures of the released play policy, recorded in PhysX for drawing elsewhere.

Runs the released play policy (KUKA iiwa 14 + Sharpa hand, Isaac Lab / PhysX) with the evaluation settings of the
published code for STEPS control steps and records every env's state and its terminations. A failure is a goal attempt
ended by the object falling (below 10 cm above the env origin) or by the time per goal running out (the env's own
termination reasons). For up to CLIPS failures (falls and timeouts alternating, distinct envs) the last SECONDS
before the failure are exported, every other control step (30 fps): joint positions (with the joint names), the world
poses of the object, the goal marker, the table and the robot root, and the meshes of that env's object, goal marker
and table in their body frames (USD points and triangles, with their display colours). Isaac Sim's RTX camera does not
run on the GH200 (no RT cores: librtx.scenedb crashes), so the drawing is done in MuJoCo with the same robot
(bptt/tools/p2prender.py). Writes OUT/clips.npz and OUT/clips.json. Inside the Isaac Lab image, cwd = the repo:

    /isaac-sim/python.sh -u <this file> --out DIR [--num-envs 128] [--steps 1800] [--clips 6] [--seconds 6]

--mode episodes instead records whole episodes from the first reset: for each env the steps until its first fall or
timeout (at most SECONDS), the CLIPS // 2 envs with the most goals in that time and the rest from the envs with none
(falls and timeouts alternating). --mode first does the same for the first CLIPS envs in order, whatever happens in them
(the pool is shuffled, so these are mixed tools), and writes OUT/episodes.npz: for every env its tool, the step its first
episode ends, and per step the goals reached, the goal pose, how far the goal's centre is from the arm's joint 2 and how
high the tool's lowest point is above the table top in the goal pose. --tol pins the goal tolerance (success_tolerance = target_success_tolerance), so the
curriculum cannot move it. The goals reached so far are exported per frame (c<k>_succ).
--contacts N also records PhysX's contacts of envs 0..N-1 at every exported frame (contact reporting switched on for the
robot's links and the object at spawn; PhysX tensors RigidContactView): every link of the arm and hand against the object,
and the object against the table, per contact its point, normal, normal force (impulse / physics dt),
separation, friction force where PhysX gives one per contact, the link and the partner. Exported per clip as c<k>_con
(rows: link index, or -1 for the table, partner (0 a link on the object, 1 the object on the table), point 3, normal 3,
normal force, separation, friction 3) and c<k>_cstart (first row of each frame). The object is PhysX's sensor body and
the links and the table its filters (the robot asset is instanced and takes no contact report); the normal points from
the filter body into the object, so the force on the object is normal force x normal.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--num-envs", type=int, default=128)
p.add_argument("--steps", type=int, default=1800)
p.add_argument("--clips", type=int, default=6)
p.add_argument("--seconds", type=float, default=6.0)
p.add_argument("--assets-per-type", type=int, default=8)
p.add_argument("--checkpoint", default="pretrained_policy/model.pth")
p.add_argument("--mode", choices=("failures", "episodes", "first"), default="failures")
p.add_argument("--tol", type=float, default=0.0, help="pin the goal tolerance (m); 0 keeps the config's")
p.add_argument("--contacts", type=int, default=0, help="record PhysX contacts of the first this many envs")
p.add_argument("--probe", action="store_true", help="with --contacts: print the contact views and the first frames' "
               "contacts, then stop")
args = p.parse_args()
sys.path.insert(0, str(Path.cwd()))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
t0 = time.time()
from isaaclab.app import AppLauncher  # noqa: E402

lp = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(lp)
la, _ = lp.parse_known_args([])
la.headless, la.enable_cameras = True, False
app = AppLauncher(la).app

import importlib  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from evaluation.eval_isaacsim import EVAL_DR_OFF_OVERRIDES, _configure_agent, _load_env_cfg, _set_attr_path  # noqa: E402
from isaacsimenvs.utils.rlgames_utils import register_rlgames_env  # noqa: E402
from rl_games.torch_runner import Runner, _load_checkpoint_weights  # noqa: E402

TASK, AGENT = "Isaacsimenvs-Play-Direct-v0", "rl_games_sapg_cfg_entry_point"
if args.contacts:                                      # contact reporting on the robot's links and the object, at spawn
    import isaacsimenvs.tasks.play.utils.scene_utils as su
    _rob, _rig = su.build_robot_articulation_usd_cfg, su.build_rigid_object_cfg

    def _rob_c(*a, **k):
        c = _rob(*a, **k)
        c.spawn.activate_contact_sensors = True
        return c

    def _rig_c(prim_path, usd_paths):
        c = _rig(prim_path, usd_paths)
        if prim_path.endswith("/Object"):
            c.spawn.activate_contact_sensors = True
        return c
    su.build_robot_articulation_usd_cfg, su.build_rigid_object_cfg = _rob_c, _rig_c
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
n = args.num_envs
cfg = _load_env_cfg(TASK)
cfg.scene.num_envs = n
cfg.sim.device = "cuda:0"
for k, v in EVAL_DR_OFF_OVERRIDES.items():
    _set_attr_path(cfg, k, v)
cfg.assets.num_assets_per_type = args.assets_per_type
if args.tol > 0:
    _set_attr_path(cfg, "termination.success_tolerance", args.tol)
    _set_attr_path(cfg, "termination.target_success_tolerance", args.tol)
mod, cls = gym.spec(TASK).entry_point.split(":")
env = getattr(importlib.import_module(mod), cls)(cfg=cfg)
agent_cfg = _configure_agent(TASK, AGENT, rl_device="cuda:0", num_envs=n, deterministic=True, games=10 ** 9,
                             extra_overrides={})
clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
clip_act = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
wrapped = register_rlgames_env(env, rl_device="cuda:0", clip_obs=clip_obs, clip_actions=clip_act)
runner = Runner()
runner.load(agent_cfg)
runner.reset()
player = runner.create_player()
player.set_weights(_load_checkpoint_weights(player, args.checkpoint))
player.has_batch_dimension = True
player.reset()
obs = player.env_reset(wrapped)
dt = float(env.step_dt)
print(f"READY {time.time() - t0:.0f} s, control step {dt:.5f} s, episode (per goal) {float(cfg.episode_length_s)} s, "
      f"envs {n}", flush=True)
orig = env.scene.env_origins


def pose(obj):
    return torch.cat([obj.data.root_pos_w, obj.data.root_quat_w], -1).clone()


corners, tool = env._object_collision_corners, [Path(env._object_urdf_paths[int(i)]).stem for i in env._object_asset_index_per_env]
from isaacsimenvs.tasks.play.utils.goal_table_clearance import _rotate  # noqa: E402
J2 = [i for i, b in enumerate(env.robot.body_names) if b.endswith("link_2")][0]
rec = dict(q=[], op=[], gp=[], tp=[], fall=[], timeout=[], succ=[], low=[], far=[])
bnames = list(env.robot.body_names)                    # two links for the alignment: the arm's base and its last link
BL = [i for i, n in enumerate(bnames) if n.endswith("link_0") or n.endswith("link0")][:1] + \
     [i for i, n in enumerate(bnames) if n.endswith("link_7")][:1]   # (the palm is merged into link 7)
print("BODIES", bnames, "aligned on", [bnames[i] for i in BL], flush=True)
rec["bp"] = []
CON = None
if args.contacts:
    import re
    import omni.physics.tensors.impl.api as physx_t
    sv = physx_t.create_simulation_view("torch")
    sv.set_subspace_roots("/")
    glob = lambda path: re.sub(r"env_[0-9]+", "env_*", path)
    env_of = lambda paths: [int(re.search(r"env_([0-9]+)", x).group(1)) for x in paths]
    obj_p = glob(env.object.root_physx_view.prim_paths[0])
    tab_p = glob(env.table.root_physx_view.prim_paths[0])
    LP = env.robot.root_physx_view.link_paths
    link_p = [x for x in LP if "/env_0/" in x] if isinstance(LP[0], str) else list(LP[0])
    lnames = [lp.rsplit("/", 1)[1] for lp in link_p]
    # the robot asset is instanced, so its links take no contact report: the object is the sensor, every link (one pattern
    # each) and the table its filters
    lglob = glob(link_p[0].rsplit("/", 1)[0])
    v_obj = sv.create_rigid_contact_view(obj_p, filter_patterns=[f"{lglob}/{x}" for x in lnames] + [tab_p],
                                         max_contact_data_count=64 * n * (len(lnames) + 1))
    o_env = env_of(v_obj.sensor_paths)
    print(f"CONTACT_VIEWS object {obj_p} sensors {v_obj.sensor_count} filters {v_obj.filter_count} (links {len(lnames)} "
          f"+ table {tab_p}); first sensors {list(v_obj.sensor_paths[:2])}", flush=True)
    pdt = float(env.physics_dt)
    CON, PV = [], None

    def grab(view, senv, slink, partner0):
        """Rows of the contacts of sensors in envs < args.contacts: env, link, partner, point, normal, force, sep, friction."""
        f, pt, nrm, sep, cnt, st = view.get_contact_data(pdt)
        try:
            ff, fpt, fcnt, fst = view.get_friction_data(pdt)
        except Exception:
            ff = fcnt = fst = None
        f, pt, nrm, sep, cnt, st = (x.cpu().numpy() for x in (f, pt, nrm, sep, cnt, st))
        if ff is not None:
            ff, fcnt, fst = ff.cpu().numpy(), fcnt.cpu().numpy(), fst.cpu().numpy()
        rows, nl = [], len(lnames)
        for si, e_ in enumerate(senv):
            if e_ >= args.contacts:
                continue
            for fi in range(cnt.shape[1]):
                c_, s_ = int(cnt[si, fi]), int(st[si, fi])
                if not c_:
                    continue
                fr_ = np.zeros((c_, 3), np.float32)
                if ff is not None and int(fcnt[si, fi]) == c_:
                    fr_ = ff[int(fst[si, fi]):int(fst[si, fi]) + c_].reshape(c_, 3)
                R = np.zeros((c_, 16), np.float32)
                R[:, 0], R[:, 1], R[:, 2] = e_, (fi if fi < nl else -1), (0 if fi < nl else 1)
                R[:, 3:6], R[:, 6:9] = pt[s_:s_ + c_].reshape(c_, 3), nrm[s_:s_ + c_].reshape(c_, 3)
                R[:, 9], R[:, 10] = f[s_:s_ + c_].reshape(c_), sep[s_:s_ + c_].reshape(c_)
                R[:, 11:14] = fr_
                rows.append(R)
        return np.concatenate(rows) if rows else np.zeros((0, 16), np.float32)
for k in range(args.steps):
    action = player.get_action(obs, is_deterministic=True)
    obs, _r, _d, _i = player.env_step(wrapped, action)
    tr = env._termination_reasons
    rec["fall"].append(tr["fall"].clone())
    rec["timeout"].append(tr["timeout"].clone())
    rec["q"].append(env.robot.data.joint_pos.clone())
    rec["op"].append(pose(env.object))
    rec["gp"].append(pose(env.goal_viz))
    rec["tp"].append(pose(env.table))
    g = rec["gp"][-1]
    rec["low"].append(g[:, 2] + _rotate(g[:, 3:7], corners)[..., 2].min(-1).values - rec["tp"][-1][:, 2] - env._table_half_height)
    rec["far"].append((g[:, :3] - env.robot.data.body_pos_w[:, J2]).norm(dim=-1))
    rec["succ"].append(env._successes.clone())
    rec["bp"].append(torch.cat([env.robot.data.body_pos_w[:, BL], env.robot.data.body_quat_w[:, BL]], -1).clone())
    if CON is not None and args.probe and k % 40 == 37:
        PV = env.object.data.root_lin_vel_w.cpu().numpy().copy()
    if CON is not None:
        CON.append(grab(v_obj, o_env, None, None))
        if args.probe and k < 400 and k % 40 == 39:
            R_ = CON[-1]
            FM = v_obj.get_contact_force_matrix(pdt).cpu().numpy()          # (sensors, filters, 3): per pair, world
            NF = v_obj.get_net_contact_forces(pdt).cpu().numpy()            # (sensors, 3): all contacts of the object
            ms = env.object.root_physx_view.get_masses().cpu().numpy().reshape(len(o_env), -1).sum(-1)
            vel = env.object.data.root_lin_vel_w.cpu().numpy()
            acc = (vel - PV) / (2 * dt) if PV is not None else np.zeros_like(vel)
            for si in range(min(4, len(o_env))):
                e_ = o_env[si]
                need = ms[si] * (acc[e_] - np.array([0, 0, -9.81]))         # the contact force the motion asks for
                sel = R_[R_[:, 0] == e_]
                print(f"PROBE_F step {k} env {e_} mass {ms[si]:.3f} kg z {float(rec['op'][-1][e_, 2]):.3f}: m(a-g) {np.round(need, 2)}; "
                      f"net {np.round(NF[si], 2)}; matrix sum links {np.round(FM[si, :-1].sum(0), 2)} table {np.round(FM[si, -1], 2)}; "
                      f"rows {len(sel)} sum fn*n {np.round((sel[:, 9:10] * sel[:, 6:9]).sum(0), 2)} sum friction {np.round(sel[:, 11:14].sum(0), 2)}", flush=True)
            ob = rec["op"][-1][:, :3].cpu().numpy()
            for part in (0, 1):
                sel = R_[R_[:, 2] == part]                  # partner 0: a link on the object, 1: the object on the table
                if len(sel):
                    e0 = sel[:, 0].astype(int)
                    away = ((ob[e0] - sel[:, 3:6]) * sel[:, 6:9]).sum(-1)       # normal along (object centre - point)
                    print(f"PROBE step {k} partner {'object' if part == 0 else 'table'} contacts {len(sel)} "
                          f"links {sorted(set(sel[:, 1].astype(int).tolist()))[:12]} fn med {np.median(sel[:, 9]):.3f} max {sel[:, 9].max():.3f} "
                          f"normal.z mean {sel[:, 8].mean():.2f} normal along obj-centre minus point: share>0 {(away > 0).mean():.2f} "
                          f"sep med {np.median(sel[:, 10]):.4f} friction |f| med {np.median(np.linalg.norm(sel[:, 11:14], axis=-1)):.3f}", flush=True)
        if args.probe and k == 400:
            print("PROBE_DONE", flush=True); sys.stdout.flush(); os._exit(0)
rec = {key: torch.stack(v).cpu() for key, v in rec.items()}
fall, tout = rec["fall"].numpy(), rec["timeout"].numpy()
L = int(round(args.seconds / dt))
print(f"ROLLOUT {time.time() - t0:.0f} s: falls {int(fall.sum())}, timeouts {int(tout.sum())}, "
      f"goals reached {int(rec['succ'][-1].sum())}", flush=True)
# failure events (step k: the state at k is already the reset one, the clip ends at k - 1), the attempt's start
# = the last goal hit or reset before it
events = []
for kind, arr in (("fall", fall), ("timeout", tout)):
    for k, e in zip(*np.nonzero(arr)):
        if k - 1 - L < 0:
            continue
        s = rec["succ"][:k, e].numpy()
        hits = np.nonzero(np.diff(s) != 0)[0]
        start = int(hits[-1] + 1) if len(hits) else 0
        events.append(dict(kind=kind, env=int(e), end=int(k - 1), start=max(start, int(k - 1 - L)),
                           attempt_s=round((k - 1 - start) * dt, 2), goals_before=int(s[-1])))
picked, used = [], set()
if args.mode in ("episodes", "first"):
    events = []
    S = rec["succ"].numpy()
    for e in range(n):
        ends = np.nonzero(fall[:, e] | tout[:, e])[0]
        end = int(min(ends[0] - 1 if len(ends) else args.steps - 1, L))
        kind = ("fall" if fall[end + 1, e] else "timeout") if end + 1 < args.steps and (fall[end + 1, e] or tout[end + 1, e]) else "running"
        events.append(dict(kind=kind, env=e, end=end, start=0, attempt_s=round(end * dt, 2), goals_before=0,
                           goals=int(S[end, e])))
    if args.mode == "first":
        done = np.array([ev["end"] for ev in events])
        np.savez_compressed(out / "episodes.npz", dt=dt, end=done, kind=np.array([ev["kind"] for ev in events]), tool=np.array(tool),
                            succ=S[:L + 1].astype(np.int16), low=rec["low"].numpy()[:L + 1], far=rec["far"].numpy()[:L + 1],
                            gp=rec["gp"].numpy()[:L + 1], op=rec["op"].numpy()[:L + 1])
        g = np.array([ev["goals"] for ev in events])
        print(f"EPISODES {n}: goals per episode {g.mean():.2f}, median {np.median(g)}, at least one {(g > 0).mean():.3f}, ends " +
              str({k: sum(ev["kind"] == k for ev in events) for k in ("fall", "timeout", "running")}), flush=True)
    best = sorted([ev for ev in events if ev["goals"] > 0], key=lambda ev: -ev["goals"])[:args.clips // 2]
    picked = list(best)
    used = {ev["env"] for ev in picked}
    rest = [ev for ev in events if ev["goals"] == 0]
    for kind in ("fall", "timeout", "running") * args.clips:
        if len(picked) >= args.clips:
            break
        for ev in rest:
            if ev["kind"] == kind and ev["env"] not in used:
                picked.append(ev); used.add(ev["env"]); break
    if args.mode == "first":
        picked = [dict(ev, tool=tool[ev["env"]]) for ev in events[:args.clips]]
        used = {ev["env"] for ev in picked}
    for ev in events:                                  # (fill up if some kinds are missing)
        if len(picked) >= args.clips:
            break
        if ev["env"] not in used:
            picked.append(ev); used.add(ev["env"])
    events = []
for kind in ("fall", "timeout") * args.clips:
    for ev in events:
        if ev["kind"] == kind and ev["env"] not in used:
            picked.append(ev)
            used.add(ev["env"])
            break
    if len(picked) >= args.clips:
        break
print(f"EVENTS {len(events)} picked {json.dumps(picked)}", flush=True)
from pxr import Usd, UsdGeom  # noqa: E402
import omni.usd  # noqa: E402

stage = omni.usd.get_context().get_stage()
xc = UsdGeom.XformCache()


def meshes(path):
    """The shapes under a prim, in its frame: meshes (points (V, 3), triangles (F, 3)) and implicit shapes (Cube, Capsule,
    Cylinder, Sphere: their parameters and the 4x4 transform to the prim's frame), with display colours and the prim
    types seen."""
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        return [], {}
    inv = xc.GetLocalToWorldTransform(root).GetInverse()
    res, types = [], {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):   # (the objects are instanced)
        t = str(prim.GetTypeName())
        types[t] = types.get(t, 0) + 1
        if not prim.IsA(UsdGeom.Gprim):
            continue
        M = xc.GetLocalToWorldTransform(prim) * inv           # USD row-vector convention: p_root = p_local M
        col = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        rec = dict(kind=t, path=str(prim.GetPath()), rgb=list(col[0]) if col is not None and len(col) else None,
                   purpose=str(UsdGeom.Imageable(prim).ComputePurpose()),
                   M=np.array([[M[r][c] for c in range(4)] for r in range(4)], np.float64))
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            pts = m.GetPointsAttr().Get()
            cnt, idx = m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
            if pts is None or cnt is None or idx is None or len(pts) == 0:
                continue
            P = np.array([list(M.Transform(pt)) for pt in pts], np.float32)
            tri, o = [], 0
            for c in cnt:
                f = list(idx[o:o + c])
                tri += [[f[0], f[i], f[i + 1]] for i in range(1, c - 1)]
                o += c
            rec.update(points=P, tris=np.array(tri, np.int32))
        elif t == "Cube":
            rec["size"] = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        elif t in ("Capsule", "Cylinder"):
            g = UsdGeom.Capsule(prim) if t == "Capsule" else UsdGeom.Cylinder(prim)
            rec.update(radius=float(g.GetRadiusAttr().Get()), height=float(g.GetHeightAttr().Get()),
                       axis=str(g.GetAxisAttr().Get()))
        elif t == "Sphere":
            rec["radius"] = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        else:
            continue
        res.append(rec)
    return res, types


arrays, meta = {}, []
names = list(env.robot.joint_names)
rp = torch.cat([env.robot.data.root_pos_w, env.robot.data.root_quat_w], -1).cpu()
for c, ev in enumerate(picked):
    e = ev["env"]
    fr = np.arange(ev["start"], ev["end"] + 1, 2)
    for key in ("q", "op", "gp", "tp", "bp", "succ"):
        arrays[f"c{c}_{key}"] = rec[key][fr, e].numpy()
    if CON is not None and e < args.contacts:
        rows = [CON[t][CON[t][:, 0] == e][:, 1:] for t in fr]
        arrays[f"c{c}_cstart"] = np.cumsum([0] + [len(x) for x in rows]).astype(np.int32)
        arrays[f"c{c}_con"] = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 15), np.float32)
    arrays[f"c{c}_root"] = rp[e].numpy()
    msh = {}
    for part, path in (("object", f"/World/envs/env_{e}/Object"), ("goal", f"/World/envs/env_{e}/GoalViz"),
                       ("table", f"/World/envs/env_{e}/Table")):
        ms, types = meshes(path)
        msh[part] = dict(types=types, shapes=[{k: v for k, v in x.items() if k not in ("points", "tris", "M")} for x in ms])
        for i, x in enumerate(ms):
            arrays[f"c{c}_{part}{i}_M"] = x["M"]
            if "points" in x:
                arrays[f"c{c}_{part}{i}_v"], arrays[f"c{c}_{part}{i}_f"] = x["points"], x["tris"]
    meta.append(dict(ev, clip=c, frames=len(fr), fps=round(1.0 / (2 * dt)), meshes=msh))
    print(f"CLIP {c} {ev['kind']} env {e} frames {len(fr)} shapes " + json.dumps({k: [len(v["shapes"]), v["types"]] for k, v in msh.items()}), flush=True)
np.savez_compressed(out / "clips.npz", **arrays)
(out / "clips.json").write_text(json.dumps(dict(control_dt=dt, episode_per_goal_s=float(cfg.episode_length_s), envs=n,
                                                steps=args.steps, falls=int(fall.sum()), timeouts=int(tout.sum()), mode=args.mode,
                                                tol=args.tol, checkpoint=args.checkpoint,
                                                joint_names=names, body_names=bnames,
                                                contact_links=lnames if args.contacts else None,
                                                contact_note="c<k>_con rows: link (index in contact_links, -1 the table), partner (0 a link on the object, 1 the object on the table), "
                                                "point 3, normal 3 (from the link or table into the object), normal force N, separation m, friction 3 (zeros if PhysX gave none per contact)" if args.contacts else None, aligned_bodies=[bnames[i] for i in BL], clips=meta), indent=1))
print(f"ALL_DONE {time.time() - t0:.0f} s", flush=True)
sys.stdout.flush()
os._exit(0)
