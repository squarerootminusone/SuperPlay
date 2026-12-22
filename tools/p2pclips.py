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
--contacts N also records PhysX's contacts of envs 0..N-1 (PhysX tensors RigidContactView with the object as the sensor
and each of the robot's links and the table as filters; the robot asset is instanced and takes no contact report of its
own). PhysX reports one physics substep at a time, so every substep is read (sim.step hooked) and the control step's
substeps averaged, one row per touching pair: c<k>_con rows link (index in contact_links, -1 the table), partner (0 a
link on the object, 1 the object on the table), point 3 (normal-force-weighted), normal 3 (unit, along the pair's summed
normal force on the object), normal force N, smallest separation m, friction force 3 (on the object), contacts per
substep; c<k>_cstart the first row of each frame. --probe checks the sums against m (dv/dt - g) of the object.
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
p.add_argument("--per-type", type=int, default=0, help="--mode first: the first this many envs of each tool type, in "
               "order, instead of the first CLIPS (with --contacts: contacts of these envs only)")
p.add_argument("--probe-map", action="store_true", help="with --contacts: check PhysX's sensor and filter order "
               "against the objects' positions after a few steps, then stop")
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
TYPES = ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")
PICK = None
if args.per_type:                                     # the first K envs of each type, in env order
    ttype = [next((t for t in TYPES if t in x), "") for x in tool]
    PICK = sorted(sum([[e for e in range(n) if ttype[e] == t][:args.per_type] for t in TYPES], []))
    print("PER_TYPE", {t: [e for e in PICK if ttype[e] == t] for t in TYPES}, flush=True)
CENV = set(PICK) if PICK is not None else set(range(args.contacts))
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
    NL, NS = len(lnames), len(o_env)
    CON, SUB, NET, PTD = [], [], [], []
    DUMP = dict(sub_nf=[], sub_fm=[], sub_k=[], vel=[], avel=[], elen=[])
    cmask = np.array([e_ in CENV for e_ in o_env])
    SMAX = int(np.nonzero(cmask)[0].max()) + 1         # sensors are in env order: the first SMAX hold envs < contacts

    def grab():
        """One physics substep: per (object, link or table) pair of envs < args.contacts, the sum of fn x normal (the force
        on the object: on a resting tool it points up and equals m g), the sum of the friction forces, the fn-weighted
        contact point, the smallest separation and the contact count."""
        # copy the contact data before asking for the friction data: PhysX writes the friction anchors' points into the
        # buffer the contact points came in
        f, pt, nrm, sep, cnt, st = v_obj.get_contact_data(pdt)
        cnt, st = cnt[:SMAX].cpu().numpy(), st[:SMAX].cpu().numpy()     # sensors of the first envs only
        e1 = int((st + cnt).max()) if cnt.size else 0                     # and the buffer prefix they use
        f, pt, nrm, sep = (x[:e1].cpu().numpy() for x in (f, pt, nrm, sep))
        ff, _fp, fcnt, fst = v_obj.get_friction_data(pdt)
        fcnt, fst = fcnt[:SMAX].cpu().numpy(), fst[:SMAX].cpu().numpy()
        fe1 = int((fst + fcnt).max()) if fcnt.size else 0
        ff = ff[:fe1].cpu().numpy()
        out = np.zeros((NS, NL + 1, 10), np.float64)      # Fn 3, friction 3, sum |fn| p 3 ... (point weights below)
        W = np.zeros((NS, NL + 1)); SEP = np.full((NS, NL + 1), np.inf); N = np.zeros((NS, NL + 1))
        for si in np.nonzero(cmask)[0]:
            for fi in np.nonzero(cnt[si])[0]:
                c_, s_ = int(cnt[si, fi]), int(st[si, fi])
                fn_, n_, p_ = f[s_:s_ + c_].reshape(c_, 1), nrm[s_:s_ + c_].reshape(c_, 3), pt[s_:s_ + c_].reshape(c_, 3)
                w = np.abs(fn_[:, 0]) + 1e-9
                out[si, fi, 0:3] = (fn_ * n_).sum(0)
                fc, fs_ = int(fcnt[si, fi]), int(fst[si, fi])
                if fc:
                    out[si, fi, 3:6] = ff[fs_:fs_ + fc].reshape(fc, 3).sum(0)
                out[si, fi, 6:9] = (w[:, None] * p_).sum(0)
                W[si, fi] += w.sum(); SEP[si, fi] = min(SEP[si, fi], float(sep[s_:s_ + c_].min())); N[si, fi] += c_
        SUB.append((out, W, SEP, N))
        if args.probe:
            NET.append(v_obj.get_net_contact_forces(pdt).cpu().numpy())
            DUMP["sub_nf"].append(out[:, :, 0:6].astype(np.float32))
            DUMP["sub_fm"].append(v_obj.get_contact_force_matrix(pdt).cpu().numpy())
            DUMP["sub_k"].append(len(CON))

    def control_rows():
        """The substeps of the last control step averaged: rows env, link (-1 the table), partner (0 a link on the object,
        1 the object on the table), point 3, normal 3, normal force, smallest separation, friction 3, contacts per substep."""
        n_ = len(SUB)
        out = sum(x[0] for x in SUB); W = sum(x[1] for x in SUB); N = sum(x[3] for x in SUB) / n_
        SEP = np.minimum.reduce([x[2] for x in SUB])
        SUB.clear()
        rows = []
        for si, fi in zip(*np.nonzero(N)):
            Fn, Ff = out[si, fi, 0:3] / n_, out[si, fi, 3:6] / n_
            fn = float(np.linalg.norm(Fn))
            rows.append([o_env[si], fi if fi < NL else -1, 0 if fi < NL else 1, *(out[si, fi, 6:9] / W[si, fi]),
                         *(Fn / fn if fn > 1e-9 else np.zeros(3)), fn, SEP[si, fi], *Ff, N[si, fi]])
        return np.array(rows, np.float32).reshape(-1, 15)
    _step = env.sim.step

    PM = []

    def _pointcheck(tag, full):
        """Share of sensors (envs < contacts) whose mean contact point lies within 0.3 m of their own object."""
        f_, pt_, n_, sep_, cnt_, st_ = v_obj.get_contact_data(pdt)
        cnt_, st_ = cnt_[:SMAX].cpu().numpy(), st_[:SMAX].cpu().numpy()
        e1 = int((st_ + cnt_).max())
        pt_ = (pt_ if full else pt_[:e1]).cpu().numpy().reshape(-1, 3)
        wpos = env.object.data.root_pos_w.cpu().numpy()
        ok = []
        for si in np.nonzero(cmask)[0]:
            idx = np.concatenate([np.arange(st_[si, fi], st_[si, fi] + cnt_[si, fi]) for fi in range(NL + 1)]).astype(int)
            if len(idx):
                ok.append(np.linalg.norm(pt_[idx].mean(0) - wpos[o_env[si]]) < 0.3)
        PM.append((tag, float(np.mean(ok)) if ok else float("nan"), len(ok)))

    def _hooked(*a_, **k_):
        r_ = _step(*a_, **k_)
        if args.probe_map:
            _pointcheck("hook full", True); _pointcheck("hook prefix", False)
        grab()
        return r_
    env.sim.step = _hooked
    masses = env.object.root_physx_view.get_masses().cpu().numpy().reshape(NS, -1).sum(-1)
    PV, ERR = env.object.data.root_lin_vel_w.cpu().numpy().copy(), []
    PV0 = PV.copy()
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
    if CON is not None and args.probe_map and k < 5:
        _pointcheck("after step full", True)
        print("PROBE_PTS step", k, PM, flush=True); PM.clear()
    if CON is not None and args.probe_map and k == 5:
        f_, pt_, n_, sep_, cnt_, st_ = (x.cpu().numpy() for x in v_obj.get_contact_data(pdt))
        wpos = env.object.data.root_pos_w.cpu().numpy(); og = orig.cpu().numpy()
        near_w, near_l, dmin = [], [], []
        for si in range(NS):
            idx = np.concatenate([np.arange(st_[si, fi], st_[si, fi] + cnt_[si, fi]) for fi in range(NL + 1)]).astype(int)
            if not len(idx):
                near_w.append(-1); near_l.append(-1); dmin.append(np.nan); continue
            c_ = pt_[idx].reshape(-1, 3).mean(0)
            dw = np.linalg.norm(wpos - c_, axis=-1); dl = np.linalg.norm(wpos - og - c_, axis=-1)
            near_w.append(int(dw.argmin())); near_l.append(int(dl.argmin())); dmin.append(float(min(dw.min(), dl.min())))
        near_w, near_l = np.array(near_w), np.array(near_l)
        has = near_w >= 0
        print(f"PROBE_MAP sensors with contacts {int(has.sum())}/{NS}; nearest object (world) == parsed env {np.mean(near_w[has] == np.array(o_env)[has]):.3f}; "
              f"(env-local) {np.mean(near_l[has] == np.array(o_env)[has]):.3f}; == sensor index {np.mean(near_w[has] == np.nonzero(has)[0]):.3f}; "
              f"median distance {np.nanmedian(dmin):.3f} m", flush=True)
        print("PROBE_MAP sensor paths", list(v_obj.sensor_paths[:12]), "nearest", near_w[:12].tolist(), flush=True)
        fp = getattr(v_obj, "filter_paths", None)
        print("PROBE_MAP filter paths", (fp[:2] if fp is not None else None), flush=True)
        tf = np.array([f_[st_[si, NL]:st_[si, NL] + cnt_[si, NL]].sum() for si in range(NS)])
        tn = [n_[st_[si, NL]:st_[si, NL] + cnt_[si, NL]].reshape(-1, 3)[:, 2].mean() if cnt_[si, NL] else np.nan for si in range(NS)]
        lk = [int(cnt_[si, :NL].sum()) for si in range(NS)]
        print(f"PROBE_MAP filter {NL} (table): sensors with contacts {int((cnt_[:, NL] > 0).sum())}, normal z mean {np.nanmean(tn):.2f}, "
              f"fn sum median {np.median(tf[cnt_[:, NL] > 0]) if (cnt_[:, NL] > 0).any() else 0:.3f}; link-filter contacts per sensor max {max(lk)}; "
              f"positions world: obj env0 {np.round(wpos[0], 2).tolist()} env1 {np.round(wpos[1], 2).tolist()} origins env1 {np.round(og[1], 2).tolist()}", flush=True)
        print("PROBE_DONE", flush=True); sys.stdout.flush(); os._exit(0)
    if CON is not None:
        if args.probe:
            nets = np.mean(NET, 0); NET.clear()
        R_ = control_rows()
        CON.append(R_)
        if len(R_):                                      # every pair's point on its own env's object (tools < 0.4 m)
            wp = env.object.data.root_pos_w.cpu().numpy()
            PTD.append(np.linalg.norm(R_[:, 3:6] - wp[R_[:, 0].astype(int)], axis=-1))
        if args.probe:                                   # the force PhysX reports against the one the motion asks for
            vel = env.object.data.root_lin_vel_w.cpu().numpy()
            DUMP["vel"].append(vel.copy()); DUMP["avel"].append(env.object.data.root_ang_vel_w.cpu().numpy())
            DUMP["elen"].append(env.episode_length_buf.cpu().numpy().copy())
            reset = env.episode_length_buf.cpu().numpy() <= 1
            for si in np.nonzero(cmask)[0]:
                e_ = o_env[si]
                if reset[e_]:
                    continue
                need = masses[si] * ((vel[e_] - PV[e_]) / dt - np.array([0, 0, -9.81]))
                sel = R_[R_[:, 0] == e_]
                tot = (sel[:, 9:10] * sel[:, 6:9]).sum(0) + sel[:, 11:14].sum(0)
                held = not (sel[:, 2] == 1).any()
                ERR.append((k, e_, held, np.linalg.norm(need), np.linalg.norm(tot - need), np.linalg.norm(nets[si] - need),
                            np.linalg.norm((sel[:, 9:10] * sel[:, 6:9]).sum(0) - need)))
                if k % 50 == 49 and si < 3:
                    print(f"PROBE_F step {k} env {e_} held {held} m(a-g) {np.round(need, 2)} normal+friction {np.round(tot, 2)} "
                          f"net {np.round(nets[si], 2)} pairs {len(sel)}", flush=True)
            PV = vel.copy()
        if args.probe and k == 400:
            E = np.array([x[2:] for x in ERR], np.float64)
            for nm, m_ in (("held", E[:, 0] == 1), ("on the table", E[:, 0] == 0)):
                if m_.any():
                    print(f"PROBE_SUM {nm}: {int(m_.sum())} env-steps, |m(a-g)| median {np.median(E[m_, 1]):.2f} N; error of "
                          f"normal+friction median {np.median(E[m_, 2]):.3f} N p90 {np.percentile(E[m_, 2], 90):.3f}; "
                          f"of PhysX net (normal only) median {np.median(E[m_, 3]):.3f}; of normal only median {np.median(E[m_, 4]):.3f}", flush=True)
            np.savez_compressed(out / "probe_forces.npz", masses=masses, env=np.array(o_env), dt=dt, pdt=pdt,
                                v0=PV0, **{k_: np.array(v_) for k_, v_ in DUMP.items()})
            print("PROBE_DONE", flush=True); sys.stdout.flush(); os._exit(0)
if CON is not None:
    d_ = np.concatenate(PTD) if PTD else np.zeros(1)
    print(f"CONTACT_POINTS distance to their own object: median {np.median(d_):.3f} m, max {d_.max():.3f} m, "
          f"share beyond 0.4 m {np.mean(d_ > 0.4):.4f}", flush=True)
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
        picked = [dict(ev, tool=tool[ev["env"]]) for ev in (events[:args.clips] if PICK is None else [events[e] for e in PICK])]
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
    if CON is not None and e in CENV:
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
                                                contact_note="c<k>_con rows, one per touching pair, averaged over the control step's substeps: link (index in contact_links, -1 the table), partner (0 a link on the object, 1 the object on the table), "
                                                "point 3, normal 3 (unit, along the normal force on the object), normal force N, smallest separation m, friction force on the object 3, contacts per substep" if args.contacts else None, aligned_bodies=[bnames[i] for i in BL], clips=meta), indent=1))
print(f"ALL_DONE {time.time() - t0:.0f} s", flush=True)
sys.stdout.flush()
os._exit(0)
