"""Tool drops and hand contact forces of the released play policy (7 days of training) in its own Isaac Lab setup, as
bptt/tools/dropforce.py measures ours.

    /isaac-sim/python.sh -u <this file> --out DIR [--num-envs 2400] [--seconds 20] [--assets-per-type 200]

Every env plays from its first reset with the evaluation settings of the published code (tolerance pinned with --tol)
until its first fall or timeout (the env's own ends: the tool below 10 cm above the env origin, or 10 s without a goal)
or SECONDS. Per tool type:
  drops   the tool was raised over 3 cm above its height at the second control step and then came back down to within
          1 cm of it, or the episode ended by a fall while it was raised
  ended   the share of episodes that a fall ended (raised or not), and that a timeout ended
  force   PhysX's contact force matrix (object as sensor, each robot link a filter), per physics substep: the size of each
          hand link's net normal force on the tool (link_7, which holds the palm, and every link after it), summed over
          the links and averaged over the control step's substeps; in each step where it is above zero, a histogram with
          0.01 to 1000 N log bins for p5, p50 and p95
Writes OUT/isaacdrops.json and prints an ISAACDROPS line. Inside the Isaac Lab image, cwd = the repo.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--num-envs", type=int, default=2400)
p.add_argument("--seconds", type=float, default=20.0)
p.add_argument("--assets-per-type", type=int, default=200)
p.add_argument("--goal-seconds", type=float, default=0.0, help="also play on to this long (or until every episode has "
               "ended) and count goals per episode, as the play protocol: an episode ends by a fall, 10 s without a "
               "goal or the goal limit; drops and forces stay over the first SECONDS")
p.add_argument("--checkpoint", nargs="+", default=["pretrained_policy/model.pth"], help="one or more; each is scored "
               "in turn in the same scene, from a fresh reset")
p.add_argument("--tol", type=float, default=0.02, help="pin the goal tolerance (m); 0 keeps the config's")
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
import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
import isaacsimenvs.tasks.play.utils.scene_utils as su  # noqa: E402
from evaluation.eval_isaacsim import EVAL_DR_OFF_OVERRIDES, _configure_agent, _load_env_cfg, _set_attr_path  # noqa: E402
from isaacsimenvs.utils.rlgames_utils import register_rlgames_env  # noqa: E402
from rl_games.torch_runner import Runner, _load_checkpoint_weights  # noqa: E402

TASK, AGENT = "Isaacsimenvs-Play-Direct-v0", "rl_games_sapg_cfg_entry_point"
TYPES = ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")
EDGES = np.logspace(-2, 3, 401)
_rob, _rig = su.build_robot_articulation_usd_cfg, su.build_rigid_object_cfg   # contact reports on the links and the tool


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
player.has_batch_dimension = True
dt = float(env.step_dt)
T = int(round(args.seconds / dt))
TG = max(T, int(round(args.goal_seconds / dt)))
tool = [Path(env._object_urdf_paths[int(i)]).stem for i in env._object_asset_index_per_env]
typ = np.array([next((j for j, t in enumerate(TYPES) if t in x), -1) for x in tool])
print(f"READY {time.time() - t0:.0f} s, control step {dt:.5f} s, steps {T}, envs {n}, types {np.bincount(typ[typ >= 0]).tolist()}",
      flush=True)

import omni.physics.tensors.impl.api as physx_t  # noqa: E402
sv = physx_t.create_simulation_view("torch")
sv.set_subspace_roots("/")
glob = lambda path: re.sub(r"env_[0-9]+", "env_*", path)
obj_p = glob(env.object.root_physx_view.prim_paths[0])
LP = env.robot.root_physx_view.link_paths
link_p = [x for x in LP if "/env_0/" in x] if isinstance(LP[0], str) else list(LP[0])
lnames = [x.rsplit("/", 1)[1] for x in link_p]
lglob = glob(link_p[0].rsplit("/", 1)[0])
v_obj = sv.create_rigid_contact_view(obj_p, filter_patterns=[f"{lglob}/{x}" for x in lnames],
                                     max_contact_data_count=64 * n * len(lnames))
o_env = np.array([int(re.search(r"env_([0-9]+)", x).group(1)) for x in v_obj.sensor_paths])
i7 = next(i for i, x in enumerate(lnames) if x.endswith("link_7"))
arm = [i for i, x in enumerate(lnames) if re.search(r"link_?[0-6]$", x)]
hand = torch.tensor([i for i in range(len(lnames)) if i >= i7 or i not in arm], device="cuda:0")
print("HAND_LINKS", [lnames[i] for i in hand.tolist()], flush=True)
pdt = float(env.physics_dt)
ACC = {"f": torch.zeros(n, device="cuda:0"), "k": 0}
inv = torch.empty(n, dtype=torch.long, device="cuda:0")
inv[torch.as_tensor(o_env, device="cuda:0")] = torch.arange(len(o_env), device="cuda:0")
_step = env.sim.step


def _hooked(*a_, **k_):
    r_ = _step(*a_, **k_)
    fm = v_obj.get_contact_force_matrix(pdt)                  # (sensors, filters, 3): the net normal force per pair
    ACC["f"] += fm[:, hand].norm(dim=-1).sum(-1)[inv]
    ACC["k"] += 1
    return r_


env.sim.step = _hooked
def score(ck):
    player.set_weights(_load_checkpoint_weights(player, ck))
    player.reset()
    obs = player.env_reset(wrapped)
    z0 = None
    up = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    alive = torch.ones(n, dtype=torch.bool, device="cuda:0")
    drops = torch.zeros(n, device="cuda:0")
    fell = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    tout = torch.zeros(n, dtype=torch.bool, device="cuda:0")
    touch = torch.zeros(n, device="cuda:0")
    tt = torch.as_tensor(np.maximum(typ, 0), device="cuda:0")
    edges = torch.as_tensor(EDGES, dtype=torch.float32, device="cuda:0")
    hist = torch.zeros(len(TYPES), len(EDGES) + 1, device="cuda:0")
    goals = torch.zeros(n, device="cuda:0")
    g20 = torch.zeros(n, device="cuda:0")
    for k in range(TG):
        if k >= T and not alive.any():
            break
        ACC["f"].zero_(); ACC["k"] = 0
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, _d, _i = player.env_step(wrapped, action)
        tr = env._termination_reasons
        end_f, end_t = tr["fall"].bool() & alive, tr["timeout"].bool() & alive
        reset = env.reset_buf.bool() & alive               # any end (also the goal limit): the env has reset already
        goals = torch.where(alive & ~reset, env._successes.float(), goals)
        if k == T - 1:
            g20 = goals.clone()
        if k >= T:
            alive &= ~reset
            continue
        z = env.object.data.root_pos_w[:, 2]
        if k == 1:
            z0 = z.clone()
        fn = ACC["f"] / max(ACC["k"], 1)
        if z0 is not None:
            h = z - z0
            up2 = torch.where(h > 0.03, True, torch.where(h < 0.01, False, up))
            drops += (alive & up & ((~up2 & ~end_f & ~end_t) | end_f)).float()
            up = up2 & alive
        on = alive & (fn > 0)
        touch += on.float()
        b = torch.searchsorted(edges, fn.float().contiguous())
        hist.index_put_((tt, b), on.float(), accumulate=True)
        fell |= end_f; tout |= end_t
        alive &= ~(end_f | end_t | reset)


    def pct(hh, q):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, q * cs[-1]))
        return float(np.sqrt(EDGES[max(i - 1, 0)] * EDGES[min(i, len(EDGES) - 1)]))


    H = hist.cpu().numpy()
    dr, fl, to, tc, gc, g20c = (x.cpu().numpy() for x in (drops, fell, tout, touch, goals, g20))
    res = dict(policy=ck, envs=n, seconds=args.seconds, control_dt=dt, hand_links=[lnames[i] for i in hand.tolist()],
               by_type={})
    for j, name in [(j, x) for j, x in enumerate(TYPES)] + [(None, "all")]:
        w = (typ >= 0) if j is None else (typ == j)
        hh = H.sum(0) if j is None else H[j]
        res["by_type"][name] = dict(n=int(w.sum()), drops=float(dr[w].mean()), ended_fall=float(fl[w].mean()),
                                    ended_timeout=float(to[w].mean()), touch_s=float(tc[w].mean() * dt),
                                    f5=pct(hh, 0.05), f50=pct(hh, 0.5), f95=pct(hh, 0.95),
                                    goals_20s=float(g20c[w].mean()), goals=float(gc[w].mean()), share_1_goal=float((gc[w] > 0).mean()))
    return res


RES = []
for ck in args.checkpoint:
    r = score(ck)
    RES.append(r)
    print("ISAACDROPS", json.dumps({"policy": ck, **r["by_type"]}), flush=True)
    (out / "isaacdrops.json").write_text(json.dumps(RES[0] if len(RES) == 1 and len(args.checkpoint) == 1 else RES, indent=1))
print(f"ALL_DONE {time.time() - t0:.0f} s", flush=True)
app.close()
