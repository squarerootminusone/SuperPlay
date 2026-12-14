"""Clips of the released play policy failing, rendered by Isaac Sim's own camera.

Runs the released play policy (KUKA iiwa 14 + Sharpa hand, Isaac Lab / PhysX) with the evaluation settings of the
published code for STEPS control steps and records every env's state (joints, object, goal marker, table) and its
terminations. A failure is a goal attempt ended by the object falling (below 10 cm above the env origin) or by the
time per goal running out (the env's own termination reasons). For up to CLIPS failures (falls and timeouts
alternating, distinct envs) the last SECONDS before the failure are then replayed: each recorded frame is written
into that env (joint state and targets, object, goal marker, table), the sim takes one physics step and the viewport
camera renders it. Frames are written as JPEG (every other control step: 30 fps at the 60 Hz control rate) to
OUT/clip_<k>/, with OUT/clips.json describing each clip. Inside the Isaac Lab image, cwd = the published repo:

    /isaac-sim/python.sh -u <this file> --out DIR [--num-envs 128] [--steps 1800] [--clips 6] [--seconds 6]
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
p.add_argument("--budget", type=float, default=250.0, help="stop rendering after this many seconds of wall time")
args = p.parse_args()
sys.path.insert(0, str(Path.cwd()))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
t0 = time.time()
from isaaclab.app import AppLauncher  # noqa: E402

lp = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(lp)
la, _ = lp.parse_known_args([])
la.headless, la.enable_cameras = True, True
app = AppLauncher(la).app

import importlib  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from evaluation.eval_isaacsim import EVAL_DR_OFF_OVERRIDES, _configure_agent, _load_env_cfg, _set_attr_path  # noqa: E402
from isaacsimenvs.utils.rlgames_utils import register_rlgames_env  # noqa: E402
from rl_games.torch_runner import Runner, _load_checkpoint_weights  # noqa: E402

TASK, AGENT = "Isaacsimenvs-Play-Direct-v0", "rl_games_sapg_cfg_entry_point"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
n = args.num_envs
cfg = _load_env_cfg(TASK)
cfg.scene.num_envs = n
cfg.sim.device = "cuda:0"
for k, v in EVAL_DR_OFF_OVERRIDES.items():
    _set_attr_path(cfg, k, v)
cfg.assets.num_assets_per_type = args.assets_per_type
mod, cls = gym.spec(TASK).entry_point.split(":")
env = getattr(importlib.import_module(mod), cls)(cfg=cfg, render_mode="rgb_array")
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


rec = dict(q=[], op=[], gp=[], tp=[], fall=[], timeout=[], succ=[])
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
    rec["succ"].append(env._successes.clone())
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
for kind in ("fall", "timeout") * args.clips:
    for ev in events:
        if ev["kind"] == kind and ev["env"] not in used:
            picked.append(ev)
            used.add(ev["env"])
            break
    if len(picked) >= args.clips:
        break
print(f"EVENTS {len(events)} picked {json.dumps(picked)}", flush=True)
cam = env.viewport_camera_controller
view = np.array([0.5, -1.9, 0.7]) / np.linalg.norm([0.5, -1.9, 0.7])   # the env's default viewing direction
meta = []
for c, ev in enumerate(picked):
    if time.time() - t0 > args.budget:
        print(f"BUDGET reached before clip {c}", flush=True)
        break
    e, ids = ev["env"], torch.tensor([ev["env"]], device=env.device)
    frames = range(ev["start"], ev["end"] + 1, 2)
    look = rec["op"][ev["start"]:ev["end"] + 1, e, :3].mean(0).numpy()
    cam.update_view_location(eye=tuple(look + 0.75 * view), lookat=tuple(look))
    d = out / f"clip_{c}"
    d.mkdir(exist_ok=True)
    for i, k in enumerate(frames):
        q = rec["q"][k, e][None].to(env.device)
        env.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        env.robot.set_joint_position_target(q, env_ids=ids)
        env.robot.write_data_to_sim()
        for obj, key in ((env.object, "op"), (env.goal_viz, "gp"), (env.table, "tp")):
            obj.write_root_pose_to_sim(rec[key][k, e][None].to(env.device), env_ids=ids)
            obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), env_ids=ids)
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        img = env.render(recompute=True)
        if img is None:
            print("RENDER returned None", flush=True)
            break
        Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(d / f"{i:04d}.jpg", quality=90)
    meta.append(dict(ev, clip=c, frames=len(frames), fps=round(1.0 / (2 * dt))))
    print(f"CLIP {c} {ev['kind']} env {e} frames {len(frames)} {time.time() - t0:.0f} s", flush=True)
    (out / "clips.json").write_text(json.dumps(dict(control_dt=dt, episode_per_goal_s=float(cfg.episode_length_s),
                                                    envs=n, steps=args.steps, falls=int(fall.sum()),
                                                    timeouts=int(tout.sum()), clips=meta), indent=1))
print(f"ALL_DONE {time.time() - t0:.0f} s", flush=True)
sys.stdout.flush()
os._exit(0)
