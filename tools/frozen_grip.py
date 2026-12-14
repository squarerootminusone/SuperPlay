"""Does a held object creep in the published simulator once the joint targets stop moving?

Runs the released play policy (KUKA iiwa 14 + Sharpa hand, Isaac Lab / PhysX) for PRE control steps with the
evaluation settings of the published code (randomisation and the random object wrench off), then holds every joint
target where it is for HOLD steps (the env's own replay hook, env._replay_target_lab_order) and records the object,
the palm and the joints. Inside the Isaac Lab image, cwd = the published repo:

    /isaac-sim/python.sh -u <this file> --out DIR [--num-envs 256] [--pre 420] [--hold 360]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--num-envs", type=int, default=256)
p.add_argument("--pre", type=int, default=420)
p.add_argument("--hold", type=int, default=360)
p.add_argument("--assets-per-type", type=int, default=8, help="distinct objects per shape type (published: 100); fewer shortens startup")
p.add_argument("--checkpoint", default="pretrained_policy/model.pth")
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

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaacsimenvs  # noqa: E402,F401
from evaluation.eval_isaacsim import (EVAL_DR_OFF_OVERRIDES, _configure_agent, _instantiate_env, _load_env_cfg,  # noqa: E402
                                      _set_attr_path)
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
cfg.episode_length_s = 600.0                           # no time-limit reset inside the test
env = _instantiate_env(TASK, cfg)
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
print(f"READY {time.time() - t0:.0f} s, control step {dt:.5f} s, sim dt {float(env.cfg.sim.dt):.5f}, envs {n}", flush=True)


def snap():
    palm = env.robot.data.body_state_w[:, env._palm_body_id, :]
    return dict(oq=env.object.data.root_quat_w.clone(), op=(env.object.data.root_pos_w - env.scene.env_origins).clone(),
                pq=palm[:, 3:7].clone(), pp=(palm[:, 0:3] - env.scene.env_origins).clone(),
                q=env.robot.data.joint_pos.clone(), tgt=env._cur_targets.clone(),
                lifted=env._lifted_object.clone().bool(), succ=env._successes.clone().float(),
                elen=env.episode_length_buf.clone())


def qconj(q):
    return torch.cat([q[:, :1], -q[:, 1:]], -1)


def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qang(a, b):                                         # degrees between two orientations
    d = (a * b).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(d))


def roll(steps, record):
    global obs
    rec = []
    for _ in range(steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, _d, _i = player.env_step(wrapped, action)
        if record:
            rec.append(snap())
    return rec


pre = roll(args.pre, True)
succ_pre = pre[-1]["succ"]
# how still the object is while the policy holds it: turn over the last second before the freeze, in the world
turn_policy_last_s = qang(pre[-1]["oq"], pre[-1 - int(round(1.0 / dt))]["oq"])
s0 = pre[-1]
print(f"policy phase done {time.time() - t0:.0f} s: lifted {float(s0['lifted'].float().mean()):.3f}, "
      f"goals reached so far mean {float(succ_pre.mean()):.2f}", flush=True)
env._replay_target_lab_order = env._cur_targets.clone()     # every joint target held from here on


def summarise(hold, tag):
    k = len(hold)
    at = lambda sec: min(k, int(round(sec / dt))) - 1
    reset = torch.zeros(n, dtype=torch.bool, device=env.device)
    prev = s0["elen"]
    for h in hold:
        reset |= h["elen"] < prev
        prev = h["elen"]
    last = hold[-1]
    dropped = last["op"][:, 2] < s0["op"][:, 2] - 0.05
    sel = s0["lifted"] & ~reset & ~dropped
    rel0 = qmul(qconj(s0["pq"]), s0["oq"])
    med = lambda x: round(float(x[sel].median()), 4) if bool(sel.any()) else None
    turn = lambda h: qang(h["oq"], s0["oq"])
    turn_rel = lambda h: qang(qmul(qconj(h["pq"]), h["oq"]), rel0)
    rec = dict(tag=tag, seconds_held=round(k * dt, 2), envs=n, lifted_at_freeze=int(s0["lifted"].sum()),
               reset_during_hold=int((s0["lifted"] & reset).sum()), dropped_during_hold=int((s0["lifted"] & ~reset & dropped).sum()),
               used=int(sel.sum()), control_dt=dt,
               object_turn_deg_policy_last_second_before_freeze=med(turn_policy_last_s),
               object_turn_deg_after_1s=med(turn(hold[at(1.0)])), object_turn_deg_after_2s=med(turn(hold[at(2.0)])),
               object_turn_deg_at_end=med(turn(last)),
               object_turn_in_palm_frame_deg_after_1s=med(turn_rel(hold[at(1.0)])),
               object_turn_in_palm_frame_deg_at_end=med(turn_rel(last)),
               object_turn_rate_dps_last_4s=med((turn(last) - turn(hold[max(0, k - 1 - int(round(4.0 / dt)))])) / 4.0) if k * dt > 4.5 else None,
               object_turn_in_palm_frame_rate_dps_last_4s=med((turn_rel(last) - turn_rel(hold[max(0, k - 1 - int(round(4.0 / dt)))])) / 4.0) if k * dt > 4.5 else None,
               object_shift_mm_at_end=med(1000 * (last["op"] - s0["op"]).norm(dim=-1)),
               palm_turn_deg_at_end=med(qang(last["pq"], s0["pq"])),
               joint_change_rad_max_after_1s=med((hold[at(1.0)]["q"] - s0["q"]).abs().max(-1).values),
               joint_change_rad_max_at_end=med((last["q"] - s0["q"]).abs().max(-1).values),
               target_change_rad_max_at_end=med((last["tgt"] - s0["tgt"]).abs().max(-1).values),
               share_turning_over_1deg_at_end=round(float((turn(last) > 1.0)[sel].float().mean()), 3) if bool(sel.any()) else None,
               object_turn_deg_at_end_percentiles_10_50_90=[round(float(torch.quantile(turn(last)[sel], q)), 3) for q in (0.1, 0.5, 0.9)] if bool(sel.any()) else None,
               wall_s=round(time.time() - t0, 1))
    (out / f"frozen_{tag}.json").write_text(json.dumps(rec, indent=1))
    print("RESULT " + json.dumps(rec), flush=True)
    return sel


hold = roll(min(args.hold, int(round(2.0 / dt))), True)
summarise(hold, "2s")
if args.hold > len(hold):
    hold += roll(args.hold - len(hold), True)
    sel = summarise(hold, "full")
    np.savez_compressed(out / "frozen.npz", sel=sel.cpu().numpy(),
                        oq=torch.stack([s0["oq"]] + [h["oq"] for h in hold]).cpu().numpy(),
                        pq=torch.stack([s0["pq"]] + [h["pq"] for h in hold]).cpu().numpy(),
                        q=torch.stack([s0["q"]] + [h["q"] for h in hold]).cpu().numpy())
print(f"ALL_DONE {time.time() - t0:.0f} s", flush=True)
sys.stdout.flush()
os._exit(0)
