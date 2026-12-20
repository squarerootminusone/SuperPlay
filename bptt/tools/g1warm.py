"""Warm start of two-hand play on the G1 (task.robot=g1) from a one-hand Play2Perfect policy (the KUKA arm with the
Sharpa hand, obs_set p2p): the one-hand actor (its EMA) copied into two towers of a G1 actor twice as wide, one per
hand, the right one seeing its hand mirrored through y = 0 (the G1's right Sharpa is the left one mirrored, hinge axes
flipped as pseudovectors: the same joint values give the mirror pose).

  python tools/g1warm.py --src RUN_1HAND --g1 configs/g1_play.toml [--set task.x=y ...] --check --stats CKPT_G1
  python tools/g1warm.py --src RUN_1HAND --template TPL_RUN --out NEW_RUN

What each tower sees, per G1 observation entry (handplay/g1play.py obs; the one-hand list of handplay/env.py obs):
its hand's finger joint positions, speeds and servo targets (by joint and actuator name), its palm position and
quaternion, its fingertips and the object's keypoints relative to its palm, and the object's quaternion, the keypoints'
offsets from the goal and the object scale (shared). Mirrored: positions (x, -y, z), quaternions (x y z w) to
(-x, y, -z, w). Not seen (weights 0): the arm joints (the KUKA's mean nothing on the G1's), the other hand, the
object kind. Outputs: each hand's 22 finger servos from its tower (the one-hand policy's finger rows); the 14 arm
servos start at 0 and are learned. The one-hand input normalisation is folded into the first layer against the G1
run's own statistics (cnorm of the template), so the towers see what the one-hand actor saw at the start. Hidden layers
are block diagonal; their layer norm runs over both towers at once (--check measures what that changes).

--check: the wide actor against the two towers run apart, on observations drawn from a G1 run's statistics (--stats,
a full checkpoint of a G1 run). --template: a full checkpoint of a short G1 run with learner.actor.hidden twice the
one-hand widths (TPL_RUN/ckpt/full_*.npz); NEW_RUN gets its config and a full checkpoint at update 0 with the warm
actor (and EMA), its critic and statistics, zeroed optimiser states; then train with
  nablapo-train --out NEW_RUN --resume latest --set run.hours=H
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SRC_FIELDS = ("joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "object_rot",
              "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales")
G1_FIELDS = SRC_FIELDS + ("object_kind",)
QMIR = np.array([-1.0, 1.0, -1.0, 1.0])               # quaternion x y z w mirrored through y = 0
PMIR = np.array([1.0, -1.0, 1.0])


def load_ckpt(path):
    z = np.load(path)
    return {k: z[k] for k in z.keys()}


def mlp_params(ck, prefix):
    layers, i = [], 0
    while f"{prefix}/['net'][{i}][0]" in ck:
        layers.append([ck[f"{prefix}/['net'][{i}][{j}]"] for j in range(4) if f"{prefix}/['net'][{i}][{j}]" in ck])
        i += 1
    return layers, (ck[f"{prefix}/['obs_norm'][0]"], ck[f"{prefix}/['obs_norm'][1]"])


def mlp_np(layers, x):
    """nablapo.nets.mlp.mlp_apply (silu, ln1p before the activation of each normalised layer), in float64."""
    for i, L in enumerate(layers):
        h = x @ L[0] + L[1]
        if i < len(layers) - 1:
            if len(L) == 4:
                mu = h.mean(-1, keepdims=True)
                var = np.maximum((h ** 2).mean(-1, keepdims=True) - mu ** 2, 0.0)
                h = (h - mu) / np.sqrt(var + 1e-5) * L[2] + L[3]
            h = h / (1.0 + np.exp(-h))
        x = h
    return x


def models(src_run, g1_cfg, sets):
    import mujoco
    from nablapo.config import resolve
    from handplay.task import spec_class
    from handplay import g1play
    tc = resolve(Path(src_run) / "config.resolved.toml").config.task
    ms = mujoco.MjModel.from_xml_string(spec_class(tc)(tc).xml)
    gc = resolve(g1_cfg, sets).config.task
    mg = mujoco.MjModel.from_xml_string(spec_class(gc)(gc).xml)
    name = lambda m, t, i: mujoco.mj_id2name(m, t, i) or ""
    def robot(m):
        J = [j for j in range(m.njnt) if name(m, mujoco.mjtObj.mjOBJ_JOINT, j) != "obj"]
        return [name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in J], [name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                                                                    for i in range(m.nu)]
    sj, sa = robot(ms)
    gj, ga = robot(mg)
    return sj, sa, gj, ga, g1play.layout(mg)


def side_names(n):
    """A left-hand name's G1 names on each side: the left keeps it, the right drops its "left_" and takes "right_" in
    front (joint left_thumb_IP: right_thumb_IP; servo a_left_thumb_IP: right_a_thumb_IP)."""
    return n, "right_" + n.replace("left_", "", 1)


def build_maps(sj, sa, gj, ga):
    """Input maps (G1 index -> (source index, sign)) per tower, output map (G1 actuator -> source actuator) per tower,
    and both layouts' field offsets."""
    so = dict(joint_pos=len(sj), joint_vel=len(sj), prev_action_targets=len(sa), palm_pos=3, palm_rot=4, object_rot=4,
              fingertip_pos_rel_palm=15, keypoints_rel_palm=12, keypoints_rel_goal=12, object_scales=1)
    go = dict(joint_pos=len(gj), joint_vel=len(gj), prev_action_targets=len(ga), palm_pos=6, palm_rot=8, object_rot=4,
              fingertip_pos_rel_palm=30, keypoints_rel_palm=24, keypoints_rel_goal=12, object_scales=3, object_kind=4)
    off = lambda d, f: {k: (sum(list(d.values())[:i]), v) for i, (k, v) in enumerate(d.items())}
    S, G = off(so, SRC_FIELDS), off(go, G1_FIELDS)
    maps = [dict(), dict()]                            # tower -> {g1 index: (src index, sign)}
    finger_j, finger_a = [], []
    for k, n in enumerate(sj):
        L, R = side_names(n)
        if L in gj and R in gj:
            finger_j.append((k, gj.index(L), gj.index(R)))
    for k, n in enumerate(sa):
        L, R = side_names(n)
        if L in ga and R in ga:
            finger_a.append((k, ga.index(L), ga.index(R)))
    for f in ("joint_pos", "joint_vel"):
        for k, l, r in finger_j:
            maps[0][G[f][0] + l] = (S[f][0] + k, 1.0)
            maps[1][G[f][0] + r] = (S[f][0] + k, 1.0)
    for k, l, r in finger_a:
        maps[0][G["prev_action_targets"][0] + l] = (S["prev_action_targets"][0] + k, 1.0)
        maps[1][G["prev_action_targets"][0] + r] = (S["prev_action_targets"][0] + k, 1.0)

    def per_hand(f, n, mir):
        for h, t in ((0, 0), (1, 1)):
            for i in range(n):
                maps[t][G[f][0] + h * n + i] = (S[f][0] + i, float(mir[i % len(mir)]) if h == 1 else 1.0)
    per_hand("palm_pos", 3, PMIR)
    per_hand("palm_rot", 4, QMIR)
    per_hand("fingertip_pos_rel_palm", 15, PMIR)
    per_hand("keypoints_rel_palm", 12, PMIR)
    for f, n, mir in (("object_rot", 4, QMIR), ("keypoints_rel_goal", 12, PMIR)):   # (object_scales: the G1 pool's
                                                                                     # scale means another thing)
        for i in range(n):
            maps[0][G[f][0] + i] = (S[f][0] + i, 1.0)
            maps[1][G[f][0] + i] = (S[f][0] + i, float(mir[i % len(mir)]))
    out = [{l: k for k, l, r in finger_a}, {r: k for k, l, r in finger_a}]
    return maps, out, S, G, finger_j, finger_a


def prune(maps, src_norm, g1_norm, ratio, shift, S):
    """The maps without inputs the G1 run's statistics put out of the one-hand actor's range: a spread over `ratio`
    times the one-hand one (inputs it saw nearly constant), or a mean over `shift` one-hand spreads from its mean. The
    tower then sees them at the one-hand mean. Returns the pruned maps and the dropped inputs per one-hand field."""
    mt, vt = (np.asarray(a, np.float64) for a in src_norm)
    mg, vg = (np.asarray(a, np.float64) for a in g1_norm)
    st, sg = np.sqrt(vt + 1e-8), np.sqrt(vg + 1e-8)
    field = lambda j: max((o, k) for k, (o, n) in S.items() if o <= j)[1]
    out, dropped = [dict(), dict()], {}
    for t in (0, 1):
        for i, (j, sgn) in maps[t].items():
            if sg[i] > ratio * st[j] or abs(sgn * mg[i] - mt[j]) > shift * st[j]:
                dropped[field(j)] = dropped.get(field(j), 0) + 1
            else:
                out[t][i] = (j, sgn)
    return out, dropped


def warm_actor(src, src_norm, g1_norm, maps, outmap, n_in, n_out):
    """The wide actor's layers: first layer folded against the normalisations, block-diagonal hidden layers, outputs
    of the finger servos from each tower."""
    mt, vt = (np.asarray(a, np.float64) for a in src_norm)
    mg, vg = (np.asarray(a, np.float64) for a in g1_norm)
    st, sg = np.sqrt(vt + 1e-8), np.sqrt(vg + 1e-8)
    W0, b0 = src[0][0].astype(np.float64), src[0][1].astype(np.float64)
    H = W0.shape[1]
    W, b = np.zeros((n_in, 2 * H)), np.concatenate([b0, b0])
    skipped = 0
    for t in (0, 1):
        for i, (j, s) in maps[t].items():
            if st[j] < 1e-3 or sg[i] < 1e-3:           # a constant input on either side: left out
                skipped += 1
                continue
            W[i, t * H:(t + 1) * H] += W0[j] * s * sg[i] / st[j]
            b[t * H:(t + 1) * H] += W0[j] * (s * mg[i] - mt[j]) / st[j]
    layers = [[W, b] + [np.concatenate([a, a]) for a in src[0][2:]]]
    for L in src[1:-1]:
        Wl = L[0]
        Wb = np.zeros((2 * Wl.shape[0], 2 * Wl.shape[1]))
        Wb[:Wl.shape[0], :Wl.shape[1]] = Wl
        Wb[Wl.shape[0]:, Wl.shape[1]:] = Wl
        layers.append([Wb] + [np.concatenate([a, a]) for a in L[1:]])
    Wo, bo = src[-1][0], src[-1][1]
    Ho = Wo.shape[0]
    Wn, bn = np.zeros((2 * Ho, n_out)), np.zeros(n_out)
    for t in (0, 1):
        for gi, sk in outmap[t].items():
            Wn[t * Ho:(t + 1) * Ho, gi] = Wo[:, sk]
            bn[gi] = bo[sk]
    layers.append([Wn, bn])
    return layers, skipped


def towers_apart(src, src_norm, maps, outmap, x, n_out):
    """The two towers run apart (the reference): each the one-hand actor on its mapped, one-hand-normalised inputs
    (inputs it does not get at their mean)."""
    mt, vt = (np.asarray(a, np.float64) for a in src_norm)
    st = np.sqrt(vt + 1e-8)
    out = np.zeros((len(x), n_out))
    for t in (0, 1):
        u = np.zeros((len(x), len(mt)))
        for i, (j, s) in maps[t].items():
            u[:, j] = np.clip((s * x[:, i] - mt[j]) / st[j], -10, 10)
        a = mlp_np([[np.asarray(p, np.float64) for p in L] for L in src], u)
        for gi, sk in outmap[t].items():
            out[:, gi] = a[:, sk]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the one-hand run (its config and latest full checkpoint)")
    ap.add_argument("--src_ckpt", default="", help="a full checkpoint of it (default: the latest)")
    ap.add_argument("--g1", default="configs/g1_play.toml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stats", default="", help="--check: a full checkpoint of a G1 run, for its statistics")
    ap.add_argument("--template", default="", help="a short G1 run with the wide actor (its latest full checkpoint)")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--ratio", type=float, default=5.0, help="drop inputs whose G1 spread is over this many one-hand ones")
    ap.add_argument("--shift", type=float, default=5.0, help="drop inputs whose G1 mean is this many one-hand spreads off")
    a = ap.parse_args()
    src_ck = Path(a.src_ckpt) if a.src_ckpt else sorted(Path(a.src, "ckpt").glob("full_*.npz"))[-1]
    ck = load_ckpt(src_ck)
    src, src_norm = mlp_params(ck, "actor_ema")
    sj, sa, gj, ga, Lg = models(a.src, a.g1, a.set)
    maps, outmap, S, G, fj, fa = build_maps(sj, sa, gj, ga)
    n_in = sum(v for _, v in G.values())
    n_out = len(ga)
    info = dict(src_ckpt=str(src_ck), src_obs=int(src[0][0].shape[0]), src_act=int(src[-1][0].shape[1]),
                src_hidden=[int(L[0].shape[1]) for L in src[:-1]], g1_obs=n_in, g1_act=n_out,
                finger_joints_matched=len(fj), finger_servos_matched=len(fa),
                inputs_seen=[len(maps[0]), len(maps[1])], src_obs_layout=S, g1_obs_layout=G)
    assert info["src_obs"] == sum(v for _, v in S.values()), (info["src_obs"], S)
    assert len(fj) == 22 and len(fa) == 22, (len(fj), len(fa), sj, gj[:40])
    tpl = load_ckpt(sorted(Path(a.template, "ckpt").glob("full_*.npz"))[-1]) if a.template else None
    stats = tpl if tpl is not None else load_ckpt(a.stats)
    g1_norm = (stats["cnorm/[0]"], stats["cnorm/[1]"])
    assert len(g1_norm[0]) == n_in, (len(g1_norm[0]), n_in)
    maps, dropped = prune(maps, src_norm, g1_norm, a.ratio, a.shift, S)
    wide, skipped = warm_actor(src, src_norm, g1_norm, maps, outmap, n_in, n_out)
    info.update(wide_hidden=[int(L[0].shape[1]) for L in wide[:-1]], inputs_left_out_constant=skipped,
                inputs_dropped_out_of_range=dropped, inputs_kept=[len(maps[0]), len(maps[1])])
    # the wide actor against the towers apart, on observations drawn from the G1 run's statistics
    rng = np.random.default_rng(0)
    mg, vg = (np.asarray(v, np.float64) for v in g1_norm)
    x = mg + np.sqrt(vg) * rng.standard_normal((a.n, n_in))
    xn = np.clip((x - mg) / np.sqrt(vg + 1e-8), -10, 10)
    aw = mlp_np(wide, xn)
    ar = towers_apart(src, src_norm, maps, outmap, x, n_out)
    fing = sorted(list(outmap[0]) + list(outmap[1]))
    arm = [i for i in range(n_out) if i not in fing]
    d = aw[:, fing] - ar[:, fing]
    info.update(check=dict(finger_rms_towers=float(np.sqrt((ar[:, fing] ** 2).mean())),
                           finger_rms_diff=float(np.sqrt((d ** 2).mean())),
                           finger_corr=float(np.corrcoef(aw[:, fing].ravel(), ar[:, fing].ravel())[0, 1]),
                           arm_max_abs=float(np.abs(aw[:, arm]).max())))
    print("G1WARM " + json.dumps({k: v for k, v in info.items() if "layout" not in k}), flush=True)
    if not a.out:
        return
    assert tpl is not None, "--out needs --template"
    tpl_actor, _ = mlp_params(tpl, "actor")
    assert [L[0].shape for L in tpl_actor] == [L[0].shape for L in wide], \
        ([L[0].shape for L in tpl_actor], [L[0].shape for L in wide])
    new = dict(tpl)
    for pre in ("actor", "actor_ema"):
        for i, L in enumerate(wide):
            for j, v in enumerate(L):
                k = f"{pre}/['net'][{i}][{j}]"
                assert new[k].shape == v.shape, (k, new[k].shape, v.shape)
                new[k] = v.astype(new[k].dtype)
    for k in new:                                      # fresh optimiser states
        if k.startswith(("opt_actor/", "opt_targets/", "opt_critic/")):
            new[k] = np.zeros_like(new[k])
    meta = json.loads(bytes(tpl["__meta__"]).decode())
    meta.update(update=0, wall_s=0.0, env_steps=0, n_ema=0, warm_start=str(src_ck))
    new["__meta__"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    for f in ("config.resolved.toml", "config.json", "policy_spec.json"):
        if Path(a.template, f).exists():
            shutil.copy(Path(a.template, f), out / f)
    np.savez(out / "ckpt" / "full_000000.npz", **new)
    (out / "warm.json").write_text(json.dumps(info, indent=1))
    print(f"G1WARM_WRITTEN {out}/ckpt/full_000000.npz", flush=True)


if __name__ == "__main__":
    sys.exit(main())
