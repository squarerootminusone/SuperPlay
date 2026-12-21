"""Two-hand play on the G1 (task.robot=g1): HandPlay's Play2Perfect-style stage 1 (50-goal chains, the tolerance
curriculum, the levels reward) on the G1's upper body with a Sharpa hand on each wrist (handplay.g1: pelvis welded,
waist locked, 14 arm joints, 2 x 22 finger joints) at a 0.3 x 1 m table, with the two-hand pool (handplay.two_hand_objects:
balls, big boxes, Play2Perfect's tools).

What differs from the one-hand task:
- starts and goals come from a bank made offline per pool object (tools/g1bank.py, task.g1_bank): a start on the table
  the hands can grip from (2-3 cm clear of them at home), then 50 goals the hands can hold (handplay.g1goals: reach
  maps, ball and box goals between the two palms, tools held by the handle pointing back to the hand, cross-zone goals
  that force a handover), each clearing the table. A world's chain is picked by its seed (training: the first
  J - n_eval chains of its object; the evaluator: the last n_eval);
- the policy sees each hand's palm pose, fingertips and keypoints relative to that palm, and the object's kind;
- the reach term pays the closer hand (no term for using both hands: they come from the task);
- the keypoint spheres of the goal term have the object's own radius (two_hand_objects r_reward: a ball's radius, a box's
  largest half extent, a tool's half handle);
- the episode ends when the object leaves the table (OUT_FALL below its top) or the workspace.
task.g1_hands=left parks the right arm behind the table's near edge (PARK) and holds its servos still."""
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import bimanual, g1, scene, two_hand_objects as tho
from .env import F32, HandPlay, KP_P2P, mat2quat, mv, norm, quat_mat

DATA = Path(__file__).resolve().parent / "data"
PARK = (-0.30, -0.30, 0.10)      # g1_hands=left: the right palm behind the table's near edge (x -0.15), clear of the rim
OUT_FALL = 0.10                  # the episode ends with the object this far below the table top (it fell off the table)
OUT_X, OUT_Y, OUT_Z = 0.45, 0.75, 0.80


def layout(m):
    """Index tables of the compiled G1 scene, with HandPlay's keys (scene.layout) and per hand the palm sites and tips."""
    import mujoco
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    read = np.zeros((m.nu, m.nq), np.float32)
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = int(m.actuator_trnid[i, 0])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                read[i, m.jnt_qposadr[m.wrap_objid[w]]] = m.wrap_prm[w]
        else:
            read[i, m.jnt_qposadr[m.actuator_trnid[i, 0]]] = 1.0
    oj = jid("obj")
    robot = [j for j in range(m.njnt) if j != oj]
    arm_j = [n for s in g1.SIDES for n in g1.arm_joints(s)]
    tips = [t for s in g1.SIDES for t in g1.tip_bodies(s)]
    off = np.asarray(json.loads(scene.SHARPA_META.read_text())["tip_offset"], np.float32)
    S = np.asarray(bimanual.S, np.float32)            # the right hand is the left one mirrored through its y = 0
    sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(s)) for s in g1.SIDES]
    assert min(sites) >= 0 and min(bid(t) for t in tips) >= 0
    return dict(names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]),
                hand_q=np.array([m.jnt_qposadr[j] for j in robot], np.int32),
                hand_v=np.array([m.jnt_dofadr[j] for j in robot], np.int32),
                base_q=np.array([m.jnt_qposadr[jid(n)] for n in arm_j], np.int32), arm=True,
                base_act=np.array([names.index(f"A_{n}") for n in arm_j], np.int32), obj_body=bid("obj"),
                tip_bodies=[bid(t) for t in tips], tip_offsets=np.stack([off] * 5 + [S * off] * 5),
                tip_offset=off, hand="sharpa", palm_site=sites[0], palm_sites=sites, arm_joints=arm_j,
                joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)])


class G1Play(HandPlay):
    domain, task = "handplay", "g1"

    def __init__(self, cfg):
        self.cfg = cfg
        self._check(cfg)
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        self.max_reward = float(cfg.w_reach + cfg.w_lift + cfg.w_goal + cfg.w_bonus)
        self.sizes, self.lpeg, self._kd, self._c = None, None, None, None
        z = np.load(DATA / cfg.g1_bank)
        st = json.loads(str(z["settings"]))
        P = tho.pool(st["counts"], st["pool_seed"])
        assert len(P["mass"]) == len(z["mass"]) and np.allclose(P["mass"], z["mass"]), \
            f"{cfg.g1_bank}: made for another pool than two_hand_objects.pool()"
        kinds = [k for k in cfg.g1_kinds.replace(" ", "").split(",") if k]
        assert kinds and all(k in tho.KINDS for k in kinds), f"task.g1_kinds={cfg.g1_kinds!r}: of {tho.KINDS}"
        keep = np.flatnonzero(np.isin(P["kind"], [tho.KINDS.index(k) for k in kinds]))
        assert len(keep), f"task.g1_kinds={cfg.g1_kinds!r}: no such objects in the bank's pool"
        P = {k: v[keep] for k, v in P.items()}
        if cfg.obj_mass_scale != 1.0:
            for k in ("mass", "inertia"):
                P[k] = P[k] * cfg.obj_mass_scale
        self.pool = P
        self.n_eval = int(z["n_eval"])
        self.n_train = int(z["pos"].shape[1]) - self.n_eval
        # the bank on the device in float16 (positions to 0.25 mm, rotations to 0.06 deg): half the program's constants
        self.goal_bank = {k: z[k][keep].astype(np.float16) for k in ("start_pos", "start_quat", "pos", "quat")}
        zone = z["zone"][keep].astype(int)
        prev = np.concatenate([z["start_zone"][keep][..., None].astype(int), zone[..., :-1]], -1)
        hand = ((prev == 1) & (zone == 2)) | ((prev == 2) & (zone == 1))   # goals that pass the object between hands
        self.hand_cum = np.concatenate([np.zeros(hand.shape[:2] + (1,), int), np.cumsum(hand, -1)], -1)
        self.bank_info = dict(file=cfg.g1_bank, objects=int(len(keep)), chains=int(z["pos"].shape[1]),
                              n_eval=self.n_eval, goals=int(z["pos"].shape[2]))
        self.p2p_b = dict(scene.p2p_bounds(P), capsule=cfg.obj_capsule)
        self.p2p_g = scene.p2p_geoms(self.p2p_b)
        self.xml = self._build()

    @staticmethod
    def _check(cfg):
        """The options this task implements; the rest are the one-hand task's."""
        # the one-hand task's arm, its options and the ones that read one palm, one hand or its own goals
        off = ("arm", "sizes", "obj_first", "p2p_goal_bank", "arm_kp", "arm_kd", "arm_effort", "arm_d", "w_vel_arm_j",
               "arm_damping_ratio", "arm_modal", "reset_clear", "push_force", "push_torque", "delay_obj", "noise_obj_pos",
               "noise_obj_rot", "w_slip", "grip_ctrl", "w_vib", "w_band", "w_ftrack", "w_touch_force", "force_cap",
               "finger_cap_deg", "goal_reach", "jump", "calls", "split", "memory")
        for k in off:
            v = getattr(cfg, k)
            assert not v, f"task.robot=g1: not with task.{k} ({v!r})"
        assert cfg.adapt <= 1, "task.robot=g1: not with task.adapt"
        assert not cfg.goal_clear and cfg.p2p_goal_clear < 0, "task.robot=g1: the bank's goals clear the table already"
        assert cfg.arm_gain_span == 1 and cfg.finger_kp_scale == 1.0 and not cfg.self_collide
        assert cfg.goals == "p2p" and cfg.reward == "levels" and cfg.obs_set == "p2p", \
            "task.robot=g1: goals=p2p, reward=levels, obs_set=p2p"
        assert cfg.obj_kp_reward == "fixed", "task.robot=g1: Play2Perfect's fixed-size goal keypoints (obj_kp_reward=fixed)"
        assert cfg.critic_extra == "none", "task.robot=g1: critic_extra reads one palm"
        assert cfg.cone == "pyramidal" and cfg.inertia == "body" and cfg.invweight in ("per_world", "per_world_mass"), \
            "task.robot=g1: per-world objects need cone=pyramidal, inertia=body, invweight=per_world(_mass)"
        assert cfg.shape == "box" and cfg.goals != "socket"

    def _build(self):
        """The scene's MJCF: the floating Sharpa scene with the task's hand settings (scene.compose), its hand taken
        twice onto the G1 (g1.build), the object at the pool's bounds."""
        c = self.cfg
        hand = scene.compose(timestep=c.timestep, mass=c.mass, mu=c.mu, self_pairs=c.self_pairs, self_margin=c.self_margin,
                             hand_shapes=c.hand_shapes, hand_contact=c.hand_solimp + (";" + c.hand_solref if c.hand_solref else ""),
                             self_contact=c.self_solimp, hand_margin=c.hand_margin, hand_pad=c.hand_pad, cone=c.cone,
                             hand="sharpa", nativeccd=c.nativeccd)
        mu = c.mu_rest if c.mu_rest > 0 else c.mu
        if c.mu_rest > 0:
            hand = scene.set_friction(hand, c.mu_rest, c.mu_tip)
        if c.tip_pad:
            hand = scene.set_tip_pad(hand, [float(x) for x in c.tip_pad.replace(";", ",").split(",")])
        solimp = c.obj_solimp + (";" + c.obj_solref if c.obj_solref or c.obj_solmix else "") + (
            f";{c.obj_solmix:g}" if c.obj_solmix else "")
        xml = g1.build(scene.p2p_body(self.p2p_b, mu, solimp), hand, mu=mu, cross="tips", rim=c.g1_rim)
        if c.obj_condim != 3:
            xml = scene.set_obj_condim(xml, c.obj_condim, c.obj_torsion)
        import re as _re
        if c.ccd_tol > 0 or c.ccd_iters > 0:
            extra = ((f' ccd_tolerance="{c.ccd_tol:g}"' if c.ccd_tol > 0 else "")
                     + (f' ccd_iterations="{c.ccd_iters}"' if c.ccd_iters > 0 else ""))
            xml, k = _re.subn(r"<option\b", "<option" + extra, xml, count=1)
            assert k == 1
        if c.impratio > 0:
            tag = _re.search(r"<option\b[^>]*>", xml).group(0)
            new = (_re.sub(r'impratio="[^"]*"', f'impratio="{c.impratio:g}"', tag) if "impratio=" in tag
                   else tag.replace("<option", f'<option impratio="{c.impratio:g}"', 1))
            xml = xml.replace(tag, new, 1)
        return xml

    def visual_xml(self):
        """The scene with the G1's and both Sharpas' visual meshes and its contact shapes hidden (g1.add_visuals), for
        drawing only."""
        return g1.add_visuals(self.xml, scene.compose(hand="sharpa", visual=True))

    def arm_joints(self):
        return tuple(n for s in g1.SIDES for n in g1.arm_joints(s))

    def hand_roots(self):
        return tuple(g1.hand_root(s) for s in g1.SIDES)

    def arm_gains(self):
        """The arm servos' kp and kd (14 each) as g1.build makes them (G1's gains, kp x 5, kd x sqrt 5)."""
        k = 5.0
        g = [bimanual._gains(n) for n in self.arm_joints()]
        return [x[1] * k for x in g], [x[2] * k ** 0.5 for x in g]

    def _servo(self, xml):
        return xml

    def notes(self, task):
        return [f"Unitree G1 upper body (pelvis fixed, waist locked, torso leaning {g1.LEAN:.2f} rad), Play2Perfect's Sharpa "
                "on each wrist (the right one mirrored), no gravity compensation, the G1's arm torque limits",
                f"two-hand pool: {', '.join(f'{k} {int((self.pool['kind'] == i).sum())}' for i, k in enumerate(tho.KINDS) if (self.pool['kind'] == i).any())}; "
                f"bank {self.bank_info}"] + (["right hand off (parked)"] if self.cfg.g1_hands == "left" else [])

    # ------------------------------------------------------------------ constants
    def consts(self, env):
        if self._c is not None:
            return self._c
        import mujoco
        m, cfg = env.original, self.cfg
        assert m.nq == env.nq and m.nv == env.nv and m.nu == env.nu, "the converted model changed the state layout"
        L = layout(m)
        names = L["names"]
        lo, hi = np.array(m.actuator_ctrlrange, np.float32).T
        dscale = np.full(m.nu, cfg.d_fing, np.float32)
        dscale[L["base_act"]] = cfg.d_arm
        dscale[[i for i, n in enumerate(names) if n.startswith("pad")]] = 0.0
        if cfg.g1_hands == "left":                     # the right arm's and hand's servos hold their start targets
            dscale[[i for i, n in enumerate(names) if n.startswith(("right_", "A_right_"))]] = 0.0
        fabs = np.zeros(m.nu, bool)
        if cfg.finger_action == "absolute":
            fabs[:] = dscale > 0
            fabs[L["base_act"]] = False
            assert fabs.any() and np.all(hi[fabs] > lo[fabs])
        robot_v = set(L["hand_v"].tolist())
        arm_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in L["arm_joints"]],
                         np.int32)
        fing_v = np.array(sorted(robot_v - set(arm_v.tolist())), np.int32)
        if not (cfg.w_vel_arm > 0 or cfg.w_vel_hand > 0):
            arm_v = fing_v = None
        # the start pose: fingers bent a little and the thumbs opposed (scene.pose0), the palms at g1.HOME by IK
        pose0 = np.array(m.qpos0, np.float32)
        for j in range(m.njnt):
            a, name = int(m.jnt_qposadr[j]), L["joint_names"][j]
            if name.endswith("_MCP_FE") and "thumb" not in name:
                pose0[a] = 0.3
            if name.endswith("_thumb_CMC_FE"):
                pose0[a] = 0.6
        target = dict(g1.HOME, **({"right": PARK} if cfg.g1_hands == "left" else {}))
        d = mujoco.MjData(m)
        d.qpos[:] = pose0
        g1.home(m, d, target)
        pose0[L["base_q"]] = d.qpos[L["base_q"]]
        err = {s: float(np.linalg.norm(d.site_xpos[L["palm_sites"][i]] - np.array(target[s]))) for i, s in enumerate(g1.SIDES)}
        # (g1.home holds the palm exactly palm down and gives up a few cm of position for it: 2.5 cm at g1.HOME)
        assert max(err.values()) < 0.05, f"no arm pose reaches the start palms: {err}"
        palm_R0 = np.stack([d.site_xmat[s].reshape(3, 3) for s in L["palm_sites"]]).astype(np.float32)
        home = dict(q=d.qpos[L["base_q"]].tolist(), palm_err=err)
        if cfg.g1_hands == "left":                     # the parked hand: all of it behind the table's near edge
            rb = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_roll_link")}
            for b in range(m.nbody):                   # bodies come after their parents
                if int(m.body_parentid[b]) in rb:
                    rb.add(b)
            home["park_max_x"] = float(d.xpos[sorted(rb), 0].max())
            assert home["park_max_x"] < -g1.TABLE["half_x"] - 0.01, f"the parked right hand reaches the table: {home}"
        qlo, qhi = np.full(m.nq, -np.inf, np.float32), np.full(m.nq, np.inf, np.float32)
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                qlo[m.jnt_qposadr[j]], qhi[m.jnt_qposadr[j]] = m.jnt_range[j]
        fingers = np.array([a for a in L["hand_q"] if a not in set(L["base_q"].tolist())], np.int32)
        arm_noise_q = L["base_q"][:7] if cfg.g1_hands == "left" else L["base_q"]
        kp = (0.75 * np.array([0.141, 0.03025, 0.0271]) * KP_P2P).astype(np.float32)   # Play2Perfect's fixed keypoints
        P = self.pool
        blk, inert = scene.p2p_block(P, self.p2p_g)
        from . import p2p_objects
        pool = dict(P=P, blk=blk, inert=inert, rest_z=P["rest_z"].astype(np.float32), scale=P["scale"].astype(np.float32),
                    kp_obs=(0.75 * p2p_objects.OBJECT_BASE_SIZE * P["scale"][:, None, :] * KP_P2P[None]).astype(np.float32),
                    kp_scaled=False, cache={}, r_reward=P["r_reward"].astype(np.float32),
                    kind=np.eye(len(tho.KINDS), dtype=np.float32)[P["kind"]])
        self._c = dict(L=L, site0=np.zeros(3, np.float32), clear=None, palm_normal=palm_R0[0], palm_R0=palm_R0, lo=lo,
                       hi=hi, dscale=dscale, fabs=fabs, arm_v=arm_v, arm_w=None, fing_v=fing_v, pose0=pose0, qlo=qlo,
                       qhi=qhi, fingers=fingers, arm_noise_q=arm_noise_q, kp=kp, tips=np.zeros((1, 10), np.float32),
                       rest_z=None, home=home, read=L["read"], pair_tip=None, sizes=None, models=None, pool=pool,
                       socket=None)
        return self._c

    def pair_tip(self, env):
        """(npair + 1, 10): 1 where the pair joins fingertip k (left hand's five, then the right's) and the object."""
        c = self.consts(env)
        if c["pair_tip"] is None:
            from nablaengine.envs.dmc import _pair_bodies
            b1, b2 = _pair_bodies(env)
            ob, tb = c["L"]["obj_body"], c["L"]["tip_bodies"]
            T = np.zeros((len(b1), len(tb)), np.float32)
            for k, t in enumerate(tb):
                T[:, k] = ((b1 == t) & (b2 == ob)) | ((b2 == t) & (b1 == ob))
            T[-1] = 0
            c["pair_tip"] = T
        return c["pair_tip"]

    def tips(self, env, F):
        """(B, 10, 3) the fingertip pads: the left hand's five, then the right's."""
        L = self.consts(env)["L"]
        off = L["tip_offsets"]
        return jnp.stack([F.xpos[:, b] + mv(F.xmat[:, b], jnp.asarray(off[k])) for k, b in enumerate(L["tip_bodies"])], 1)

    def tool_in_palm(self, env, F, s):
        raise NotImplementedError("task.robot=g1: no single palm")

    def _out(self, p):
        return ((jnp.abs(p[:, 0]) > OUT_X) | (jnp.abs(p[:, 1]) > OUT_Y) | (p[:, 2] > OUT_Z) | (p[:, 2] < -OUT_FALL))

    # ------------------------------------------------------------------ starts and goals: the bank
    def _chain_index(self, gseed, xp=jnp):
        """The world's chain of its object: training (gseed >= 0) one of the first n_train, the evaluator (gseed < 0)
        one of the last n_eval."""
        i = gseed.astype(xp.int32)
        return xp.where(gseed < 0, self.n_train + (-1 - i) % self.n_eval, i % self.n_train)

    def _bank(self, a, k):
        b = self.goal_bank
        oid = jax.lax.stop_gradient(a["oid"]).astype(jnp.int32)
        j = self._chain_index(jax.lax.stop_gradient(a["gseed"]))
        k = jnp.clip(jnp.asarray(k).astype(jnp.int32), 0, b["pos"].shape[2] - 1)
        pos = jnp.asarray(b["pos"])[oid, j, k].astype(F32)
        return pos, quat_mat(jnp.asarray(b["quat"])[oid, j, k].astype(F32))

    def bank_goal(self, gseed, k):
        raise NotImplementedError("task.robot=g1: goals by object (G1Play._bank)")

    def _start(self, a):
        """The object's start (position (B, 3), quaternion (B, 4)) of the world's chain, 1 mm above the table."""
        b = self.goal_bank
        oid = jax.lax.stop_gradient(a["oid"]).astype(jnp.int32)
        j = self._chain_index(jax.lax.stop_gradient(a["gseed"]))
        p = jnp.asarray(b["start_pos"])[oid, j].astype(F32) + jnp.asarray([0.0, 0.0, 1e-3], F32)
        q = jnp.asarray(b["start_quat"])[oid, j].astype(F32)
        return p, q / norm(q)[:, None]

    def _goal_fields(self, a):
        gpos, Rg = self._bank(a, jnp.zeros_like(a["gseed"]))
        kp = jnp.asarray(self.consts_cached()["kp"])
        gkp = gpos[:, None, :] + mv(Rg[:, None], kp[None])
        B = gpos.shape[0]
        return {"goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12)}

    def consts_cached(self):
        assert self._c is not None, "consts() first"
        return self._c

    def reset(self, env, rnd, B):
        c, cfg = self.consts(env), self.cfg
        L = c["L"]
        q = jnp.broadcast_to(jnp.asarray(c["pose0"]), (B, env.nq))
        fm, am = np.zeros(env.nq, np.float32), np.zeros(env.nq, np.float32)
        fm[c["fingers"]] = 1.0
        am[c["arm_noise_q"]] = 1.0
        noise = rnd.uniform((B, env.nq), -cfg.reset_joint_noise, cfg.reset_joint_noise)
        q = jnp.clip(q + noise * jnp.asarray(fm), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        an = rnd.uniform((B, env.nq), -cfg.reset_arm_noise, cfg.reset_arm_noise)
        q = jnp.clip(q + an * jnp.asarray(am), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        N = len(c["pool"]["rest_z"])
        oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, N)).astype(jnp.int32)) % N
        zero = jnp.zeros((B,), F32)
        extra = {"oid": oid.astype(F32), "since": zero, "goals": zero, "near": zero, "tol": zero - 1.0, "gema": zero - 1.0,
                 "clk": zero, "gseed": rnd.uniform((B,), 0.0, 2.0 ** 24)}
        p0, q0 = self._start(extra)
        a = L["obj_q"]
        q = q.at[:, a:a + 3].set(p0).at[:, a + 3:a + 7].set(q0)
        tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        aux = {"tgt": tgt, **self._goal_fields(extra), "goal_angle": zero, "tipc": jnp.zeros((B, len(L["tip_bodies"])), F32),
               "hold": zero, "succ": zero, "lifted": zero, "regrasp": zero,
               "rest_z": jnp.asarray(c["pool"]["rest_z"])[oid], **extra}
        return q, jnp.zeros((B, env.nv), F32), aux

    def bank_start(self, env, s, a):
        """The evaluator's start: the object at the start of the chain its seed (a["gseed"] < 0) picks, and its first
        goal (s: the env state after reset; env: the engine task)."""
        ts = s.ts
        o = self.consts(env)["L"]["obj_q"]
        p0, q0 = self._start(a)
        qpos = ts.qpos.at[:, o:o + 3].set(p0).at[:, o + 3:o + 7].set(q0)
        ts2 = ts._replace(qpos=qpos, aux={**a, **self._goal_fields(a)})
        return s._replace(ts=env._attach(ts2))

    def eval_rows(self, m):
        """The evaluator's G1 rows: goals per episode by object kind, handover goals reached per episode (a goal in
        one hand's own zone after one in the other's), from its records m (goals, oid, gseed)."""
        P, g = self.pool, m["goals"]
        oid = m["oid"].astype(int)
        out = {}
        for i, name in enumerate(tho.KINDS):
            s = P["kind"][oid] == i
            if s.any():
                out[f"goals_{name}"] = float(np.mean(g[s]))
        j = np.asarray(self._chain_index(np.asarray(m["gseed"]), np))
        k = np.clip(g.astype(int), 0, self.hand_cum.shape[2] - 1)
        h = self.hand_cum[oid, j, k]
        out["handovers_per_episode"] = float(np.mean(h))
        tool = P["kind"][oid] == tho.KINDS.index("tool")
        if tool.any():
            out["handovers_per_tool_episode"] = float(np.mean(h[tool]))
        return out

    # ------------------------------------------------------------------ observation and reward
    def _palm_quat_ref(self, R, ref):
        """The palm's quaternion (w x y z); quat_sign = continuous: on the side of the hand's start orientation."""
        q = mat2quat(R)
        if self.cfg.quat_sign == "positive":
            return q
        r = mat2quat(jnp.asarray(ref, F32).reshape(1, 3, 3))
        return q * jnp.where(jnp.sum(q * r, -1, keepdims=True) < 0, -1.0, 1.0)

    def obs(self, env, s, F, seen=None):
        """Play2Perfect's actor list (HandPlay.obs, obs_set = p2p) with palm pose, fingertips and keypoints per hand
        (left, then right), and the object's kind (one-hot over two_hand_objects.KINDS)."""
        assert seen is None, "task.robot=g1: no delayed or noisy object pose (task.delay_obj, noise_obj_*)"
        c = self.consts(env)
        L = c["L"]
        op, oR = self.obj_pose(env, F)
        palms = [F.site_xpos(si) for si in L["palm_sites"]]
        if self.cfg.obs_barrier:
            op, oR, palms = jax.lax.optimization_barrier((op, oR, palms))
        oid = s.aux["oid"].astype(jnp.int32)
        ko = jnp.asarray(c["pool"]["kp_obs"])[oid]
        Rg = s.aux["goal_R"].reshape(-1, 3, 3)
        k_obj = op[:, None, :] + mv(oR[:, None], ko)
        k_goal = s.aux["goal_pos"][:, None, :] + mv(Rg[:, None], ko)
        tips = self.tips(env, F)
        B = op.shape[0]
        ov = L["obj_v"]
        d = {"joint_pos": s.qpos[:, jnp.asarray(L["hand_q"])], "joint_vel": s.qvel[:, jnp.asarray(L["hand_v"])],
             "prev_action_targets": s.aux["tgt"], "palm_pos": jnp.concatenate(palms, -1),
             "palm_rot": jnp.concatenate([self._palm_quat_ref(F.site_xmat(si), c["palm_R0"][h])[:, [1, 2, 3, 0]]
                                          for h, si in enumerate(L["palm_sites"])], -1),
             "object_rot": self._obj_quat(L, s, oR)[:, [1, 2, 3, 0]],
             "fingertip_pos_rel_palm": jnp.concatenate([(tips[:, 5 * h:5 * h + 5] - p[:, None]).reshape(B, 15)
                                                        for h, p in enumerate(palms)], -1),
             "keypoints_rel_palm": jnp.concatenate([(k_obj - p[:, None]).reshape(B, 12) for p in palms], -1),
             "keypoints_rel_goal": (k_obj - k_goal).reshape(B, 12),
             "object_scales": jnp.asarray(c["pool"]["scale"])[oid], "object_kind": jnp.asarray(c["pool"]["kind"])[oid]}
        if self.cfg.obs_objvel:
            d["object_vel"] = jnp.concatenate([s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]], -1)
        if self.cfg.obs_effort:
            d["servo_effort"] = self._finger_load(env, c, s)
        if self.cfg.obs_barrier:
            d = dict(zip(d, jax.lax.optimization_barrier(tuple(d.values()))))
        return d

    def tip_gaps(self, env, s, F):
        """(B, 10) gap (m) between each fingertip's collision capsule and the object's surface (HandPlay.tip_gaps)."""
        c = self.consts(env)
        off, rad = self.tip_caps(env)
        b = np.asarray(c["L"]["tip_bodies"])
        pts = F.xpos[:, b][:, :, None, :] + jnp.einsum("bkij,kpj->bkpi", F.xmat[:, b], jnp.asarray(off))
        n = len(b)
        d = self.surface_dist(env, s, F, pts.reshape(pts.shape[0], 3 * n, 3), jnp.repeat(jnp.asarray(rad), 3))
        return jnp.min(d.reshape(-1, n, 3), -1)

    def _reach_dist(self, env, s2, F, op):
        """The closer hand's reach distance (m): per hand the mean over its five fingertips and palm (task.reach_to),
        the smaller of the two (only the left with g1_hands=left). Nothing pays for bringing the second hand."""
        L = self.consts(env)["L"]
        palms = jnp.stack([F.site_xpos(si) for si in L["palm_sites"]], 1)           # (B, 2, 3)
        B = op.shape[0]
        if self.cfg.reach_to == "surface":
            dt = self.tip_gaps(env, s2, F).reshape(B, 2, 5)
            dp = self.surface_dist(env, s2, F, palms)
        else:
            dt = norm(self.tips(env, F) - op[:, None, :]).reshape(B, 2, 5)
            dp = norm(palms - op[:, None, :])
        d = (jnp.sum(dt, -1) + dp) / 6.0
        return d[:, 0] if self.cfg.g1_hands == "left" else jnp.min(d, -1)

    def _kp_radius(self, env, s, p):
        """The object's own radius (two_hand_objects r_reward): a ball's radius, a box's largest half extent, half a
        tool's handle."""
        return jnp.asarray(self.consts(env)["pool"]["r_reward"])[jax.lax.stop_gradient(s.aux["oid"]).astype(jnp.int32)]
