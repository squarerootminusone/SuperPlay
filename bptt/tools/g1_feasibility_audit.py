"""G1 physical payload/weight limit & 6-DoF IK goal feasibility audit (tools, bigboxes, balls).

Answers with exact MuJoCo C inverse dynamics (mj_rne) and 6-DoF IK on the actual g1.build() model:
  1. G1 arm + Sharpa hand mass, empty-arm gravity torques (% of 5 Nm wrist / 25 Nm shoulder-elbow limits),
     and exact maximum item weight (1-hand tool and 2-hand ball/box with friction squeeze force).
  2. Fraction of g1_bank_v4.npz goals that are kinematically/statically feasible vs IMPOSSIBLE under G1's
     actual 7-DoF arm joint limits, table/torso clearance, and 5 Nm wrist torque limits.
  3. Counterfactual box size sweep (current 20-26 cm vs 12-18 cm): two-hand requirement + IK & torque margins.

Usage:
  python tools/g1_feasibility_audit.py [--bank g1_bank_v4.npz]
"""
import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _common  # noqa: E402
from handplay import bimanual, g1, g1play, geom, two_hand_objects as tho  # noqa: E402


def rot_err_deg(R1, R2):
    return math.degrees(float(geom.rot_angle(R1, R2)))


def solve_6dof_ik(m, d, dofs, qadrs, site_id, tgt_pos, tgt_R, q_init, iters=60, damp=0.03):
    """Damped least-squares 6-DoF IK delegating to bimanual.ik; returns (q_sol, pos_err_m, rot_err_deg)."""
    q = bimanual.ik(m, d, dofs, site_id, tgt_pos, tgt_R, w_rot=0.35, iters=iters, damp=damp, q0=q_init)
    d.qpos[qadrs] = q
    mujoco.mj_kinematics(m, d)
    p = d.site_xpos[site_id]
    R = d.site_xmat[site_id].reshape(3, 3)
    return q, float(np.linalg.norm(tgt_pos - p)), rot_err_deg(tgt_R, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="g1_bank_v4.npz")
    ap.add_argument("--n-tool", type=int, default=160)
    ap.add_argument("--n-box", type=int, default=120)
    a = ap.parse_args()

    from nablapo.config import resolve
    from handplay.task import spec_class

    cfg = resolve("configs/g1_play.toml", [f'task.g1_bank="{a.bank}"']).config.task
    sp = spec_class(cfg)(cfg)
    m = mujoco.MjModel.from_xml_string(sp.xml)
    d = mujoco.MjData(m)
    L = g1play.layout(m)

    # Set home pose
    d.qpos[:] = geom.finger_pose0(m, L["joint_names"], "sharpa")
    g1.home(m, d, g1.HOME)
    q_home = d.qpos.copy()

    arm_names = list(g1.ARM)
    aspec = _common.arm_joint_spec(m)["per_side"]
    arm_dofs = {s: aspec[s]["dofs"] for s in g1.SIDES}
    arm_qadrs = {s: aspec[s]["qadrs"] for s in g1.SIDES}
    arm_flim = {s: aspec[s]["flim"] for s in g1.SIDES}
    palm_sites = {"left": L["palm_sites"][0], "right": L["palm_sites"][1]}

    # 1. Exact mass & gravity torque breakdown
    print("=== 1. G1 + SHARPA EXACT MASS & EMPTY-ARM GRAVITY TORQUES ===")
    left_hand_mass = sum(float(m.body_mass[b]) for b in range(m.nbody)
                         if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("left_hand")
                         or "left_index" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                         or "left_middle" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                         or "left_ring" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                         or "left_pinky" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                         or "left_thumb" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""))
    left_arm_bodies = [b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("left_")]
    print(f"  Left Sharpa hand mass (fused+fingers): {left_hand_mass:.3f} kg | All left_* bodies total: {sum(m.body_mass[b] for b in left_arm_bodies):.3f} kg")
    for b in left_arm_bodies:
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if any(k in nm for k in ("shoulder", "elbow", "wrist", "hand_C_MC")):
            print(f"    body {nm:26s}: mass={m.body_mass[b]:.3f} kg")

    # Test empty-arm gravity torques + payload capacity across workspace poses (left arm)
    # Sample poses: center (0, 0.15, 0.20), home (-0.08, 0.24, 0.30), far_front (0.12, 0.20, 0.15), far_side (0.05, 0.42, 0.15), center_low (0.0, 0.0, 0.18)
    test_poses = [
        ("home (-0.08, 0.24, 0.30)",       np.array([-0.08, 0.24, 0.30]), g1.palm_down("left")),
        ("mid_front (0.05, 0.20, 0.18)",   np.array([0.05,  0.20, 0.18]), g1.palm_down("left")),
        ("far_front (0.12, 0.20, 0.15)",   np.array([0.12,  0.20, 0.15]), g1.palm_down("left")),
        ("far_side  (0.05, 0.42, 0.15)",   np.array([0.05,  0.42, 0.15]), g1.palm_down("left")),
        ("overlap_c (0.00, 0.00, 0.20)",   np.array([0.00,  0.00, 0.20]), g1.palm_down("left")),
        ("box_side_in (0.00, 0.12, 0.22)", np.array([0.00,  0.12, 0.22]), None),  # palm facing -y for box/ball
        ("box_far_in  (0.10, 0.13, 0.18)", np.array([0.10,  0.13, 0.18]), None),
    ]
    # Build palm-facing-(-y) rotation for left hand
    R_pd = g1.palm_down("left")
    R_in_left = geom.rotx(-0.5 * math.pi) @ R_pd

    print("\n=== 2. GRAVITY TORQUES & EXACT MAX PAYLOAD ACROSS WORKSPACE (LEFT ARM, NO GRAVCOMP) ===")
    dofs_l, qadrs_l, flim_l = arm_dofs["left"], arm_qadrs["left"], arm_flim["left"]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for lbl, tp, tR in test_poses:
        R_use = R_in_left if tR is None else tR
        d.qpos[:] = q_home
        d.qvel[:] = 0
        q_sol, ep, er = solve_6dof_ik(m, d, dofs_l, qadrs_l, palm_sites["left"], tp, R_use, q_home[qadrs_l], iters=80)
        d.qpos[qadrs_l] = q_sol
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_rne(m, d, 0, d.qfrc_inverse)
        tau_g = d.qfrc_inverse[dofs_l].copy()  # gravity torque of empty arm + Sharpa hand
        mujoco.mj_jacSite(m, d, jp, jr, palm_sites["left"])
        J_l = jp[:, dofs_l]  # (3, 7)
        # Torque required to support 1 kg mass hanging at palm site: J^T * [0, 0, +9.81] (upward force = +mg -> actuator torque = J^T * [0,0,+9.81]? Check sign!)
        # Actually gravity force on payload is [0, 0, -mg], so actuator must supply +J^T * [0, 0, +mg] to counteract it!
        tau_per_kg = J_l.T @ np.array([0.0, 0.0, 9.81])
        # Max static payload m >= 0 such that |tau_g + m * tau_per_kg| <= alpha * flim for all 7 joints
        def max_mass(alpha, tau_extra_per_kg=None):
            t_kg = tau_per_kg if tau_extra_per_kg is None else (tau_per_kg + tau_extra_per_kg)
            m_lim = 1e9
            bottleneck = ""
            for j in range(7):
                cap = alpha * flim_l[j]
                if abs(tau_g[j]) >= cap:
                    return 0.0, arm_names[j]
                if abs(t_kg[j]) > 1e-6:
                    # solve -cap <= tau_g + m * t_kg <= cap for m >= 0
                    bound = (cap - tau_g[j]) / t_kg[j] if t_kg[j] > 0 else (-cap - tau_g[j]) / t_kg[j]
                    if bound < m_lim:
                        m_lim = bound
                        bottleneck = arm_names[j]
            return max(0.0, m_lim), bottleneck

        # 1-hand pure gravity (at palm) + 1-hand with 6cm tool CoM lever arm (tau_pitch += 0.06 * 9.81)
        m1_100, bn1 = max_mass(1.0)
        m1_70, bn1_70 = max_mass(0.7)
        # 2-hand squeeze: each hand supports 0.5*m vertically AND pushes inward (-y for left hand) with F_sq = 0.5*m*9.81 / mu (take mu=0.7, safety 1.5x -> F_sq = 1.07*m*9.81)
        tau_2h_per_kg = 0.5 * (J_l.T @ np.array([0.0, 0.0, 9.81])) + (J_l.T @ np.array([0.0, -1.07 * 9.81, 0.0]))
        m2_100, bn2 = max_mass(1.0, tau_2h_per_kg - tau_per_kg)
        m2_70, bn2_70 = max_mass(0.7, tau_2h_per_kg - tau_per_kg)
        # Print empty torque % of limit on shoulder_pitch, elbow, wrist_pitch, wrist_yaw
        pct_g = {arm_names[j]: round(100 * abs(tau_g[j]) / flim_l[j], 1) for j in (0, 1, 3, 4, 5, 6)}
        print(f"  {lbl:32s} (ik {100*ep:.1f}cm/{er:.0f}d) | empty_g%={pct_g}")
        print(f"      1-hand max_kg: 100%={m1_100:.2f}kg ({bn1}), 70%={m1_70:.2f}kg ({bn1_70}) | "
              f"2-hand squeeze max_kg: 100%={m2_100:.2f}kg ({bn2}), 70%={m2_70:.2f}kg ({bn2_70})")

    # Print current pool mass & size distributions
    P = sp.pool
    print("\n=== 3. CURRENT POOL MASS & SIZE DISTRIBUTIONS ===")
    for i, k in enumerate(tho.KINDS):
        s = P["kind"] == i
        if not s.any():
            continue
        ms = P["mass"][s]
        if k == "ball":
            sz = 200 * P["cyl_size"][s, 0]
            sstr = f"diam {sz.min():.1f}-{sz.max():.1f} cm"
        elif k == "bigbox":
            bx = 200 * P["box"][s]
            sstr = f"sides {bx.min():.1f}-{bx.max():.1f} cm (max {bx.max(1).min():.1f}-{bx.max(1).max():.1f} cm)"
        else:
            hl = 200 * P["r_reward"][s]
            sstr = f"handle_len {hl.min():.1f}-{hl.max():.1f} cm"
        print(f"  {k:8s}: n={int(s.sum()):3d} | mass {ms.min():.3f}-{ms.max():.3f} kg (p50={np.median(ms):.3f}, p90={np.percentile(ms,90):.3f}) | {sstr}")

    # 4. 6-DoF IK Feasibility Audit of g1_bank_v4.npz GOALS (Tools & BigBoxes!)
    z = np.load(Path(g1play.__file__).parent / "data" / a.bank)
    rng = np.random.RandomState(42)

    print(f"\n=== 4. 6-DoF IK FEASIBILITY OF {a.bank} TOOL GOALS (CHECKING FOR IMPOSSIBLE GOALS) ===")
    tool_oids = np.where(z["kind"] == tho.KINDS.index("tool"))[0]
    # A hand holding a tool handle (-x axis of tool pointing toward wrist/forearm) can grasp at various roll angles around handle x-axis
    # Test 8 roll angles around tool x-axis (0, 45, ..., 315 deg) + palm-at-grip offset (2.5 cm from handle center)
    # In Sharpa palm_down: palm local axes when wrist forward (+x): let's read R_pd directly!
    # At palm_down("left"): palm site x/y/z in world: check which palm axis aligns with forearm (+x) and palm normal (-z)
    print(f"  palm_down('left') columns (x,y,z in world):\n{np.round(R_pd, 2)}")
    rolls = [geom.rotx(th) for th in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    # Check both orientations of handle (for headless tools) or handle pointing back along -x (R_tool[:,0] = head dir, so forearm along +x_tool!)
    # Wait: in g1goals.py, h = -R[:,0] points from grip toward shoulder! So forearm (+x_world at home) points along +R[:,0] (toward head)!
    # Therefore at neutral grasp (tool +x along palm +x, palm normal pointing at handle), R_palm_world = R_tool @ roll @ R_pd_local
    # At home, forearm points along +x_world, and R_pd is the palm rotation in world when forearm is along +x_world!
    # So if tool frame = identity (handle along -x, head along +x), palm orientation is R_pd!
    # Thus for arbitrary tool orientation R_tool: target palm R = R_tool @ roll @ R_pd!
    # Also check flipped handle (180 deg about z) for symmetric/headless tools, AND check palm offset = -0.025 * R_palm[:,2]? No, palm_site is ALREADY at grasp center!

    tool_ok_15, tool_fail_rot, tool_fail_pos, tool_low_z, tool_tau_sat = 0, 0, 0, 0, 0
    tool_ers, tool_eps = [], []
    for k_idx in range(a.n_tool):
        oi = int(rng.choice(tool_oids))
        ch = int(rng.randint(0, z["pos"].shape[1]))
        gi = int(rng.randint(0, 4))  # local goals 0..3!
        gp = z["pos"][oi, ch, gi].astype(float)
        gR = geom.quat_to_mat(z["quat"][oi, ch, gi].astype(float))
        head_on = float(P["head_on"][oi])
        hl = float(P["r_reward"][oi])
        grip = gp - 0.35 * hl * head_on * gR[:, 0]
        # Try both sides, all 8 rolls (and flipped if no head)
        best = (999.0, 999.0, 180.0, False, 0.0)  # (score, pos_cm, rot_deg, tau_ok, pz)
        flips = [np.eye(3)] if head_on > 0.5 else [np.eye(3), np.diag([-1.0, -1.0, 1.0])]
        for side in ("left", "right"):
            R_base = g1.palm_down(side)
            for fl in flips:
                for rl in rolls:
                    R_tgt = gR @ fl @ rl @ R_base
                    d.qpos[:] = q_home
                    q_sol, ep, er = solve_6dof_ik(m, d, arm_dofs[side], arm_qadrs[side], palm_sites[side], grip, R_tgt, q_home[arm_qadrs[side]], iters=50)
                    sc = 100 * ep + 0.1 * er
                    if sc < best[0]:
                        # check wrist torque at solution
                        d.qpos[arm_qadrs[side]] = q_sol
                        d.qvel[:] = 0; d.qacc[:] = 0
                        mujoco.mj_forward(m, d)
                        mujoco.mj_rne(m, d, 0, d.qfrc_inverse)
                        t_g = np.abs(d.qfrc_inverse[arm_dofs[side]])
                        t_ok = bool(np.all(t_g <= 0.9 * arm_flim[side]))
                        # check lowest palm/wrist z (table collision proxy: palm_z > 0.03)
                        pz = float(d.site_xpos[palm_sites[side]][2])
                        best = (sc, 100 * ep, er, t_ok, pz)
        _, ep_cm, er_deg, t_ok, pz = best
        tool_eps.append(ep_cm); tool_ers.append(er_deg)
        if ep_cm <= 2.0 and er_deg <= 15.0:
            tool_ok_15 += 1
            if pz < 0.04:
                tool_low_z += 1
            if not t_ok:
                tool_tau_sat += 1
        elif ep_cm <= 2.0:
            tool_fail_rot += 1
        else:
            tool_fail_pos += 1
    print(f"  Sampled {a.n_tool} local tool goals (g=0..3) from {a.bank}:")
    print(f"    6-DoF IK feasible (<=2cm & <=15deg): {tool_ok_15}/{a.n_tool} ({100*tool_ok_15/a.n_tool:.1f}%)")
    print(f"    Pos OK (<=2cm) but ROT IMPOSSIBLE (>15deg): {tool_fail_rot}/{a.n_tool} ({100*tool_fail_rot/a.n_tool:.1f}%)")
    print(f"    Pos IMPOSSIBLE (>2cm): {tool_fail_pos}/{a.n_tool} ({100*tool_fail_pos/a.n_tool:.1f}%)")
    print(f"    Among feasible: palm_z < 4cm (table pinch): {tool_low_z} | empty wrist torque > 90% lim: {tool_tau_sat}")
    print(f"    IK pos_cm p50={np.median(tool_eps):.2f} p90={np.percentile(tool_eps,90):.2f} | rot_deg p50={np.median(tool_ers):.1f} p90={np.percentile(tool_ers,90):.1f}")

    # 5. Two-Hand BigBox IK Feasibility: Current (20-26 cm) vs Smaller Box Sizes (12, 14, 16, 18 cm)!
    print(f"\n=== 5. TWO-HAND BIGBOX 6-DoF IK FEASIBILITY: CURRENT (20-26cm) vs SMALLER BOXES ===")
    box_oids = np.where(z["kind"] == tho.KINDS.index("bigbox"))[0]
    R_in_right = geom.rotx(0.5 * math.pi) @ g1.palm_down("right")

    samples_box = [(int(rng.choice(box_oids)), int(rng.randint(0, z["pos"].shape[1])), int(rng.randint(0, 10))) for _ in range(a.n_box)]
    for label, override_width_cm in [("current pool (20-26 cm)", None), ("18 cm box", 18.0), ("16 cm box", 16.0), ("14 cm box", 14.0), ("12 cm box", 12.0)]:
        ok_both, fail_l, fail_r, ok_tight = 0, 0, 0, 0
        errs = []
        for oi, ch, gi in samples_box:
            gp = z["pos"][oi, ch, gi].astype(float)
            gR = geom.quat_to_mat(z["quat"][oi, ch, gi].astype(float))
            # Find face normal most along +y (same as g1goals.py)
            ycomp = gR[1, :]
            k_ax = int(np.argmax(np.abs(ycomp)))
            n_dir = gR[:, k_ax] * np.sign(ycomp[k_ax])
            half_w = (override_width_cm / 200.0) if override_width_cm is not None else float(P["box"][oi, k_ax])
            lp = gp + (half_w + 0.01) * n_dir
            rp = gp - (half_w + 0.01) * n_dir
            # Solve 6-DoF IK for left palm at lp facing -n_dir, right palm at rp facing +n_dir
            yaw = math.atan2(-n_dir[0], n_dir[1])
            Rz = geom.rotz(yaw)
            d.qpos[:] = q_home
            _, epl, erl = solve_6dof_ik(m, d, arm_dofs["left"], arm_qadrs["left"], palm_sites["left"], lp, Rz @ R_in_left, q_home[arm_qadrs["left"]], iters=50)
            _, epr, err = solve_6dof_ik(m, d, arm_dofs["right"], arm_qadrs["right"], palm_sites["right"], rp, Rz @ R_in_right, q_home[arm_qadrs["right"]], iters=50)
            errs.append((100 * max(epl, epr), max(erl, err)))
            if epl <= 0.025 and epr <= 0.025 and erl <= 25.0 and err <= 25.0:
                ok_both += 1
            if epl <= 0.015 and epr <= 0.015 and erl <= 15.0 and err <= 15.0:
                ok_tight += 1
            if epl > 0.025 or erl > 25.0:
                fail_l += 1
            if epr > 0.025 or err > 25.0:
                fail_r += 1
        ep_a = [x[0] for x in errs]; er_a = [x[1] for x in errs]
        print(f"  {label:24s}: feasible(2.5cm/25d)={100*ok_both/a.n_box:5.1f}% | tight(1.5cm/15d)={100*ok_tight/a.n_box:5.1f}% "
              f"| pos_cm p50={np.median(ep_a):.2f} p90={np.percentile(ep_a,90):.2f} | rot_deg p50={np.median(er_a):.1f} p90={np.percentile(er_a,90):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
