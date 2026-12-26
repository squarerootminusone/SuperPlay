"""Arm, hand, table, servo gains, and finger-compliance options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class ArmConfig:
    arm: str = opt("", "arm under the hand in place of the six-joint servo base", choices=("", "iiwa14"),
                   bitwise=True)
    hand: str = opt("shadow", "the hand: shadow, sharpa (W01 22-DOF), sharpa_w02 (21-DOF), "
                    "dex5s (22-DOF), or dex5_1 (20-DOF)",
                    choices=("shadow", "sharpa", "sharpa_w02", "dex5s", "dex5_1"), bitwise=True)
    arm_table: bool = opt(False, "the arm's links 3-7 touch the table (their collision spheres against the table "
                          "plane), so the arm cannot pass through it", bitwise=True)
    table: str = opt("plane", "the table. plane: an endless plane. p2p: Play2Perfect's, 0.4 m towards the arm x 0.475 m "
                     "sideways x 0.3 m thick, its top at the plane's height; an object can fall off, and the episode "
                     "then ends 0.43 m below the top, as there", choices=("plane", "p2p"), bitwise=True)
    arm_x: float = opt(-1.1, "arm base position along x, m (the table centre is the origin)", bitwise=True)
    arm_z: float = opt(0.0, "arm base height above the table, m", bitwise=True)
    d_arm: float = opt(0.02, "arm joint target change per step at action 1, rad", bitwise=True)
    arm_d: str = opt("", "the arm's target change per step at action 1 for each joint from the base, rad, comma separated, in "
                         "place of d_arm (which then does nothing)", bitwise=True)
    arm_ff: float = opt(0.0, "velocity feed-forward: the arm servo's damping acts on (joint speed - this x the target's "
                        "speed) in place of the joint speed, by shifting the command the servo gets by this x "
                        "damping / gain x target speed. 1 removes the lag of a steadily moving target (0: off)",
                        min=0.0, bitwise=True)
    arm_pose: str = opt("free", "the arm's configuration at the start, for the same palm pose. free: of several solutions the "
                        "one farthest from the joint limits. p2p: the one next to Play2Perfect's start pose (its base is "
                        "at arm_x = -0.8, arm_z = -0.53)", choices=("free", "p2p"), bitwise=True)
    arm_servo: str = opt("menagerie", "the arm's position servos. menagerie: the published iiwa 14 model's (gain 2000 "
                         "N m/rad, damping 200 N m s/rad on every joint, no torque limit). p2p: Play2Perfect's "
                         "(robots.py: gains 600, 600, 500, 400, 200, 200, 200, dampings 27.0, 27.0, 24.7, 22.1, 9.75, "
                         "9.15, 9.15, and its URDF's torque limit of 300 N m)", choices=("menagerie", "p2p"),
                         bitwise=True)
    arm_damping_ratio: float = opt(0.0, "arm_servo = p2p: dampings 2 x this x sqrt(gain x inertia) in place of "
                                   "Play2Perfect's; inertia: the joint's diagonal entry of the mass matrix at the "
                                   "start pose, hand included, the other joints held (0: Play2Perfect's dampings)",
                                   min=0.0, bitwise=True)
    arm_damping_joints: int = opt(7, "arm_damping_ratio > 0: the ratio holds for the first this many arm joints, "
                                  "counted from the base; the others keep Play2Perfect's dampings", min=1, bitwise=True)
    arm_kp: str = opt("", "arm_servo = p2p: the seven arm servo gains, N m/rad, comma separated, in place of "
                      "Play2Perfect's (empty: Play2Perfect's)", bitwise=True)
    arm_kd: str = opt("", "the same for the seven dampings, N m s/rad (not with arm_damping_ratio)", bitwise=True)
    arm_effort: str = opt("", "the same for the seven torque limits, N m (empty: 300)", bitwise=True)
    arm_modal: float = opt(0.0, "> 0: the damping of arm joints 1-4 follows the pose and the held tool so that each "
                           "mode has this damping ratio (double diagonalisation of the mass matrix and the gains; "
                           "through the command, once per control step)", min=0.0, bitwise=True)
    arm_gain_span: float = opt(1.0, "> 1: the policy sets the arm's stiffness each step, between 1/this and this times "
                               "its gains, with damping x sqrt of the same (constant damping ratio), through the "
                               "action entry of the hand scene's unused pad servo (1: off)", min=1.0, bitwise=True)
    arm_torque: str = opt("p2p", "arm_servo = p2p: the arm's torque limits. p2p: Play2Perfect's 300 N m on every joint. "
                          "real: the iiwa 14's rated 320, 320, 176, 176, 110, 40, 40 N m", choices=("p2p", "real"),
                          bitwise=True)
    d_lin: float = opt(0.01, "base translation target change per step at action 1, m", bitwise=True)
    d_rot: float = opt(0.05, "base rotation target change per step at action 1, rad", bitwise=True)
    d_fing: float = opt(0.1, "finger and wrist target change per step at action 1, rad", bitwise=True)
    finger_action: str = opt("delta", "what a finger action is. delta: a change of the servo target, d_fing per step "
                             "at action 1, stopped at the joint range (a command pushed against the range end does "
                             "nothing and has zero gradient). absolute: Play2Perfect's hand action, a position in the "
                             "joint range (-1 its lower end, 1 its upper end), which the target follows with the "
                             "moving average finger_ema; every action inside (-1, 1) moves the target. The arm or "
                             "base stays a delta either way", choices=("delta", "absolute"), bitwise=True)
    finger_ema: float = opt(0.12, "finger_action = absolute: target = finger_ema x commanded + (1 - finger_ema) x "
                            "previous, per control step. Play2Perfect uses 0.1 at 60 Hz, which is 0.12 at 50 Hz "
                            "(1 - 0.9^1.2)", min=1e-3, max=1.0, bitwise=True)
    finger_kp_scale: float = opt(1.0, "the finger servos' gains kp times this, their kv times its square root (the same "
                                 "damping ratio); force limits unchanged", min=0.0, bitwise=True)
    force_cap: float = opt(0.0, "> 0: while a finger's tip touches the tool, each of its servo targets stays close enough to "
                           "its joint's angle that the servo pushes at most this share of its force limit (kp |target - "
                           "angle| <= force_cap x limit); free fingers keep their full lead", min=0.0, bitwise=True)
    tip_pad: str = opt("", "soft fingertip pads on the five fingertip geoms only, 'SOLREF0,SOLIMP0,SOLIMP1,WIDTH,TORSION': "
                        "their solref time constant, solimp dmin, dmax and width (m), condim 4 with this torsional friction "
                        "(m), and solmix 100 so that their contacts take the pad's solref and solimp (empty: the hand's own "
                        "hard tips)", bitwise=True)
    grip_ctrl: float = opt(0.0, "> 0: a low-level grip-force layer below the policy (after the slip-reflex controllers, "
                           "arXiv 2602.16127, 2606.11767): while a finger's tip touches the tool, its servo targets stay "
                           "close enough to the joint angles that the servo pushes at most cap x its force limit; cap is "
                           "this value, raised on slip: cap = min(1, grip_ctrl (1 + grip_ctrl_slip x slip)), slip the mean "
                           "motion of the tool's keypoints in the palm's frame over the last step (cm, tool lifted), and "
                           "decays back by grip_ctrl_decay per step", min=0.0, bitwise=True)
    grip_ctrl_slip: float = opt(4.0, "grip_ctrl: the cap's gain per cm of slip per step", min=0.0, bitwise=True)
    grip_ctrl_decay: float = opt(0.9, "grip_ctrl: share of the cap above its base kept per step", min=0.0, max=1.0,
                                 bitwise=True)
    finger_cap_deg: float = opt(0.0, "> 0: every finger servo target stays within this many degrees of its joint's "
                                "angle (a compliance cap: in steady contact a servo pushes at most kp x cap)", min=0.0,
                                bitwise=True)
