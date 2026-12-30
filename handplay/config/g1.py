"""Bimanual Unitree G1 + dual-Sharpa task options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class G1Config:
    robot: str = opt("", "g1: the Unitree G1's upper body with a Sharpa hand on each wrist (pelvis fixed, waist locked) at "
                     "a 0.3 x 1 m table, with two-hand objects (balls, big boxes, tools) and goal chains that need both "
                     "hands (handplay.g1_play; '': the arm task.arm and one hand)", choices=("", "g1"), bitwise=True)
    g1_bank: str = opt("g1_bank_v1.npz", "robot=g1: the start poses and goal chains per pool object (tools/build_g1_goal_bank.py), "
                       "a file in handplay/data", bitwise=True)
    g1_kinds: str = opt("ball,bigbox,tool", "robot=g1: the object kinds in play (two_hand_objects.KINDS; the bank's "
                        "objects of other kinds are left out)", bitwise=True)
    g1_tools: str = opt("p2p", "robot=g1: the tools' shapes: Play2Perfect's boxes and cylinders, or real (twelve scanned "
                        "tools as exact smooth surfaces, handplay.real_tools; with g1_kinds=tool)", choices=("p2p", "real"), bitwise=True)
    g1_hands: str = opt("both", "robot=g1: both hands, or left: the right arm parked behind the table's near edge with "
                        "its hand still (its actions do nothing)", choices=("both", "left"), bitwise=True)
    g1_rim: float = opt(0.02, "robot=g1: height (m) of the 1 cm rim round the table, 0 for none (rounds 1 and 2: "
                        "0.02; without it a ball let go on the table rolls off, the engine having no rolling friction)",
                        bitwise=True)
    g1_home_z: str = opt("", "robot=g1: start palm height (m) ('': fixed g1.HOME z=0.30; 'uni:lo,hi' for general "
                         "object-agnostic uniform height; 'tool:0.15,0.25' per-kind; 'auto:0.11,0.30' height-matched)",
                         bitwise=True)
    g1_eval_z: float = opt(0.0, "robot=g1: if > 0, bank_start (evaluator) resets palms to this height (m, in [0.15, 0.30])",
                           min=0.0, bitwise=True)
    g1_handover_reach: str = opt("", "robot=g1: while lifted, blend reach distance 0.5*min(d_L,d_R) + 0.5*d_target toward "
                                 "the receiving hand (zone: bank's exclusive goal_zone 1/2; yside: |goal_pos.y| > 0.15)",
                                 choices=("", "zone", "yside"), bitwise=True)
    w_ho_reach: float = opt(0.0, "robot=g1: standalone lifted receiving-hand reach weight: when goal_zone is 1 (left_only) "
                            "or 2 (right_only) and object is lifted, pays w_ho_reach * gate * (1 - tanh(d_recv / ho_reach_scale)) "
                            "independent of reach_hold so the receiving hand is pulled directly onto the tool for handover",
                            min=0.0, bitwise=True)
    ho_reach_scale: float = opt(0.12, "w_ho_reach: length scale (m) of receiving-hand reach shaping", min=1e-3, bitwise=True)
    g1_reach_far: float = opt(0.0, "robot=g1: weight on the farther hand in _reach_dist: (1 - w)*min(d_L,d_R) + w*max(d_L,d_R) "
                              "(e.g. 0.3 prevents one hand from collecting 100% reach reward on balls/boxes while the second "
                              "hand stays idle)", min=0.0, max=0.5, bitwise=True)
    g1_reach_mode: str = opt("", "robot=g1: '' (legacy _reach_dist + optional w_ho_reach) or 'biomech' (general "
                             "Diedrichsen-OFC shoulder-weighted per-hand reach unifying pickup, bimanual, and handover "
                             "without goal_zone, w_ho_reach, or g1_reach_far)", choices=("", "biomech"), bitwise=True)
    g1_reach_temp: float = opt(0.10, "g1_reach_mode=biomech: softmax temperature (m) on shoulder-to-target distance",
                               min=1e-3, bitwise=True)
    g1_obs_kind: bool = opt(True, "robot=g1: include object_kind 4-dim one-hot in obs (false: infer purely from geometry)",
                            bitwise=True)
    g1_kp_r_min: float = opt(0.0, "robot=g1: > 0 floors the reward sphere12 keypoint radius r_reward (m, e.g. 0.06) "
                             "so short tools keep strong rotational reward slope; 0: object's own r_reward",
                             min=0.0, bitwise=True)
    g1_mount_roll: float = opt(-1.5707963267948966, "SET IN STONE (DO NOT CHANGE): robot=g1 Sharpa wrist mount rotation "
                               "about forearm +x (rad, left hand; right mirrored). -pi/2 (-90 deg) is exact human neutral "
                               "(in wrist_yaw_link at q=0: palm_normal=-y inward, thumb=+z up, fingers=+x forward, matching "
                               "the real Unitree G1 hand so +-90 deg wrist_roll reaches both palm-down and palm-up inside "
                               "G1's +-113 deg limit).", bitwise=True)
    g1_home_pose: str = opt("", "robot=g1: start hand pose ('': palm_down everywhere; 'palm_in_all': human-neutral "
                            "palm_in everywhere, zero rest_z branching; 'palm_in': palm_in for rest_z>=6cm and palm_down "
                            "for flat objects; 'varieties': uniform mix of 5 training poses, eval stays palm_down)",
                            choices=("", "palm_in", "palm_in_all", "varieties"), bitwise=True)
    g1_midair_p: float = opt(0.0, "robot=g1: probability of phase-diverse mid-air training resets (object starts lifted "
                             "between palms or above an upturned palm near chest center with a random bank goal; eval "
                             "always stays from the table)", min=0.0, max=1.0, bitwise=True)
    g1_table_half_y: float = opt(0.50, "robot=g1: table half-width in y (m); 0.62 enables unreachable opposite-hand "
                                 "exclusive zones |y|>=0.44m that physically force real handovers", min=0.3, bitwise=True)
    g1_torso_col: bool = opt(False, "robot=g1: enable forearm/wrist/hand collision with torso/pelvis/head so arms "
                             "cannot clip through the chest to cheat cross-table handovers", bitwise=True)
    g1_elbow_down: bool = opt(False, "robot=g1: natural human elbow-down home IK (HOME x=+0.05 instead of -0.08, "
                              "elbow-down seed, bottom-up z table) eliminating the inverted overhead elbow-up branch "
                              "and shoulder_roll limit saturation", bitwise=True)
    g1_adapt_sample: bool = opt(False, "robot=g1: automatic headroom-weighted group reset sampling: smoothly shifts "
                                "batch resets from solved groups (gema >= g1_adapt_sat) to unsolved groups with "
                                "w_g = floor + (1 - floor)*(1 - clip(gema_g/sat, 0, 1))^2, keeping >= floor rehearsal "
                                "per group and uniform eval", bitwise=True)
    g1_adapt_floor: float = opt(0.08, "g1_adapt_sample: minimum unnormalized rehearsal weight floor for solved groups",
                                min=0.01, max=1.0, bitwise=True)
    g1_adapt_sat: float = opt(25.0, "g1_adapt_sample: per-group gema goal rate treated as solved (>0: quadratic headroom; "
                              "<0: scale-free inverse-progress priority w_g = 1 / (gema_g + |sat|))",
                              min=-50.0, bitwise=True)
    g1_arm_kp: float = opt(5.0, "robot=g1: multiplier on G1_GAINS arm kp (kv scaled by sqrt) when g1_arm_gains='default'",
                           min=0.2, max=10.0, bitwise=True)
    g1_arm_gains: str = opt("default", "robot=g1: arm PD gain source ('default'=G1_GAINS*g1_arm_kp, 'sdk'=unitree_sdk2_python "
                            "60/1.5, 'rllab'=unitree_rl_lab 40/20 kd=1.0, 'mjlab'=mjlab 14.25/16.78, "
                            "'viral'=VIRAL 50Hz RL heavy-hand 100/40/20 kd=5/2/2)",
                            choices=("default", "sdk", "rllab", "mjlab", "viral"), bitwise=True)
    g1_cross: str = opt("tips", "robot=g1: cross-side left-vs-right collision scope ('tips', 'all', or 'none')",
                        choices=("tips", "all", "none"), bitwise=True)
    g1_base: str = opt("welded", "robot=g1: pelvis mounting: 'welded' (fixed upper body, waist locked, 64 dofs) or "
                       "'free' (full 29-dof legged G1 with free pelvis, legs, waist, 4 cm open tabletop and floor "
                       "contacts, 85 dofs)", choices=("welded", "free"), bitwise=True)
    g1_leg_gains: str = opt("mjlab", "robot=g1 with g1_base=free: leg and waist PD gain preset ('mjlab'=NablaPO/mjlab "
                            "10 Hz zeta=2 with widened ctrlrange, 'default'=bimanual.G1_GAINS)",
                            choices=("mjlab", "default"), bitwise=True)
    g1_leg_action: str = opt("absolute", "robot=g1 with g1_base=free: leg and waist action parameterization "
                             "('absolute'=q0_stand + 0.25*effort/kp*a like NablaPO joystick/tracking, "
                             "'delta'=accumulated targets)", choices=("absolute", "delta"), bitwise=True)
    g1_floor_geom: str = opt("plane", "robot=g1 with g1_base=free: floor collision shape ('plane': fast analytic "
                             "foot-floor, excludes smooth hand surfaces; 'box': static box allowing hands to touch "
                             "the floor)", choices=("plane", "box"), bitwise=True)
    g1_max_contacts: int = opt(0, "robot=g1: > 0 overrides NablaEngine max_contacts per world (e.g. 64 for legged G1); "
                               "0: engine default", min=0, bitwise=True)
    g1_max_rows: int = opt(0, "robot=g1: > 0 overrides NablaEngine max_rows (nefc) per world (e.g. 384 with "
                           "g1_max_contacts=64 so SPLIT_NEFC == NEFC and SimN stays single-template in shared memory); "
                           "0: engine default", min=0, bitwise=True)
    g1_fall_height: float = opt(0.25, "robot=g1 with g1_base=free: terminate episode when |pelvis_z - z_stand| > this (m)",
                                min=0.05, bitwise=True)
    g1_fall_tilt: float = opt(0.45, "robot=g1 with g1_base=free: terminate episode when |gravity_pelvis_z + 1| > this "
                              "(~57 deg at 0.45)", min=0.05, bitwise=True)
