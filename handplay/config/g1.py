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
    g1_hands: str = opt("both", "robot=g1: both hands, or left: the right arm parked behind the table's near edge with "
                        "its hand still (its actions do nothing)", choices=("both", "left"), bitwise=True)
    g1_rim: float = opt(0.02, "robot=g1: height (m) of the 1 cm rim round the table, 0 for none (rounds 1 and 2: "
                        "0.02; without it a ball let go on the table rolls off, the engine having no rolling friction)",
                        bitwise=True)
    g1_home_z: str = opt("", "robot=g1: start palm height (m) by object ('': fixed g1.HOME z=0.30; 'tool:0.15' or "
                         "'tool:0.15,0.25' for tools at fixed or uniform height and others at 0.30; 'auto:0.11' or "
                         "'auto:0.11,0.30' for general height-matched start clip(2*rest_z + clearance, 0.15, 0.30))",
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
    g1_kp_r_min: float = opt(0.0, "robot=g1: > 0 floors the reward sphere12 keypoint radius r_reward (m, e.g. 0.06) "
                             "so short tools keep strong rotational reward slope; 0: object's own r_reward",
                             min=0.0, bitwise=True)
    g1_mount_roll: float = opt(0.0, "robot=g1: Sharpa wrist mount rotation about forearm +x (rad, left hand; right "
                               "mirrored). 0 = palms outward, -1.5708 (-90 deg) = palm-down neutral, -2.6180 (-150 deg) = "
                               "balanced human neutral (palm-down, palm-in, cup40, and palm-up all within wrist_roll +-113 deg), "
                               "-3.1416 (-180 deg) = thumbs-up neutral", bitwise=True)
    g1_home_pose: str = opt("", "robot=g1: start hand pose ('': palm_down only; 'palm_in': palms-inward thumbs-up for "
                            "tall objects rest_z>=6cm and palm_down for flat objects, matching mount_roll=-pi/2 neutral "
                            "in both train and eval; 'varieties': uniform mix of 5 training poses, eval stays palm_down)",
                            choices=("", "palm_in", "varieties"), bitwise=True)
    g1_table_half_y: float = opt(0.50, "robot=g1: table half-width in y (m); 0.62 enables unreachable opposite-hand "
                                 "exclusive zones |y|>=0.44m that physically force real handovers", min=0.3, bitwise=True)
    g1_torso_col: bool = opt(False, "robot=g1: enable forearm/wrist/hand collision with torso/pelvis/head so arms "
                             "cannot clip through the chest to cheat cross-table handovers", bitwise=True)
