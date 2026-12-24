"""The handplay task family for NablaPO: the bench family's environment wrapper around HandTask, its config, and two
evaluators (the deterministic policy in NablaEngine, and the same policy in MuJoCo C on the source model)."""
import dataclasses
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from nablapo.config.schema import opt
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Term
from nablapo.tasks.bench.config import BenchConfig
from nablapo.tasks.bench.env import BenchEnv
from nablapo.tasks.bench.task import BenchTask


@dataclass(frozen=True)
class HandplayConfig(BenchConfig):
    family: str = opt("handplay", "task family", choices=("handplay",))
    env: str = opt("cube", "object", choices=("cube",), bitwise=True)
    half: float = opt(0.03, "half edge of the cube, m (box: half extent along x; other shapes: radius)", bitwise=True)
    shape: str = opt("box", "object shape; capsule and roll lie along x, cylinder stands",
                     choices=("box", "sphere", "capsule", "cylinder", "roll", "lpeg"), bitwise=True)
    lpeg: str = opt("60,20,20,50", "shape=lpeg: the L-peg (two boxes, scene.lpeg_boxes): long-arm length, width, short-arm "
                    "length beyond the long arm, height, mm", bitwise=True)
    half_y: float = opt(0.0, "box: half extent along y, m (0: as half)", bitwise=True)
    half_z: float = opt(0.0, "box: half extent along z; capsule, cylinder, roll: half length, m (0: as half)",
                        bitwise=True)
    sizes: str = opt("", "several boxes in one training, each world with its own: half extents in mm, "
                     "'30x30x30+40x30x15' (the policy then also sees the size; half, half_y, half_z are unused)",
                     bitwise=True)
    invweight: str = opt("model", "with sizes: the engine's constraint inverse weights, the build model's, per "
                         "world as MuJoCo's mj_setConst (per_world) or from each world's mass only (the last two "
                         "do not build with this hand's joint friction)",
                         choices=("per_world", "per_world_mass", "model"), bitwise=True)
    inertia: str = opt("body", "with sizes: each world's box inertia through the engine's body_inertial field "
                       "(body), its torso_inertia field (torso), or not at all (fixed: every box has the inertia of "
                       "a cube of half extent `half`)", choices=("body", "torso", "fixed"), bitwise=True)
    cone: str = opt("elliptic", "friction cone of every contact (the published hand: elliptic; with the engine's "
                    "per-world parameters, so task.sizes and task.objects, NablaEngine m20 or later)", choices=("elliptic", "pyramidal"),
                    bitwise=True)
    size_obs: bool = opt(True, "with sizes: the policy and the critic see the box's half extents", bitwise=True)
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
                               "mirrored). 0 = palm-down neutral (wrist_roll=0), -1.5708 (-pi/2) = thumbs-up neutral "
                               "so both palm-down and palm-up lie within wrist_roll +-1.97 rad", bitwise=True)
    g1_home_pose: str = opt("", "robot=g1: training start hand pose variety ('': palm_down only; 'varieties': uniform "
                            "mix of palm_down, palms-inward, cupped-up, and asymmetric support+top poses; eval stays "
                            "palm_down)", choices=("", "varieties"), bitwise=True)
    g1_table_half_y: float = opt(0.50, "robot=g1: table half-width in y (m); 0.62 enables unreachable opposite-hand "
                                 "exclusive zones |y|>=0.44m that physically force real handovers", min=0.3, bitwise=True)
    g1_torso_col: bool = opt(False, "robot=g1: enable forearm/wrist/hand collision with torso/pelvis/head so arms "
                             "cannot clip through the chest to cheat cross-table handovers", bitwise=True)
    objects: str = opt("", "p2p: Play2Perfect's procedural handle-and-head objects in place of the cube, one per world "
                       "(world i gets pool object (i + offset) % N; needs cone=pyramidal; reward and success on "
                       "Play2Perfect's fixed-size keypoints; the policy sees its object scale and scaled keypoints)",
                       choices=("", "p2p"), bitwise=True)
    obj_per_type: int = opt(100, "objects: pool objects per distribution (Play2Perfect: 100 x 12 = 1,200)", min=1,
                            bitwise=True)
    obj_kp_reward: str = opt("scaled", "objects: the reward and success keypoints, scaled per world to the object "
                             "(the box corners of its scale x 0.04 x 0.75, the keypoints P2P observes) or fixed "
                             "(Play2Perfect's default config, fixed_size_keypoint_reward: one 0.141 x 0.030 x 0.027 box "
                             "x 0.75 for every object)", choices=("scaled", "fixed"), bitwise=True)
    obs_set: str = opt("p2p", "objects: the policy's observations: p2p (exactly Play2Perfect's actor list: joint_pos, joint_vel, "
                       "prev_action_targets, palm_pos, palm_rot, object_rot, fingertip_pos_rel_palm, keypoints_rel_palm, "
                       "keypoints_rel_goal, object_scales; the default) or all (the port's own fields, Play2Perfect's in its forms beside "
                       "them)", choices=("p2p", "all"), bitwise=True)
    obj_cyl: bool = opt(True, "objects: keep the cylinder-handle objects (else only cuboid handles)", bitwise=True)
    obj_capsule: bool = opt(False, "objects: collide the round handles as capsules (radius and cylinder length as "
                            "in the pool, so one diameter longer with round ends), as Play2Perfect's Isaac Lab import "
                            "does (replace_cylinders_with_capsules=True); else as cylinders", bitwise=True)
    remat_names: bool = opt(False, "with learner.window.remat: the window step keeps only the engine's named "
                            "residuals (its tape, outputs and kinematics) for the backward and recomputes the "
                            "rest (observations, rewards, networks); one stored array per name instead of "
                            "every intermediate, i.e. far fewer copies per step", bitwise=True)
    obj_cuboids: bool = opt(False, "objects: add a 13th distribution of plain cuboids (not Play2Perfect's): full lengths "
                            "30-80 mm, no head, 0.1 kg each, obj_per_type of them", bitwise=True)
    obj_mass_scale: float = opt(1.0, "objects: every object's mass and moments of inertia times this", min=1e-3,
                                bitwise=True)
    obj_mass: str = opt("", "objects: 'real' gives each tool a real tool's mass (p2p_objects.REAL_MASS, by type, the heaviest "
                        "of a type the heaviest real one), mass and moments of inertia scaled together, so the centre of "
                        "mass stays; '': Play2Perfect's densities", choices=("", "real"), bitwise=True)
    kp_len: float = opt(0.0, "keypoint distance from the object centre along each axis, m (0: half * kp_scale)",
                        bitwise=True)
    arm: str = opt("", "arm under the hand in place of the six-joint servo base", choices=("", "iiwa14"),
                   bitwise=True)
    hand: str = opt("shadow", "the hand: Menagerie's right Shadow hand, or Play2Perfect's left Sharpa hand",
                    choices=("shadow", "sharpa"), bitwise=True)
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
    reset_arm_noise: float = opt(0.05, "start: arm joint noise, rad", bitwise=True)
    reset_clear: float = opt(0.0, "start: > 0, the object's placement is redrawn (up to 8 draws, the first clear one) "
                             "until the hand's mesh-enclosing shapes (<body>_e in sharpa_left_hand.xml, after the finger and arm "
                             "noise) are this far (m) from its handle and head; 0: one draw, which can start the hand inside "
                             "the object (about 2% of the starts)", min=0, bitwise=True)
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
    w_vel_arm: float = opt(0.0, "penalty weight on the arm's joint speeds, per rad/s and joint and control step (a "
                           "smoothed absolute value, quadratic below 0.05 rad/s). Play2Perfect: 0.03 (its 'action "
                           "penalty' is this speed penalty). Counted in the reward term act", min=0.0, bitwise=True)
    w_vel_hand: float = opt(0.0, "the same for the finger joints. Play2Perfect: 0.003", min=0.0, bitwise=True)
    w_vel_arm_j: str = opt("", "seven comma-separated weights, one per arm joint 1..7, in place of w_vel_arm (which must "
                           "then be > 0 to turn the penalty on; its value is not used)", bitwise=True)
    quat_sign: str = opt("positive", "sign of the palm's and the object's quaternions in the policy's input "
                         "(obs_set = p2p). positive: w >= 0, so all four numbers change sign when the rotation "
                         "passes 180 degrees. continuous: the object's as the simulator integrates it (as "
                         "Play2Perfect), the palm's on the side of its start orientation; no jump",
                         choices=("positive", "continuous"), bitwise=True)
    value_grad: float = opt(1.0, "weight of the critic's value in the actor's gradient: the gradient that reaches the "
                            "window's actions through the critic (at the window end and at truncations) is scaled by "
                            "this; the values themselves, and so the critic's targets, are unchanged (1: the learner "
                            "as it is). Ported from the grab-play branch, where 0.1 won", min=0.0, bitwise=True)
    critic_extra: str = opt("none", "what the critic sees beyond the policy's input. objvel: the object's linear "
                            "(m/s) and angular (0.1 rad/s) velocity, which Play2Perfect's critic also gets. p2p: "
                            "Play2Perfect's privileged critic signals but the last reward: the palm's linear and angular "
                            "velocity, the object's velocity, the largest keypoint distance to the goal, each "
                            "fingertip's distance to the object, the lifted flag (3 cm latch), the episode's progress, the time since the "
                            "last goal and the goals so far (needs a learner whose actor takes the first part of the "
                            "critic normaliser, NablaPO-crit)", choices=("none", "objvel", "p2p"), bitwise=True)
    critic_priv_sg: bool = opt(False, "task.critic_extra=p2p: no gradient through the critic's privileged inputs (the "
                               "actor's gradient through the value then reaches the state by the shared inputs only; "
                               "Play2Perfect's PPO has none at all)", bitwise=True)
    log_terms: bool = opt(False, "the training log gets each reward term (rew/<term>, over the reward's maximum like "
                          "rew/reward), the batch's goals per finished episode (rew/gema), the effort cost's weight "
                          "now (rew/grip_w) and the goal tolerance (rew/p2p_tol, m; -1 until the batch gives it), in their "
                          "own units; logging only", bitwise=True)
    log_cur: bool = opt(False, "the training log gets rew/gema, rew/grip_w and rew/p2p_tol only (as log_terms, without "
                        "the reward terms); logging only", bitwise=True)
    mass: float = opt(0.1, "cube mass, kg", bitwise=True)
    mu: float = opt(1.0, "sliding friction of table and cube", bitwise=True)
    mu_rest: float = opt(0.0, "> 0: sliding friction of everything but the fingertips (table, object, palm, other finger "
                         "links, arm); 0: task.mu and the hand's own 1.0", min=0.0, bitwise=True)
    mu_tip: float = opt(1.0, "mu_rest > 0: of the five fingertip links. A contact has the larger of its two values; "
                        "Play2Perfect's 1.5 on tips and 0.5 elsewhere are averaged, which makes 1.0 at a fingertip", min=0.0,
                        bitwise=True)
    self_collide: bool = opt(False, "hand parts collide with each other", bitwise=True)
    self_pairs: str = opt("", "Sharpa: explicit hand-hand contact pairs (scene.sharpa_self_pairs: 'p2p' on the collision shapes, 'env' on shapes enclosing the meshes; '': none)",
                          bitwise=True)
    self_margin: float = opt(0.0, "Sharpa: contact margin of the self_pairs, m (the shapes are held about this far apart)",
                             min=0.0, bitwise=True)
    hand_shapes: str = opt("fit", "Sharpa: the hand's contact shapes with object and table. fit: a box or capsule fitted to each "
                           "link's collision mesh (tools/build_sharpa_assets.py; the visual mesh sticks out by up to 4 mm). enclose: "
                           "shapes that enclose each link's visual mesh (<body>_e in sharpa_left_hand.xml)", choices=("fit", "enclose"),
                           bitwise=True)
    nativeccd: bool = opt(False, "MuJoCo's native CCD on in the scene (box-box by GJK/EPA); off: box-box by the "
                          "separating-axis routine, and MuJoCo C (the evaluator, the checks) collides cylinder pairs "
                          "with libccd, unlike the engine (native CCD); on is the setting that matches with cylinders",
                          bitwise=True)
    adj_clamp_kv: int = opt(-1, "the engine adjoint's clamp_kv: 1 drops -kv lambda on a dof whose actuator force is at "
                            "its forcerange (exact: that force no longer depends on the speed); 0 keeps it (MuJoCo "
                            "Warp's adjoint, the engine's default up to m18: the Sharpa servos' gradient is off by up to "
                            "170% where one saturates); -1: the engine's default", choices=(-1, 0, 1))
    ccd_tol: float = opt(0.0, "the convex collision's (GJK/EPA) tolerance, MuJoCo's opt.ccd_tolerance; 0: MuJoCo's "
                         "default (1e-6)", bitwise=True)
    ccd_iters: int = opt(0, "the convex collision's iterations, MuJoCo's opt.ccd_iterations; 0: MuJoCo's default (35)",
                         bitwise=True)
    impratio: float = opt(0.0, "MuJoCo's opt.impratio, the ratio of frictional to normal constraint impedance (0: the hand "
                          "MJCF's, 10)", min=0.0, bitwise=True)
    obj_first: bool = opt(False, "the cube's free joint first in the state (the world model needs it there)",
                          bitwise=True)
    control_dt: float = opt(0.02, "control step, s (physics step 0.002 s)", bitwise=True)
    timestep: float = opt(0.002, "physics substep, s; control_dt must be a whole multiple of it", min=1e-5,
                          bitwise=True)
    play_timestep: float = opt(0.0, "physics substep while the policy plays rather than trains: evaluations run on their own "
                               "(nablapo's eval runner, tools/eval_checkpoints.py), recordings and the play tools (tools/record.py, "
                               "dropforce.py, rattle.py) build their environment with it; the evaluation inside training "
                               "stays at task.timestep (the engine holds one model per process); 0: task.timestep. A step shorter than the "
                               "training one steadies held tools (fewer contacts switching per substep, no step-to-step "
                               "spin flip of the tool) at no training cost", min=0.0, bitwise=True)
    episode_s: float = opt(4.0, "episode length, s", bitwise=True)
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
    obj_xy: float = opt(0.06, "start: half width of the cube's position range on the table, m", bitwise=True)
    hand_xy: float = opt(0.03, "start: half width of the palm's offset from the cube, m", bitwise=True)
    hand_z_lo: float = opt(0.11, "start: lowest palm height, m", bitwise=True)
    hand_z_hi: float = opt(0.15, "start: highest palm height, m", bitwise=True)
    reset_joint_noise: float = opt(0.05, "start: finger joint noise, rad", bitwise=True)
    goal_xy: float = opt(0.05, "half width of the goal position range, m", bitwise=True)
    goal_z_lo: float = opt(0.12, "lowest goal height, m", bitwise=True)
    goal_z_hi: float = opt(0.18, "highest goal height, m", bitwise=True)
    goal_angle_min: float = opt(30.0, "smallest goal rotation from the start orientation, degrees", bitwise=True)
    goal_angle_max: float = opt(30.0, "largest goal rotation from the start orientation, degrees", bitwise=True)
    kp_scale: float = opt(1.7, "keypoint distance from the cube centre along each axis, in half edges", bitwise=True)
    tol: float = opt(0.02, "success: every keypoint within this distance of its goal, m", bitwise=True)
    hold_steps: int = opt(10, "success: for this many control steps in a row", bitwise=True)
    goals: str = opt("", "p2p: Play2Perfect's play goals in training (upstream play_env_cfg, reset_utils, termination_utils): "
                     "the first goal anywhere in its target volume (here x +-0.2, y +-0.35, 0.07-0.42 m above the table) "
                     "with a random orientation, then on each goal reached the next one up to 10 cm per axis and 90 deg "
                     "from the last; reached once its fixed-size keypoints (needs obj_kp_reward=fixed) have been within "
                     "1.5 x the tolerance for hold_steps steps in total; the episode is truncated 10 s after the last "
                     "goal and ends at 50 goals (episode_s is then only a cap); a step is rewarded against the goal in "
                     "force during it, also the step that reaches it; the tolerance follows P2P's curriculum "
                     "(p2p_tol0 down to p2p_tol1, x 0.9 whenever finished episodes average p2p_cur_goals goals, at most "
                     "once per p2p_cur_s of simulated time), shared by the batch. socket (needs shape=lpeg): insert the "
                     "L-peg into a socket of boxes on the table (scene.socket_boxes), in two stages: first the peg "
                     "socket_pre above its inserted pose, then, once every keypoint is within socket_pre_tol of that, "
                     "the inserted pose itself; success as with no goals (tol, hold_steps) in the second stage. "
                     "catch: catch an incoming ball in the upturned hand without touching the table. "
                     "toss: toss a ball vertically from the upturned hand to target apex height and catch it back (chained). "
                     "wall: throw a ball forward against a vertical rebound wall and catch the rebound (chained). "
                     "juggle: (robot=g1) throw a ball from one hand to the other through the air and catch (chained)",
                     choices=("", "p2p", "socket", "catch", "toss", "wall", "juggle"), bitwise=True)
    cup_x: float = opt(-0.05, "goals in catch/toss/wall: palm-up home x position, m", bitwise=True)
    cup_z: float = opt(0.30, "goals in catch/toss/wall: palm-up home z height above table, m", bitwise=True)
    catch_xy: float = opt(0.09, "goals=catch: ball spawn horizontal offset range around palm, m", min=0.0, bitwise=True)
    catch_z_lo: float = opt(0.25, "goals=catch: lowest ball spawn height above palm, m", min=0.05, bitwise=True)
    catch_z_hi: float = opt(0.55, "goals=catch: highest ball spawn height above palm, m", min=0.05, bitwise=True)
    catch_vz_lo: float = opt(-2.2, "goals=catch: fastest initial downward ball velocity, m/s", bitwise=True)
    catch_vz_hi: float = opt(-0.4, "goals=catch: slowest initial downward ball velocity, m/s", bitwise=True)
    catch_vxy: float = opt(0.25, "goals=catch: max horizontal initial ball velocity, m/s", min=0.0, bitwise=True)
    toss_h_lo: float = opt(0.18, "goals=toss: minimum target apex height above release, m", min=0.05, bitwise=True)
    toss_h_hi: float = opt(0.35, "goals=toss: maximum target apex height above release, m", min=0.05, bitwise=True)
    wall_x: float = opt(0.30, "goals=wall: x coordinate of the vertical rebound wall front face, m", bitwise=True)
    wall_e: float = opt(0.75, "goals=wall: restitution of ball-wall bounce", min=0.1, max=0.98, bitwise=True)
    wall_tc: float = opt(0.012, "goals=wall: contact time constant of ball-wall bounce, s", min=0.004, bitwise=True)
    wall_reach_max: float = opt(0.12, "goals=wall: max forward palm travel during throw (anti-carry), m", min=0.02, bitwise=True)
    w_launch: float = opt(2.0, "goals in toss/wall: launch & flight shaping weight", min=0.0, bitwise=True)
    w_catch: float = opt(15.0, "goals in catch/toss/wall: one-time catch/cycle completion bonus", min=0.0, bitwise=True)
    w_calm: float = opt(2.0, "goals in catch/toss/wall: low-speed cushioning reward inside cup", min=0.0, bitwise=True)
    w_up: float = opt(0.5, "goals in catch/toss/wall: palm-up orientation alignment weight", min=0.0, bitwise=True)
    w_wrap: float = opt(1.0, "goals in catch/toss/wall: fingertip wrap reward when ball enters cup", min=0.0, bitwise=True)
    socket_clear: float = opt(0.005, "goals=socket: the hole's clearance on every side of the peg, m", min=0.0, bitwise=True)
    socket_depth: float = opt(0.025, "goals=socket: the socket's height on the table (the insertion depth), m", min=1e-3,
                              bitwise=True)
    socket_wall: float = opt(0.015, "goals=socket: the socket's wall thickness, m", min=1e-3, bitwise=True)
    socket_x: float = opt(0.02, "goals=socket: the socket's position on the table (its hole's long-arm centre), m",
                          bitwise=True)
    socket_y: float = opt(0.09, "goals=socket: the same along y, m", bitwise=True)
    socket_pre: float = opt(0.04, "goals=socket: height of the first stage's goal above the inserted pose, m", min=0.0,
                            bitwise=True)
    socket_pre_tol: float = opt(0.01, "goals=socket: the first stage is done when every keypoint is within this of its "
                                "goal, m", min=1e-4, bitwise=True)
    w_stage: float = opt(3.0, "goals=socket: reward of each step once the first stage is done (it outweighs the goal "
                         "terms' drop when the goal moves into the socket)", min=0.0, bitwise=True)
    obj_x0: float = opt(0.0, "start: centre of the object's position range on the table, m", bitwise=True)
    obj_y0: float = opt(0.0, "start: the same along y, m", bitwise=True)
    start_yaw: float = opt(180.0, "start: the object's yaw is uniform within +-this, deg", min=0.0, max=180.0, bitwise=True)
    goal_reach: float = opt(0.0, "goals=p2p: only goals at most this far from the arm's shoulder, m (0: any). With a straight "
                            "arm the centre of a held tool gets to about 1.10 m; 0.99 is 90% of that", min=0.0, bitwise=True)
    goal_clear: bool = opt(False, "goals=p2p: only goals whose tool, turned as the goal asks, is nowhere below the table's "
                           "height (Play2Perfect's rule allows up to 17 cm)", bitwise=True)
    p2p_rot_tol: float = opt(0.0, "goals=p2p: a goal also needs the object's orientation within this angle of it, deg, at "
                             "every step that counts towards reaching it and for w_near (0: no limit of its own; the "
                             "keypoints alone allow 16 deg of tilt and 59 deg of roll at 2 cm)", min=0.0, bitwise=True)
    p2p_rot_tol1: float = opt(0.0, "goals=p2p: > 0 tightens rotation tolerance from p2p_rot_tol (at p2p_tol0) down to "
                              "p2p_rot_tol1 (at p2p_tol1) in lockstep with tol (e.g. 2cm/20deg -> 1cm/10deg)", min=0.0, bitwise=True)
    p2p_tol0: float = opt(0.02, "goals=p2p: the tolerance at the start of the curriculum, m", bitwise=True)
    p2p_tol1: float = opt(0.01, "goals=p2p: the curriculum's floor, m", bitwise=True)
    p2p_cur_goals: float = opt(3.0, "goals=p2p: goals per finished episode that tighten the tolerance", bitwise=True)
    p2p_cur_s: float = opt(50.0, "goals=p2p: simulated seconds between tightenings at most (P2P: 3000 frames of "
                           "16.7 ms)", bitwise=True)
    p2p_goal_bank: str = opt("", "goals=p2p: goal chains from this file of handplay/data (tools/build_p2p_goal_bank.py), each goal "
                             "within the arm's reach with several grasps, in place of random draws; its last 512 chains "
                             "are only used by the evaluator (empty: random draws, as Play2Perfect)", bitwise=True)
    p2p_goal_clear: float = opt(-1.0, "goals=p2p: goals are raised until the object at the goal clears the table by this "
                                "much, m (-1: off; a long tool standing at a low goal would be inside the table)", bitwise=True)
    w_reach: float = opt(0.5, "reward weight: fingertips and palm near the cube", bitwise=True)
    w_lift: float = opt(1.0, "reward weight: cube height up to the goal height", bitwise=True)
    lift_low: bool = opt(False, "reward=levels: the lift term from the object's lowest point (its contact shapes' support, the table top at z = 0) in place of its centre, so that tilting a tool up with one end on the table pays nothing (21 Dec: G1 tools policies levered the handle's far end for the centre's lift)", bitwise=True)
    w_goal: float = opt(2.0, "reward weight: keypoint distance to the goal", bitwise=True)
    w_bonus: float = opt(1.5, "reward weight: keypoints within about bonus_scale of the goal", bitwise=True)
    bonus_scale: float = opt(0.02, "reward=levels: Gaussian width (m) of w_bonus = exp(-(d_r/bonus_scale)^2); tighten "
                             "to 0.012 for 1 cm / 8 deg precision", min=1e-3, bitwise=True)
    w_far: float = opt(0.0, "reward weight, per m: w_far x max(0.6 - mean keypoint distance, 0), a slope that does not "
                       "fade far from the goal (Play2Perfect's keypoint reward pays 200 per m of progress everywhere)",
                       min=0.0, bitwise=True)
    w_goal_wide: float = opt(0.0, "reward=levels: lift-gated broad goal weight, w_goal_wide * lift * (1 - tanh(d_r / goal_wide))",
                             min=0.0, bitwise=True)
    goal_wide: float = opt(0.50, "w_goal_wide: length scale (m) of the lift-gated broad goal term", min=1e-3, bitwise=True)
    reach_wide: float = opt(0.0, "reward=levels (rew_kernel=tanh): if > 0, blends 0.5*(1-tanh(d/0.08)) + 0.5*(1-tanh(d/reach_wide))",
                            min=0.0, bitwise=True)
    rew_kernel: str = opt("tanh", "reward=levels: shaping kernel for reach (s=0.08) and goal (s=0.10): tanh (1-tanh(d/s)) "
                          "or rational (1/(1+d/s), heavy-tailed without flat far tail)", choices=("tanh", "rational"),
                          bitwise=True)
    goal_lift_gate: bool = opt(False, "reward=levels: multiply the goal shaping term by lift so table sliding pays zero",
                               bitwise=True)
    goal_gate_h: float = opt(0.0, "goal_lift_gate=true: if > 0, gate goal by clip(up / goal_gate_h, 0, 1) (m, e.g. 0.04 = "
                             "full goal once 4 cm off the table) instead of full lift up / (gz - rest)", min=0.0, bitwise=True)
    cur_mode: str = opt("batch", "goals=p2p: tolerance and grip_ramp curriculum scope: batch (shared across batch), "
                        "kind (independent per object kind), or episode (stateless within-episode progressive tightening "
                        "tol=max(tol0*0.9^goals, tol1) and grip_ramp from the world's own goals)",
                        choices=("batch", "kind", "episode"), bitwise=True)
    row_group_mode: str = opt("kind", "learner.window.group_stats: row grouping: kind (per object kind) or progress "
                              "(2 general groups: goals==0 vs goals>=1)", choices=("kind", "progress"), bitwise=True)
    w_near: float = opt(0.0, "goals=p2p: reward of each step that counts towards a goal (keypoints within 1.5 x the "
                        "tolerance; hold_steps of them reach it). Play2Perfect: 100, half a metre of its progress reward",
                        min=0.0, bitwise=True)
    reward: str = opt("levels", "levels: every step pays for how good its state is (w_reach, w_lift, w_goal, w_bonus, w_far, "
                      "w_act). changes: every step pays for what it changed, c_reach x metres the fingertips got closer to the "
                      "tool (summed over the five), c_lift x the share of the goal height gained, c_goal x metres the "
                      "keypoints got closer to the goal (moving back costs the same, holding still pays nothing). w_near and "
                      "w_vel_arm, w_vel_hand count in both", choices=("levels", "changes", "p2p"), bitwise=True)
    p2p_rew_scale: float = opt(0.3, "reward=p2p: Play2Perfect's own reward (progress beyond the best so far, 300 for lifting, "
                               "100 for each of the 10 steps that reach a goal) times this. 0.3 makes the last one our "
                               "w_near of 30", min=0.0, bitwise=True)
    p2p_progress: str = opt("record", "reward=p2p: record: fingertips and the farthest keypoint pay only for beating their best "
                            "distance so far (Play2Perfect). step: they pay each step's change of distance, so backing off costs "
                            "what coming back pays, and the observed records are last step's distances", choices=("record", "step"),
                            bitwise=True)
    w_rot: float = opt(0.0, "reward=levels: w_rot x (1 - tanh(sin(angle / 2) / sin(rot_scale / 2))), the angle between the tool's "
                       "and the goal's orientation (about 0.023 per degree near zero with rot_scale 45)", min=0.0, bitwise=True)
    rot_scale: float = opt(45.0, "w_rot's angle scale, deg", min=1.0, bitwise=True)
    near_rot: float = opt(0.0, "goals=p2p: if > 0, a term rotin = w_near x the step's change of g, g = 1 within p2p_rot_tol and "
                          "exp(-((angle - p2p_rot_tol) / near_rot)^2) beyond it while the farthest keypoint is in the zone, else 0; "
                          "deg. Closing the angle towards the limit pays up to w_near in all, holding still pays nothing",
                          min=0.0, bitwise=True)
    w_stall: float = opt(0.0, "reward=levels: penalty for barely moving/rotating the object after picking it up (up > 4 cm) "
                         "while NOT yet inside the goal (~near): -w_stall * exp(-(spd / stall_v)^2)", min=0.0, bitwise=True)
    stall_v: float = opt(0.03, "w_stall: object motion scale (m/s, combining |v| and 0.05*|omega|) below which hovering "
                         "outside the goal is penalized", min=1e-4, bitwise=True)
    reward_kp: str = opt("goal", "reward=levels: the keypoints of the goal, bonus and far terms. goal: the goal test's own. sphere6: "
                         "+-r on the tool's three axes, r half the handle's length; sphere12: those and the same at r / 2. "
                         "The goal test, the near payment and the observations keep the goal test's keypoints",
                         choices=("goal", "sphere6", "sphere12"), bitwise=True)
    near: str = opt("flat", "reward=levels: flat: each step that counts towards a goal pays w_near. curve: it pays w_near x "
                    "c(mean keypoint distance), and every step near_steps x w_near x the change of c, so that coming closer "
                    "pays, backing off costs as much and waiting pays nothing. c rises from 0 at near_from to 1 at near_full, "
                    "ln(near_from / d) / ln(near_from / near_full) to the power near_pow", choices=("flat", "curve"), bitwise=True)
    near_from: float = opt(0.05, "near=curve: m", bitwise=True)
    near_full: float = opt(0.005, "near=curve: m", bitwise=True)
    near_pow: float = opt(1.5, "near=curve: 1: the plain logarithm; above: flatter far away, steeper close", min=1.0, bitwise=True)
    near_steps: float = opt(10.0, "near=curve: the weight of the change, in steps", min=0.0, bitwise=True)
    c_reach: float = opt(50.0, "reward=changes: per metre and fingertip (Play2Perfect's 50)", min=0.0, bitwise=True)
    c_lift: float = opt(100.0, "reward=changes: for the whole way from the table up to the goal's height", min=0.0, bitwise=True)
    c_goal: float = opt(200.0, "reward=changes: per metre of mean keypoint distance (Play2Perfect's 200)", min=0.0, bitwise=True)
    w_act: float = opt(0.05, "penalty weight: mean squared action", bitwise=True)
    reach_hold: float = opt(1.0, "reward=levels: the reach term's weight once the tool is up at the goal's height, "
                            "blended by the lift share (1: reach pays all the time, as before; 0: it fades out as the tool "
                            "is lifted, so a held tool gives no pull of the fingertips towards its centre)", min=0.0, bitwise=True)
    w_grip: float = opt(0.0, "reward=levels: penalty weight on the finger servos' effort, the mean over finger actuators "
                        "of (kp (target - angle) / force limit)^2 (0: off)", min=0.0, bitwise=True)
    obj_condim: int = opt(3, "the tool geoms' contact dimension; 4 adds torsional friction (a soft fingertip's contact patch "
                          "resists the tool turning about the contact normal) to its contacts with hand and table", choices=(3, 4),
                          bitwise=True)
    obj_torsion: float = opt(0.005, "obj_condim=4: the tool geoms' torsional friction, m (about mu x 2/3 of a contact patch's "
                             "radius)", min=0.0, bitwise=True)
    finger_kp_scale: float = opt(1.0, "the finger servos' gains kp times this, their kv times its square root (the same "
                                 "damping ratio); force limits unchanged", min=0.0, bitwise=True)
    force_cap: float = opt(0.0, "> 0: while a finger's tip touches the tool, each of its servo targets stays close enough to "
                           "its joint's angle that the servo pushes at most this share of its force limit (kp |target - "
                           "angle| <= force_cap x limit); free fingers keep their full lead", min=0.0, bitwise=True)
    w_touch_force: float = opt(0.0, "reward=levels: penalty weight on how hard touching fingers push: the sum over the servos "
                               "of fingers whose tip touches the tool of max(kp |target - angle| / limit - touch_force_free, 0)^2",
                               min=0.0, bitwise=True)
    touch_force_free: float = opt(0.2, "w_touch_force: the share of each servo's force limit it may push with at no cost",
                                  min=0.0, bitwise=True)
    tip_pad: str = opt("", "soft fingertip pads on the five fingertip geoms only, 'SOLREF0,SOLIMP0,SOLIMP1,WIDTH,TORSION': "
                        "their solref time constant, solimp dmin, dmax and width (m), condim 4 with this torsional friction "
                        "(m), and solmix 100 so that their contacts take the pad's solref and solimp (empty: the hand's own "
                        "hard tips)", bitwise=True)
    w_slip: float = opt(0.0, "reward=levels: penalty weight on the tool sliding in the hand while lifted: the mean step "
                        "displacement (cm) of its four keypoints in the palm's frame (the previous step's position held "
                        "fixed)", min=0.0, bitwise=True)
    reach_to: str = opt("centre", "reward=levels: what the reach term measures the fingertips' and palm's distance to. "
                        "centre: the tool's body origin (the handle's centre). surface: the gap between each fingertip's "
                        "collision capsule (and the palm point) and the tool's surface (handle cuboid, cylinder or capsule, "
                        "head cuboid; pool objects), 0 touching, so pressing deeper earns nothing. kind: centre for tools "
                        "and surface for other kinds (G1). inset: surface shrunk inward by reach_inset (general across shapes)",
                        choices=("centre", "surface", "kind", "inset"), bitwise=True)
    reach_inset: float = opt(0.015, "reach_to=inset: inward shrink (m) of object half-extents/radius for surface_dist",
                             min=0.0, bitwise=True)
    reach_tip_r: float = opt(0.0125, "unused since 19 Dec (reach_to=surface now measures from the fingertips' collision "
                             "capsules); kept so that older runs' configs still load", min=0.0, bitwise=True)
    w_ftrack: float = opt(0.0, "reward=levels: target-force tracking (Closing the Reality Gap, arXiv 2601.02778): while the "
                          "tool is lifted, the mean over the servos of touching fingers of exp(-(|load| - ftrack_e)^2 / "
                          "(2 ftrack_sigma^2)), load = kp (target - angle) / force limit; 0 with no finger touching",
                          min=0.0, bitwise=True)
    ftrack_e: float = opt(0.1, "w_ftrack: the target load (share of the servo's force limit)", min=0.0, bitwise=True)
    ftrack_sigma: float = opt(0.1, "w_ftrack: the width (the paper's 0.10)", min=1e-4, bitwise=True)
    grip_ctrl: float = opt(0.0, "> 0: a low-level grip-force layer below the policy (after the slip-reflex controllers, "
                           "arXiv 2602.16127, 2606.11767): while a finger's tip touches the tool, its servo targets stay "
                           "close enough to the joint angles that the servo pushes at most cap x its force limit; cap is "
                           "this value, raised on slip: cap = min(1, grip_ctrl (1 + grip_ctrl_slip x slip)), slip the mean "
                           "motion of the tool's keypoints in the palm's frame over the last step (cm, tool lifted), and "
                           "decays back by grip_ctrl_decay per step", min=0.0, bitwise=True)
    grip_ctrl_slip: float = opt(4.0, "grip_ctrl: the cap's gain per cm of slip per step", min=0.0, bitwise=True)
    grip_ctrl_decay: float = opt(0.9, "grip_ctrl: share of the cap above its base kept per step", min=0.0, max=1.0,
                                 bitwise=True)
    w_vib: float = opt(0.0, "reward=levels: penalty weight on the tool vibrating: from the velocities of 12 points on it "
                       "(+-r and +-r/2 on its axes, r half the handle's length), their change per step dv; task.vib "
                       "picks the measure; charged as sqrt(1 + (x / vib_scale)^2) - 1 per step", min=0.0, bitwise=True)
    vib: str = opt("jerk", "w_vib's measure x. jerk: mean over the points of |dv(t) - dv(t-1)| (the change of the "
                   "acceleration; smooth turning or travel gives ~0). reversal: mean of sqrt(max(0, -dv(t).dv(t-1))) "
                   "(only an acceleration that flips direction from one step to the next, i.e. chatter)",
                   choices=("jerk", "reversal"), bitwise=True)
    vib_scale: float = opt(0.01, "w_vib: the measure's scale, m/s per step (quadratic below, linear above)", min=1e-6,
                           bitwise=True)
    vib_ramp: str = opt("", "w_vib brought in late, 'G0,G1', as grip_ramp", bitwise=True)
    grip_ramp: str = opt("", "w_grip brought in late, 'G0,G1': w_grip times clip((gema - G0) / (G1 - G0), 0, 1), gema the "
                         "batch's goals per finished episode (goals=p2p); empty: w_grip from the start", bitwise=True)
    grip_r0: float = opt(0.0, "> 0: the w_grip effort cost only for grip beyond grip_r0 times what the carry needs, and "
                         "only while the tool is up: its weight times clip(ln(F / (grip_r0 x need)), 0, 3) x a gate rising "
                         "from 1.5 to 2.5 cm of lift, without gradient (the gradient stays on the smooth effort); F the "
                         "hand-tool normal force, need = tool mass x |tool acceleration + gravity| / grip_mu, so 20 N on "
                         "500 g and 10 N on 250 g cost the same; 0: the flat effort cost", min=0.0, bitwise=True)
    grip_mu: float = opt(1.0, "grip_r0: the friction coefficient in the needed force (the fingertips' 1.0)", min=0.01,
                         bitwise=True)
    obs_effort: bool = opt(False, "obs_set=p2p: the policy also sees each finger servo's effort, kp (target - angle) / force "
                           "limit (the real hand can estimate it from motor current)", bitwise=True)
    obs_mass: bool = opt(False, "obs_set=p2p: the policy and the critic also see the tool's mass, as log(m / 100 g)", bitwise=True)
    w_band: float = opt(0.0, "reward=levels: a two-sided band on the hand-tool normal force while the tool is lifted: above "
                        "the band the mean effort of the touching fingers' servos is charged, below it paid, each scaled by "
                        "how far outside; the band is band_lo to band_hi times the force the carry needs, tool mass x "
                        "|tool acceleration + gravity| / band_mu (the upper edge at least band_floor N)", min=0.0, bitwise=True)
    band_lo: float = opt(1.5, "w_band: the band's lower edge over the needed force", min=0.0, bitwise=True)
    band_hi: float = opt(4.0, "w_band: the band's upper edge over the needed force", min=0.0, bitwise=True)
    band_floor: float = opt(2.0, "w_band: the upper edge at least this, N", min=0.0, bitwise=True)
    band_mu: float = opt(1.0, "w_band: the friction coefficient in the needed force", min=0.01, bitwise=True)
    finger_cap_deg: float = opt(0.0, "> 0: every finger servo target stays within this many degrees of its joint's "
                                "angle (a compliance cap: in steady contact a servo pushes at most kp x cap)", min=0.0,
                                bitwise=True)
    # contact switches (engine with forest_engine.hscale, DK_HSCALE=1, for adapt)
    adapt: int = opt(0, "adaptive steps: each substep also as this many shorter steps, kept where a contact starts "
                     "or ends inside the substep (0 or 1: off; needs DK_HSCALE=1)", min=0, bitwise=True)
    jump: int = opt(0, "switch-time term: order of the gap polynomial over the last substeps that dates each contact "
                    "switch; the gradient then also moves the switch (0: off; 1 linear; 2; 3 cubic)", min=0,
                    bitwise=True)
    jump_vmin: float = opt(0.02, "switch-time term: floor on the gap's rate of change, m/s (grazing contacts)",
                           bitwise=True)
    jump_match: float = opt(0.004, "switch-time term: a contact of the previous substep within this distance on the "
                            "same pair is the same contact, m", bitwise=True)
    jump_scale: float = opt(1.0, "switch-time term: weight of the term in the gradient", bitwise=True)
    jump_local: bool = opt(False, "switch-time term: date each switch from the gap's exact second-order Taylor at the "
                           "contact (first and second time derivatives through forward kinematics, along the motion "
                           "with the substep's velocity and acceleration) instead of the polynomial through past "
                           "substep starts (needs jump >= 1)", bitwise=True)
    jump_fine: int = opt(0, "switch-time term: date each switch by re-simulating the substep before it in this many "
                         "fine steps (the switch's time from the first fine step that has the new contact pattern, "
                         "its gradient from the gap model; 0: off; needs jump >= 1 and DK_HSCALE=1)", min=0,
                         bitwise=True)
    jump_onset: bool = opt(False, "switch-time term: only contacts that start (a release has no force jump, so no "
                           "correction)", bitwise=True)
    jump_exact: bool = opt(False, "switch-time term, the exact saltation form at contact onsets only: the force jump "
                           "is the force the contact has at gap zero (the detected force with its spring part removed: "
                           "times |g'| / (|g'| + k/b |r|), k and b from the pair's solref and solimp, r the detected "
                           "penetration), no correction at releases, and no floor on the gap rate beyond 1e-4 m/s "
                           "(the onset force goes to zero with the closing speed, so the product stays bounded)",
                           bitwise=True)
    jump_value: bool = opt(False, "switch-time term with a value: the contact acts from its dated start instead of "
                           "from the next substep start (its force times the missed time is added to the object's "
                           "velocity; ended contacts, unless jump_onset, have the extra time removed). Changes the "
                           "simulation: the outcome becomes continuous across the switch, and the gradient of the "
                           "dated time comes from autodiff (event-time correction as in DiffTaichi's time-of-impact "
                           "fix)", bitwise=True)
    split: int = opt(0, "event-split substeps: a substep in which a contact of the object starts or ends is redone "
                     "as two steps that meet at the switch (the earliest one of the world), dated by the gap line "
                     "between the substep's ends and refined by split - 1 regula-falsi re-simulations; the split time "
                     "is differentiable (the engine call's step length gets a derivative). 0: off (needs DK_HSCALE=1)",
                     min=0, bitwise=True)
    obj_solimp: str = opt("", "solimp of every contact of the object (the object geom gets priority 1), e.g. "
                          "'0,0.95,0.001,0.5,2' (commas or spaces): d0 = 0 removes the force jump at contact onset "
                          "(empty: the model's)",
                          bitwise=True)
    obj_solmix: float = opt(0.0, "with obj_solimp / obj_solref: give the object geoms this solmix instead of priority 1, "
                            "so that their solref/solimp win the object's contacts (by weight solmix : 1) while condim and "
                            "friction stay MuJoCo's equal-priority rule (the larger: the fingertips keep their 1.0); 0: priority 1, "
                            "which also hands the object's friction (0.5) to every contact", min=0.0, bitwise=True)
    obj_solref: str = opt("", "solref of every contact of the object (with priority 1, like obj_solimp), e.g. "
                          "'0.0134,1': time constant (s, at least 2 physics substeps) and damping ratio (empty: the "
                          "model's, 0.02 and 1)", bitwise=True)
    hand_pad: float = opt(0.0, "Sharpa: the hand's contacts with the object and the table by its enclosing shapes this much "
                          "(m) larger all round (<body>_w; the self pairs keep the unpadded ones), so that a contact's give "
                          "under load stays outside the visible meshes (needs hand_shapes=enclose)", min=0, bitwise=True)
    hand_margin: float = opt(0.0, "Sharpa: contact margin (m) of the hand's contacts with the object and the table: the push "
                             "starts this far before touch, so a contact's give under load stays in the gap (0: none; needs "
                             "NablaEngine m15 with feat/margin-planebox; 18 Dec: there it disagrees with MuJoCo C by up to 49 mm after one "
                             "step on this scene, and 1-2 mm trained worse: not used)", min=0, bitwise=True)
    hand_solimp: str = opt("", "Sharpa: solimp of every contact of the hand with the object and the table (its geoms get "
                          "priority 2, over the object's 1), e.g. '0.95,0.999,0.001'; steady penetration under a load goes "
                          "as (1 - dmax) / dmax (empty: the model's, 0.9 0.95 0.001)", bitwise=True)
    hand_solref: str = opt("", "Sharpa: solref of every contact of the hand (with hand_solimp's priority) (empty: the model's)",
                          bitwise=True)
    self_solimp: str = opt("", "self_pairs: the pairs' solimp (empty: 0.5 0.99 0.0001)", bitwise=True)
    memory: int = opt(0, "> 0: an LSTM of this many units in front of the actor's MLP (Play2Perfect: 1024); needs the "
                         "learner copy with bptt/nablapo_patches/memory.patch", min=0, bitwise=True)
    obs_barrier: bool = opt(False, "compute the policy's and critic's observation pieces (and the poses they share) once "
                                    "before joining them (jax.lax.optimization_barrier): XLA otherwise fuses the join "
                                    "with everything before it and recomputes shared terms per entry (speed only)")
    obs_objvel: bool = opt(False, "obs_set=p2p: the object's linear and angular velocity at the end of the observation "
                                  "(actor and critic)", bitwise=True)
    delay_act: int = opt(0, "the simulator gets the policy's action 0 to this many control steps late, drawn anew for every "
                            "world and step (Play2Perfect: 2, i.e. action_delay_max = 3 queue entries)", min=0, bitwise=True)
    delay_obs: int = opt(0, "the policy's whole observation is 0 to this many control steps old, drawn the same way "
                            "(Play2Perfect: 2). The critic and the reward always have the true state", min=0, bitwise=True)
    delay_obj: int = opt(0, "the object pose in the policy's observation is 0 to this many control steps old, on top of "
                            "delay_obs (Play2Perfect: 9)", min=0, bitwise=True)
    noise_obj_pos: float = opt(0.0, "the object position in the policy's observation: normal noise of this standard "
                                    "deviation per axis, m, new at every step (Play2Perfect: 0.01)", min=0.0, bitwise=True)
    push_force: float = opt(0.0, "pushes on a lifted tool while a fingertip touches it (Play2Perfect's force DR, which also "
                                 "pushes a dropped tool): in a step where a push fires, a force "
                                 "drawn per axis as normal x this x the tool's mass (N per kg) acts on its centre of mass "
                                 "for the whole control step. Play2Perfect: 20 for 1/60 s, i.e. 16.7 at our 20 ms for the "
                                 "same impulse. Needs task.objects=p2p and goals=p2p", min=0.0, bitwise=True)
    push_torque: float = opt(0.0, "pushes on a lifted tool: torque drawn as push_force's, N m per kg (Play2Perfect: 2, i.e. "
                                  "1.67 at 20 ms)", min=0.0, bitwise=True)
    push_p_lo: float = opt(0.0012, "pushes: each world's chance of a push per control step is log-uniform between push_p_lo "
                                   "and push_p_hi, drawn at reset; force and torque fire independently (Play2Perfect: "
                                   "0.001 to 0.1 per 1/60 s step, i.e. 0.0012 to 0.12 per 20 ms)", min=1e-6, bitwise=True)
    push_p_hi: float = opt(0.12, "pushes: see push_p_lo", min=1e-6, bitwise=True)
    push_decay: float = opt(0.0, "> 0: a push lasts, fading to this share every 80 ms, until the next one replaces it (OpenAI's "
                                 "cube, arXiv 1808.00177: 0.99, with push_force 1, no torque and a chance of 0.001 to 0.1 per "
                                 "80 ms, i.e. 0.00025 to 0.025 per 20 ms); 0: a push lasts one control step (Play2Perfect)",
                            min=0.0, max=1.0, bitwise=True)
    noise_obj_rot: float = opt(0.0, "the object rotation in the policy's observation: turned about a random axis by an angle "
                                    "uniform within +- this, degrees, new at every step (Play2Perfect: 5)", min=0.0, bitwise=True)
    act_hist: int = opt(0, "> 0: the actor's input also holds its last this many actions as sent, newest first, before "
                           "any delay (task.delay_act); the critic gets the same. Zero at an episode's start", min=0,
                        bitwise=True)
    obs_lag: str = opt("none", "the delays the policy is under, as inputs (actor and critic alike), each over its maximum: "
                               "all: the action's delay, the observation's and the object pose's age (observation plus "
                               "object delay); pose: the pose's age only (what a real robot knows from timestamps); "
                               "none. Needs the task.delay_* settings", choices=("none", "all", "pose"), bitwise=True)
    calls: bool = opt(False, "one engine call per substep (as adapt and jump do), for their overhead", bitwise=True)


def lstm_obs(o, units):
    """The observation layout of a recurrent actor: the memory [h, c] takes the goal's place."""
    mem = (Segment("memory", 2 * units, 1.0, 0.0, "the LSTM's hidden and cell state"),)
    return ObsLayout(o.history, o.history_len, mem, 0, o.critic, actor_norm=o.actor_norm, current=o.current)


class HandEnv(BenchEnv):
    """The bench environment wrapper with the world-model hooks of this task: the model state is [qpos, qvel], its
    action input the servo targets the step applies (scaled to [-1, 1]); the counters in aux are recomputed from the
    predicted state, the fingertip contact flags are not predicted (kept); nothing ends an imagined episode."""

    wm_ctx_dim = 8

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.priv_dim = {"none": 0, "objvel": 6, "p2p": 22}[cfg.critic_extra]
        if self.priv_dim:
            # nablapo's trainer copies the critic's normaliser into the mlp actor ("the mlp actor reads the critic
            # normaliser's statistics"), so a critic input wider than the actor's failed there (job 4197271); the
            # learner copy NablaPO-crit gives the actor the first part of it (the critic's own segment comes last)
            from nablapo.core import trainer as _tr
            if not getattr(_tr, "CRITIC_WIDER_OK", False):
                raise NotImplementedError(f"task.critic_extra={cfg.critic_extra}: needs the learner copy NablaPO-crit "
                                          "(NABLAPO_SRC), whose actor takes the first part of the critic normaliser")
            assert not cfg.memory, "task.critic_extra: not with task.memory"
            assert cfg.robot != "g1", "task.critic_extra: not with task.robot=g1"
        self.mem_dim = 2 * cfg.memory
        if cfg.memory:
            self.obs = lstm_obs(self.obs, cfg.memory)
        self.late = any((cfg.delay_act, cfg.delay_obs, cfg.delay_obj, cfg.noise_obj_pos, cfg.noise_obj_rot))
        assert not self.late or cfg.goals == "p2p", "task.delay_*, noise_obj_*: need task.goals=p2p (the world's seed)"
        # task.act_hist, obs_lag: inputs appended to the one observation segment that actor and critic share (the mlp
        # actor reads the critic normaliser's statistics, so both keep one layout)
        self.n_lag = {"none": 0, "all": 3, "pose": 1}[cfg.obs_lag]
        self.extra_dim = cfg.act_hist * self.action_dim + self.n_lag
        assert not self.n_lag or self.late, "task.obs_lag: needs task.delay_*"
        if self.extra_dim:
            assert not cfg.memory, "task.act_hist, obs_lag: not with task.memory"
            o = self.obs
            assert o.history_len == 1 and not o.goal and not o.current and len(o.history) == 1 and o.critic == o.history, (
                "task.act_hist, obs_lag: written for the bench layout of one shared observation segment", o)
            seg = (Segment("obs", self.obs_dim + self.extra_dim, 1.0, 0.0,
                           "the task's observation, then the last actions (act_hist) and the delays (obs_lag)"),)
            self.obs = ObsLayout(seg, 1, (), 0, seg, actor_norm=self.obs.actor_norm)
            self.obs_dim = self.obs_dim + self.extra_dim
        if self.priv_dim:                              # the critic's own inputs, after the shared ones
            o = self.obs
            extra = (Segment("privileged", self.priv_dim, 1.0, 0.0, f"task.critic_extra={cfg.critic_extra} (critic only)"),)
            self.obs = ObsLayout(o.history, o.history_len, o.goal, o.decoder_tail, o.critic + extra,
                                 actor_norm=o.actor_norm, current=o.current)

    # ---- task.memory: the actor's LSTM state travels with the environment's state (aux["mem"], zero at an episode's
    # start), so windows, replay and evaluators carry it like any other state; the policy's action is [command, new
    # memory] and the simulator sees the command only
    def batch_reset(self, key, n):
        s = super().batch_reset(key, n)
        if self.late:
            s = self._late_reset(s)
        if self.cfg.act_hist:
            s = self._with_aux(s, {"ah": jnp.zeros((n, self.cfg.act_hist, self.action_dim))})
        return self._with_mem(s, jnp.zeros((n, self.mem_dim))) if self.mem_dim else s

    def _with_mem(self, s, mem):
        return self._with_aux(s, {"mem": mem})

    def _with_aux(self, s, new):
        ts = s.ts._replace(aux={**s.ts.aux, **new})
        return s._replace(ts=self.task._attach(ts, s.ts) if getattr(s.ts, "_frames", None) is not None else ts)

    # ---- task.delay_*, noise_obj_*: Play2Perfect's queues (upstream obs_utils._sample_delay, action_utils): the last
    # object poses (lq_pose), noisy observations (lq_obs) and actions (lq_act), newest first, travel in aux; lq_n counts the
    # episode's steps. Lags and noise follow from the world's seed and lq_n, so a stored state always shows the same.
    LATE = ("lq_pose", "lq_obs", "lq_act", "lq_n")

    def _late_draws(self, aux):
        """This step's lags (B,) of the action, the observation and the object pose, position noise (B, 3), rotation
        noise as a quaternion (B, 4)."""
        import jax
        c, f32 = self.cfg, jnp.float32

        def draw(seed, k):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(29), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
            k = jax.random.split(key, 6)
            lag = [jax.random.randint(k[i], (), 0, m + 1) for i, m in enumerate((c.delay_act, c.delay_obs, c.delay_obj))]
            ax = jax.random.normal(k[4], (3,), f32)
            half = 0.5 * np.pi / 180.0 * c.noise_obj_rot * jax.random.uniform(k[5], (), f32, -1.0, 1.0)
            q = jnp.concatenate([jnp.cos(half)[None], jnp.sin(half) * ax / jnp.sqrt(jnp.sum(ax * ax) + 1e-12)])
            return (*lag, c.noise_obj_pos * jax.random.normal(k[3], (3,), f32), q)
        return jax.vmap(draw)(aux["gseed"], aux["lq_n"])

    def _late_obs(self, ts, pose_q, draws):
        """The observation of state ts with a pose of the queue pose_q (B, K, 7), late and noisy."""
        c = self.cfg
        if not (c.delay_obj or c.noise_obj_pos or c.noise_obj_rot):
            return self.task.obs(ts)
        from .env import quat_mul
        _, _, lag, dp, dq = draws
        p = pose_q[jnp.arange(lag.shape[0]), lag]
        quat = quat_mul(dq, p[:, 3:] / jnp.linalg.norm(p[:, 3:], axis=-1, keepdims=True))
        if c.quat_sign == "positive":
            quat = quat * jnp.where(quat[:, :1] < 0, -1.0, 1.0)
        return self.task.obs_seen(ts, jnp.concatenate([p[:, :3] + dp, quat], -1))

    def _pose(self, ts):
        a = self.task.spec.consts(self.task)["L"]["obj_q"]
        return ts.qpos[:, a:a + 7]

    def _late_reset(self, s):
        c, B = self.cfg, s.ts.qpos.shape[0]
        n = jnp.zeros((B,), jnp.float32)
        pq = jnp.repeat(self._pose(s.ts)[:, None], c.delay_obj + 1, 1)
        o = self._late_obs(s.ts, pq, self._late_draws({**s.ts.aux, "lq_n": n}))
        return self._with_aux(s, {"lq_pose": pq, "lq_obs": jnp.repeat(o[:, None], c.delay_obs + 1, 1),
                                  "lq_act": jnp.zeros((B, c.delay_act + 1, self.action_dim)), "lq_n": n})

    def _late_act(self, aux, action):
        """(the action the simulator gets, the new queue); at an episode's first step the queue holds that action."""
        a = action[..., :self.action_dim]
        q = jnp.concatenate([a[:, None], aux["lq_act"][:, :-1]], 1)
        q = jnp.where((aux["lq_n"] == 0)[:, None, None], a[:, None], q)
        return q[jnp.arange(a.shape[0]), self._late_draws(aux)[0]], q

    def _late_step(self, s, aux, aq):
        n = aux["lq_n"] + 1.0
        pq = jnp.concatenate([self._pose(s.ts)[:, None], aux["lq_pose"][:, :-1]], 1)
        o = self._late_obs(s.ts, pq, self._late_draws({**s.ts.aux, "lq_n": n}))
        return self._with_aux(s, {"lq_pose": pq, "lq_obs": jnp.concatenate([o[:, None], aux["lq_obs"][:, :-1]], 1),
                                  "lq_act": aq, "lq_n": n})

    def _extra(self, state):
        """(B, extra_dim): the last actions (task.act_hist) and the delays now (task.obs_lag), each over its maximum."""
        aux, c, parts = state.ts.aux, self.cfg, []
        if c.act_hist:
            parts.append(aux["ah"].reshape(aux["ah"].shape[0], -1))
        if self.n_lag:
            import jax
            dr = self._late_draws(aux)
            lag_a, lag_o = dr[0], dr[1]
            lag_p = lag_o + self._late_draws({**aux, "lq_n": jnp.maximum(aux["lq_n"] - lag_o, 0.0)})[2]   # when that observation was made
            f = lambda x, m: jax.lax.stop_gradient(x.astype(jnp.float32) / max(m, 1))[:, None]
            age = f(lag_p, c.delay_obs + c.delay_obj)
            parts += [age] if self.n_lag == 1 else [f(lag_a, c.delay_act), f(lag_o, c.delay_obs), age]
        return jnp.concatenate(parts, -1)

    def policy_obs(self, state, key=None):
        if self.late:
            aux = state.ts.aux
            o = aux["lq_obs"][jnp.arange(aux["lq_n"].shape[0]), self._late_draws(aux)[1]]
            g = jnp.zeros((o.shape[0], 0), o.dtype)
        else:
            o, g = super().policy_obs(state, key)
        if self.extra_dim:
            o = jnp.concatenate([o, self._extra(state)], -1)
        return (o, state.ts.aux["mem"]) if self.mem_dim else (o, g)

    def applied(self, action):
        return super().applied(action[..., :self.action_dim])

    def batch_step(self, state, action):
        if self.cfg.act_hist:                          # the action as sent joins the history, newest first
            a = self.applied(action)
            ah = jnp.concatenate([a[:, None], state.ts.aux["ah"][:, :-1]], 1)
            bare = state._replace(ts=state.ts._replace(aux={k: v for k, v in state.ts.aux.items() if k != "ah"}))
            return self._with_aux(self._batch_step(bare, action), {"ah": ah})
        return self._batch_step(state, action)

    def _batch_step(self, state, action):
        if not self.mem_dim and not self.late:
            return super().batch_step(state, action)
        aux, own = state.ts.aux, ("mem",) + self.LATE
        bare = state._replace(ts=state.ts._replace(aux={k: v for k, v in aux.items() if k not in own}))
        if self.late:
            act, aq = self._late_act(aux, action)
            s = self._late_step(super().batch_step(bare, act), aux, aq)
        else:
            s = super().batch_step(bare, action)
        return self._with_mem(s, action[..., self.action_dim:]) if self.mem_dim else s

    def compact(self, state):
        row = super().compact(state)
        if self.mem_dim:                               # half precision in the replay
            row = {**row, "aux": {**row["aux"], "mem": row["aux"]["mem"].astype(jnp.bfloat16)}}
        if self.late:
            row = {**row, "aux": {**row["aux"], **{k: row["aux"][k].astype(jnp.float16) for k in self.LATE[:3]}}}
        return row

    def restore(self, row):
        s = super().restore(row)
        if self.late:
            s = self._with_aux(s, {k: s.ts.aux[k].astype(jnp.float32) for k in self.LATE[:3]})
        return self._with_mem(s, s.ts.aux["mem"].astype(jnp.float32)) if self.mem_dim else s

    def critic_obs(self, state):
        import jax.numpy as jnp
        o = self.task.obs(state.ts)
        if self.extra_dim:
            o = jnp.concatenate([o, self._extra(state)], -1)
        if self.cfg.critic_extra == "none":
            return o
        ov, v = self.task.spec.consts(self.task)["L"]["obj_v"], state.ts.qvel
        objv = [v[:, ov:ov + 3], 0.1 * v[:, ov + 3:ov + 6]]
        if self.cfg.critic_extra == "objvel":
            return jnp.concatenate([o, *objv], -1)
        priv = jnp.concatenate([*self._palm_vel(state.ts), *objv, *self._p2p_priv(state.ts)], -1)
        if self.cfg.critic_priv_sg:
            import jax
            priv = jax.lax.stop_gradient(priv)
        return jnp.concatenate([o, priv], -1)

    def _palm_vel(self, ts):
        """The palm site's linear (m/s) and angular (rad/s) velocity: forward kinematics differentiated (forward mode)
        along the robot's joint velocities."""
        import jax
        tk = self.task
        L = tk.spec.consts(tk)["L"]
        hq, hv, site = jnp.asarray(L["hand_q"]), jnp.asarray(L["hand_v"]), L["palm_site"]

        def pose(qh):
            F = tk.frames(ts._replace(qpos=ts.qpos.at[:, hq].set(qh)))
            return F.site_xpos(site), F.site_xmat(site)
        (_, R), (v, dR) = jax.jvp(pose, (ts.qpos[:, hq],), (ts.qvel[:, hv],))
        W = jnp.einsum("bij,bkj->bik", dR, R)                 # dR R^T: the angular velocity's cross-product matrix
        return [v, jnp.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], -1)]

    def _p2p_priv(self, ts):
        """Play2Perfect's other privileged critic inputs: the largest keypoint distance to the goal (m), each fingertip's
        distance to the object's centre (m; theirs keep the episode's closest), the lifted latch, the episode's progress,
        the time since the last goal over its 10 s and the goals so far over 50."""
        tk, sp, cfg = self.task, self.task.spec, self.cfg
        F = tk.frames(ts)
        _, dmax, _, _ = sp.errors(tk, ts, F)
        op = sp.obj_pose(tk, F)[0]
        from .env import norm
        tip = norm(sp.tips(tk, F) - op[:, None, :])
        up = ts.aux["lifted"] if "lifted" in ts.aux else jnp.zeros_like(dmax)
        prog = ts.t.astype(jnp.float32) / self.time_limit * jnp.ones_like(dmax)
        if cfg.goals == "p2p":
            since = ts.aux["since"] / round(10.0 / cfg.control_dt)
            goals = ts.aux["goals"] / 50.0
        else:
            since = goals = jnp.zeros_like(dmax)
        return [dmax[:, None], tip] + [x[:, None] for x in (up, prog, since, goals)]

    def reward(self, prev, state, action):
        if not (self.cfg.log_terms or self.cfg.log_cur):
            return super().reward(prev, state, action)
        import jax
        r, terms = self.task.reward(state.ts, self.applied(action), prev.ts)
        mr = self.max_reward or 1.0                    # the log divides every term by it
        info = {"reward": r, **({k: jax.lax.stop_gradient(v) for k, v in terms.items()} if self.cfg.log_terms else {})}
        a, c = state.ts.aux, self.cfg
        if "gema" in a:
            g = jax.lax.stop_gradient(a["gema"])
            info["gema"] = g * mr
            if c.w_grip > 0:
                w = c.w_grip
                if c.grip_ramp:
                    g0, g1 = (float(x) for x in c.grip_ramp.split(","))
                    w = w * jnp.clip((g - g0) / (g1 - g0), 0.0, 1.0)
                info["grip_w"] = w * jnp.ones_like(g) * mr
        if "tol" in a:                                 # the batch's goal tolerance (m; the curriculum's, -1 until known)
            t = jax.lax.stop_gradient(a["tol"])
            known = t > 0
            if c.cur_mode == "batch":
                tb = jnp.where(jnp.any(known), jnp.min(jnp.where(known, t, 1.0)), -1.0)
                info["p2p_tol"] = tb * jnp.ones_like(t) * mr
            else:
                info["p2p_tol"] = jnp.where(known, t, -1.0) * mr
        return r, info

    def wm_ctx(self, state):
        """The cube's horizontal position and the first two columns of its rotation, in the world frame. The
        library's model takes a free root's height and yaw-free orientation only (right for a robot whose joints are
        relative to its root); here the hand's base joints are in the world frame, so the model also needs where the
        cube is and which way it faces."""
        import jax.numpy as jnp
        from nablapo.wm.models import quat_to_mat
        a = self.task.spec.consts(self.task)["L"]["obj_q"]
        q = state.ts.qpos
        R = quat_to_mat(q[:, a + 3:a + 7])
        return jnp.concatenate([q[:, a:a + 2], R[:, :, :2].reshape(-1, 6)], -1)

    def _aux_keys(self):
        if self._wm_aux is None:
            self._wm_aux = ([], False, {})
        return self._wm_aux

    def _targets(self, state, action):
        return self.task.targets(state.ts, self.applied(action))

    def truncated(self, state):
        """goals=p2p: also 10 s after the last goal reached (Play2Perfect zeroes its episode counter on each goal)."""
        out = state.ts.t >= self.time_limit
        if self.cfg.goals == "p2p":
            out = out | (state.ts.aux["since"] >= round(10.0 / self.cfg.control_dt))
        return out

    def wm_action(self, state, action):
        import jax.numpy as jnp
        lo, hi = jnp.asarray(self.task.ctrl_lo), jnp.asarray(self.task.ctrl_hi)
        return (self._targets(state, action) - 0.5 * (lo + hi)) / (0.5 * (hi - lo))

    def wm_next(self, state, x, action=None):
        assert not self.extra_dim and not self.mem_dim and not self.late, (
            "world-model imagination does not carry task.act_hist, obs_lag, memory, or delay_*")
        from nablaengine.envs.env import TaskState
        ts, tk = state.ts, self.task
        nq, nv = ts.qpos.shape[1], ts.qvel.shape[1]
        ts2 = TaskState(x[:, :nq], x[:, nq:nq + nv], ts.warm, ts.t + 1, ts.aux)
        aux = tk.spec.after(tk, ts2, self._targets(state, action), ts.aux["tipc"])
        return state._replace(ts=ts2._replace(aux=aux))

    def survival(self, state, tau=(0.02, 0.04)):
        import jax.numpy as jnp
        return jnp.ones(state.ts.qpos.shape[0])

    @property
    def row_groups(self):
        """learner.window.group_stats: row groups for independent gradient-clip median and step size (kind: per object
        kind; progress: 2 general groups goals==0 vs goals>=1)."""
        if self.cfg.row_group_mode == "progress":
            return 2 if self.cfg.goals == "p2p" else 0
        pool = getattr(self.task.spec, "pool", None)
        return int(np.max(pool["kind"])) + 1 if isinstance(pool, dict) and "kind" in pool else 0

    def row_group(self, state):
        """One world's row group (learner.window.group_stats, called per world under vmap)."""
        import jax
        import jax.numpy as jnp
        if self.cfg.row_group_mode == "progress":
            return (jax.lax.stop_gradient(state.ts.aux["goals"]) >= 1.0).astype(jnp.int32)
        kind = jnp.asarray(np.asarray(self.task.spec.pool["kind"], np.int32))
        return kind[jax.lax.stop_gradient(state.ts.aux["oid"]).astype(jnp.int32)]

    def contact_cut(self, state, nxt):
        """learner.window.contact_cut (the learner copy NablaPO-asm, from the assembly branch): a fingertip made or broke
        contact with the object in this step (aux tipc, 0/1 per fingertip). An AHAC-style cut point."""
        import jax.numpy as jnp
        return jnp.any(jnp.abs(nxt.ts.aux["tipc"] - state.ts.aux["tipc"]) > 0.5, -1)


class HandplayTask(BenchTask):
    name = "handplay"
    Config = HandplayConfig
    actor_family = property(lambda self: "lstm" if self.cfg.memory else "mlp")
    reward_terms = (Term("reach"), Term("lift"), Term("goal"), Term("bonus"), Term("act"))
    termination_terms = (Term("terminated", help="the cube left the workspace"),)
    dr_terms = ()
    _task = None

    def _make_spec(self, c):
        return spec_class(c)(c)

    def make_task(self):
        if self._task is None:
            from .env import HandTask
            c = self.cfg
            self._task = HandTask(self._make_spec(c), integrator=c.integrator or None, refine=c.refine or None,
                                  iterations=c.iterations or None)
        return self._task

    def build(self, ctx):
        if self.cfg.value_grad != 1.0:
            install_value_grad(float(self.cfg.value_grad))
        task = self.make_task()
        env = HandEnv(task, self.cfg)
        info = task.info if isinstance(task.info, dict) else {}
        rec = {"physics": {"backend": "engine", "engine": str(info.get("engine")), "version": str(info.get("version"))},
               "env": "handplay-cube", "obs_dim": task.obs_dim, "action_dim": task.nu,
               "iterations": task.iterations, "pairs": int(task.model.npair)}
        pol = None
        if self.cfg.remat_names:
            import jax
            from nablaengine.jax_ffi import REMAT_NAMES
            pol = jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES)
        return Built(env=env, space=SamplerSpace("env", 0), record=rec, batch_sizes=tuple(ctx["batch_sizes"]),
                     remat_policy=pol)

    def library(self):
        return None

    def make_env(self, lib=None, eval_mode=False):
        if eval_mode and self.cfg.play_timestep > 0:      # task.play_timestep: the playing environment's own step
            from .env import HandTask
            c = dataclasses.replace(self.cfg, timestep=self.cfg.play_timestep)
            return HandEnv(HandTask(self._make_spec(c), integrator=c.integrator or None, refine=c.refine or None,
                                    iterations=c.iterations or None), c)
        return HandEnv(self.make_task(), self.cfg)

    def evaluator(self, protocol, ctx):
        # inside training: the training env (the engine holds one model per process, its timestep compiled in)
        env = ctx.get("env") or self.make_env(eval_mode=True)
        if str(protocol.get("scenario", "")).startswith("p2p_chain"):
            return ChainEvaluator(self, env, protocol, ctx["actor_spec"])
        if protocol.get("physics", "engine") == "mujoco":
            assert not self.cfg.memory and not env.late and not env.extra_dim, (
                "the MuJoCo evaluator carries neither the LSTM's memory, delays nor task.act_hist / obs_lag")
            return MujocoEvaluator(self, env, protocol, ctx["actor_spec"])
        return EngineEvaluator(self, env, protocol, ctx["actor_spec"])


def spec_class(cfg):
    """The task's Spec: HandPlay (task.arm and one hand), G1Throw (task.robot=g1 with ball goals), or G1Play (task.robot=g1)."""
    if cfg.robot == "g1":
        from .env import BALL_GOALS
        if cfg.goals in BALL_GOALS:
            from .g1_throw import G1Throw
            return G1Throw
        from .g1_play import G1Play
        return G1Play
    from .env import HandPlay
    return HandPlay


def install_value_grad(w):
    """Scale the gradient that the trainer's window takes through the critic by w (task.value_grad). The trainer
    builds its window with nablapo.core.trainer.make_window; the critic it is handed is wrapped so that its output
    keeps its value and passes w times its gradient."""
    import jax
    from nablapo.core import trainer
    orig = getattr(trainer.make_window, "_orig", trainer.make_window)

    def make_window(env, cfg, gamma, actor_fns, critic_apply, *args, **kw):
        def scaled(critic, x):
            v = critic_apply(critic, x)
            return w * v + (1.0 - w) * jax.lax.stop_gradient(v)
        print(f"handplay: critic gradient in the actor's window scaled by {w}", flush=True)
        return orig(env, cfg, gamma, actor_fns, scaled, *args, **kw)
    make_window._orig = orig
    trainer.make_window = make_window


def _actor(actor_spec, protocol):
    from nablapo.nets import actor as actor_net
    return actor_net.make(dataclasses.replace(actor_spec, precision=protocol.get("precision", actor_spec.precision)))[0]


def summary(m, pool=None):
    """Episode records (dict of (n,) arrays) to the result row (pool: the spec's pool consts, for success per object
    type and per distribution in place of per object)."""
    n = len(m["succ"])
    lifted = m["lifted"] > 0
    f = lambda x: float(np.mean(x))
    return {"success": f(m["succ"]), "lifted": f(lifted), "held_at_end": f(m["z_end"] > m["z_lift"]),
            "dropped": f(lifted & (m["z_end"] <= m["z_lift"])), "kp_err_cm": 100 * f(m["kp_end"]),
            "pos_err_cm": 100 * f(m["pos_end"]), "rot_err_deg": float(np.degrees(np.mean(m["rot_end"]))),
            "rot_err_deg_lifted": float(np.degrees(np.mean(m["rot_end"][lifted]))) if lifted.any() else None,
            "regrasps": f(m["regrasp"]), "tips_on_cube": f(m["tips_mean"]), "return": f(m["ret"]),
            "return_std": float(np.std(m["ret"])), "alive_frac": f(m["alive"]), "episodes": n,
            # several sizes: success per size, in the order of task.sizes
            **({f"success_obj{k}": f(m["succ"][m["oid"] == k]) for k in np.unique(m["oid"]).astype(int)}
               if "oid" in m and pool is None else {}),
            **(_pool_rows(m, pool) if pool is not None else {}),
            "kp_err_cm_median": 100 * float(np.median(m["kp_end"])),
            **(_socket_rows(m) if "stage" in m else {}),
            **({"catches": f(m["ball_goals"]), "table_drop": f(m["dropped_table"]),
                "max_apex_cm": 100.0 * f(m["best_apex"]), "wall_hits": f(m["wall_hits"])}
               if "ball_goals" in m else {})}


def _socket_rows(m):
    """goals=socket: the first stage done (above_socket), the peg off the table at the end (below its rest height by
    over 2 cm: the mean errors then grow with the fall), and jammed (first stage done, not inserted, the peg's centre
    over 5 mm above the seat at the end)."""
    up = m["z_end"] - (m["z_lift"] - 0.03)
    jam = (m["stage"] > 0.5) & (m["succ"] < 0.5) & (up > 0.005)
    return {"above_socket": float(np.mean(m["stage"])), "off_table": float(np.mean(up < -0.02)),
            "jammed": float(np.mean(jam))}


def _pool_rows(m, pool):
    """Success and lift per Play2Perfect object type and distribution (pool objects of the episodes' oid)."""
    from handplay import p2p_objects
    oid = m["oid"].astype(int)
    typ, dist, cyl = pool["P"]["type"][oid], pool["P"]["dist"][oid], pool["P"]["cyl"][oid]
    out = {}
    for k, t in enumerate(p2p_objects.TYPES):
        if (typ == k).any():
            out[f"success_{t}"] = float(np.mean(m["succ"][typ == k]))
            out[f"lifted_{t}"] = float(np.mean(m["lifted"][typ == k] > 0))
    for d in np.unique(dist):
        out[f"success_dist{int(d)}"] = float(np.mean(m["succ"][dist == d]))
    out["success_cyl_handle"] = float(np.mean(m["succ"][cyl])) if cyl.any() else None
    out["success_box_handle"] = float(np.mean(m["succ"][~cyl])) if (~cyl).any() else None
    out["objects_seen"] = int(len(np.unique(oid)))
    return out


FORCE_BIN, FORCE_NBIN = 0.25, 1200                 # the evaluators' contact-force histogram: 0.25 N bins up to 300 N


def _hand_tool_pairs(tk, roots=None):
    """(npair + 1,) 1 for the contact pairs between the object and the hand (delegates to geom.hand_obj_pairs)."""
    from . import geom
    return geom.hand_obj_pairs(tk, roots)


class _ForceTap:
    """While tracing an evaluator's step: the summed normal force (N) of the hand-object contacts at the step's last
    physics substep, read off the contact table the step hands to tip_contacts (as tools/dropwhy.py does)."""

    def __init__(self, tk):
        self.tk, self.HP, self.box = tk, _hand_tool_pairs(tk), {}

    def __enter__(self):
        if self.HP is not None:
            self.orig = self.tk.tip_contacts

            def tap(con):
                self.box["con"] = con
                return self.orig(con)
            self.tk.tip_contacts = tap
        return self

    def __exit__(self, *exc):
        if self.HP is not None:
            self.tk.tip_contacts = self.orig

    def side_forces(self, HS):
        """(B, k) the summed normal force (N) on the object of each of the k hands whose pairs HS (k, npair + 1) marks,
        at the step's last substep."""
        import jax.numpy as jnp
        con = self.box["con"]
        pair = jnp.where(con["pair"] >= 0, con["pair"], HS.shape[1] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        return jnp.einsum("bc,kbc->bk", fn, HS[:, pair])

    def add(self, hist, live):
        """hist (FORCE_NBIN,) plus one count per live world whose hand touches the object, at its force's bin."""
        import jax.numpy as jnp
        if self.HP is None:
            return hist
        con = self.box["con"]
        HP = jnp.asarray(self.HP)
        pair = jnp.where(con["pair"] >= 0, con["pair"], HP.shape[0] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        hfn = jnp.sum(fn * HP[pair], -1)
        idx = jnp.clip((hfn / FORCE_BIN).astype(jnp.int32), 0, FORCE_NBIN - 1)
        return hist.at[idx].add((live & (hfn > 0)).astype(jnp.float32))


def force_percentiles(hist):
    """p5, p50 and p95 (N, bin centres) of the hand-object normal force over touching steps, from the histogram; {}
    without one, Nones when nothing touched."""
    if hist is None:
        return {}
    h = np.asarray(hist, np.float64)
    if h.sum() <= 0:
        return {"force_p5": None, "force_p50": None, "force_p95": None, "force_steps": 0}
    c = np.cumsum(h) / h.sum()
    q = lambda x: float((np.searchsorted(c, x) + 0.5) * FORCE_BIN)
    return {"force_p5": q(0.05), "force_p50": q(0.5), "force_p95": q(0.95), "force_steps": int(h.sum())}


class EngineEvaluator:
    """The deterministic policy in the training simulator from table starts, for one episode."""

    def __init__(self, task, env, protocol, actor_spec):
        import jax
        import jax.numpy as jnp
        self.env, self.n = env, int(protocol.get("envs", 256))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-cube"]
        act = _actor(actor_spec, protocol)
        sp, tk, n = env.task.spec, env.task, self.n

        tap = _ForceTap(tk)
        self.has_force = tap.HP is not None

        @jax.jit
        def run(actor, key):
            s = env.batch_reset(key, n)

            def body(c, _):
                s, ret, alive, tips, hist = c
                o, g = env.policy_obs(s)
                a = act(actor, o, g)
                s2 = env.batch_step(s, a)
                hist = tap.add(hist, alive)
                r = jnp.nan_to_num(env.reward(s, s2, a)[0])
                ret = ret + jnp.where(alive, r, 0.0)
                tips = tips + jnp.where(alive, s2.ts.aux["tipc"].sum(-1), 0.0)
                finite = jnp.all(jnp.isfinite(s2.ts.qpos), -1) & jnp.all(jnp.isfinite(s2.ts.qvel), -1)
                keep = alive & finite
                s_next = jax.tree.map(
                    lambda nv, ov: jnp.where(keep.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                    if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
                alive = alive & finite & ~env.terminated(s2) & ~env.truncated(s2)
                return (s_next, ret, alive, tips, hist), None
            z0 = jnp.zeros(n)
            with tap:
                (s, ret, alive, tips, hist), _ = jax.lax.scan(body, (s, z0, jnp.ones(n, bool), z0, jnp.zeros(FORCE_NBIN)),
                                                             None, length=env.time_limit)
            F = tk.frames(s.ts)
            kp, _, pos, rot = sp.errors(tk, s.ts, F)
            a = s.ts.aux
            return dict(succ=a["succ"], lifted=a["lifted"], regrasp=a["regrasp"], kp_end=kp, pos_end=pos, rot_end=rot,
                        z_end=sp.obj_pose(tk, F)[0][:, 2], z_lift=a["rest_z"] + 0.03, ret=ret,
                        alive=alive.astype(jnp.float32), tips_mean=tips / env.time_limit, force_hist=hist,
                        **({"oid": a["oid"]} if "oid" in a else {}), **({"stage": a["stage"]} if "stage" in a else {}),
                        **({"ball_goals": a["goals"], "dropped_table": a["dropped_table"],
                            "best_apex": a["best_apex"], "wall_hits": a["wall_hits"]}
                           if "dropped_table" in a else {}))
        self.fn = run

    def evaluate(self, actor):
        import jax
        m = {k: np.asarray(v) for k, v in jax.device_get(self.fn(actor, self.key)).items()}
        hist = m.pop("force_hist")
        return {**summary(m, self.env.task.spec.consts(self.env.task)["pool"]),
                **force_percentiles(hist if self.has_force else None)}


class MujocoEvaluator:
    """The same policy in MuJoCo C on the source model (the engine's reference): the same starts, observation code,
    target update and counters; MuJoCo does the physics, one world at a time on the CPU."""

    def __init__(self, task, env, protocol, actor_spec):
        import jax
        self.env, self.n = env, int(protocol.get("envs", 64))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-cube"]
        act = _actor(actor_spec, protocol)
        tk, sp = env.task, env.task.spec

        @jax.jit
        def policy(actor, s):
            o, g = env.policy_obs(s)
            a = act(actor, o, g)
            tgt = tk.targets(s.ts, env.applied(a))
            return a, tgt, tk.command(s.ts, tgt, env.applied(a))

        @jax.jit
        def after(s, q, v, tgt, tipc, a, hforce, wall_in, table_in, side_in):
            from nablaengine.envs.env import TaskState
            from .env import BALL_GOALS
            ts = TaskState(q, v, s.ts.warm, s.ts.t + 1, s.ts.aux)
            if sp.cfg.goals in BALL_GOALS:
                kw = dict(hand_in=(hforce > 0.0).astype(jnp.float32),
                          wall_in=wall_in if sp.cfg.goals == "wall" else None, table_in=table_in)
                if len(sp.hand_roots()) == 2:
                    kw["side_in"] = side_in
                a2 = sp.after(tk, ts, tgt, tipc, **kw)
            else:
                a2 = sp.after(tk, ts, tgt, tipc)
            if sp.cfg.w_band > 0 or sp.cfg.grip_r0 > 0:
                a2 = {**a2, "hforce": hforce}
            s2 = s._replace(ts=ts._replace(aux=a2))
            done = env.terminated(s2) | env.truncated(s2)
            return s2, env.reward(s, s2, a)[0], done

        @jax.jit
        def final(s):
            F = tk.frames(s.ts)
            kp, _, pos, rot = sp.errors(tk, s.ts, F)
            return kp, pos, rot, sp.obj_pose(tk, F)[0][:, 2]
        self.policy, self.after, self.final = policy, after, final

    def evaluate(self, actor):
        import jax
        import jax.numpy as jnp
        import mujoco
        env, tk, n = self.env, self.env.task, self.n
        m = tk.original
        c = tk.spec.consts(tk)
        ob, tips = c["L"]["obj_body"], c["L"]["tip_bodies"]
        from . import geom
        roots = tk.spec.hand_roots()
        hand_sets = [geom.body_subtree(m, (r,)) or set() for r in roots]
        hand_all = set().union(*hand_sets)
        table_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        wall_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")
        s = jax.jit(lambda k: env.batch_reset(k, n))(self.key)
        # several sizes: each world on the copy of the model with its box; pool objects: with its object
        if c["pool"] is not None:
            from handplay import scene as _scene
            cache = c["pool"]["cache"]
            for k in np.unique(np.asarray(s.ts.aux["oid"]).astype(int)):
                if int(k) not in cache:
                    cache[int(k)] = _scene.p2p_model(m, c["pool"]["P"], int(k))
            ms = [cache[int(k)] for k in np.asarray(s.ts.aux["oid"]).astype(int)]
        elif c["models"] is None:
            ms = [m] * n
        else:
            ms = [c["models"][int(k)] for k in np.asarray(s.ts.aux["oid"])]
        datas = [mujoco.MjData(mi) for mi in ms]
        q, v = np.array(s.ts.qpos, np.float64), np.array(s.ts.qvel, np.float64)
        for i, d in enumerate(datas):
            d.qpos[:], d.qvel[:] = q[i], v[i]
        ret, alive, tsum = np.zeros(n), np.ones(n, bool), np.zeros(n)
        f6 = np.zeros(6)
        for _ in range(env.time_limit):
            a, tgt, u = self.policy(actor, s)
            u = np.asarray(u, np.float64)
            tipc = np.zeros((n, len(tips)), np.float32)
            hforce = np.zeros(n, np.float32)
            wall_in = np.zeros(n, np.float32)
            table_in = np.zeros(n, np.float32)
            side_in = np.zeros((n, max(len(hand_sets), 1)), np.float32)
            for i, d in enumerate(datas):
                if not alive[i]:
                    continue
                d.ctrl[:] = u[i]
                mujoco.mj_step(ms[i], d, tk.n_sub)
                q[i], v[i] = d.qpos, d.qvel
                for j in range(d.ncon):
                    con = d.contact[j]
                    g1, g2 = int(con.geom[0]), int(con.geom[1])
                    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                    other = b1 if b2 == ob else b2 if b1 == ob else -1
                    if other < 0:
                        continue
                    mujoco.mj_contactForce(ms[i], d, j, f6)
                    if f6[0] <= 0:
                        continue
                    if other in tips:
                        tipc[i, tips.index(other)] = 1.0
                    if other in hand_all:
                        hforce[i] += float(f6[0])
                        for si, hset in enumerate(hand_sets):
                            if other in hset:
                                side_in[i, si] = 1.0
                    og = g1 if b2 == ob else g2
                    if og == table_g:
                        table_in[i] = 1.0
                    if wall_g >= 0 and og == wall_g:
                        wall_in[i] = 1.0
            s2, r, term = self.after(s, jnp.asarray(q, jnp.float32), jnp.asarray(v, jnp.float32), tgt,
                                     jnp.asarray(tipc), a, jnp.asarray(hforce), jnp.asarray(wall_in),
                                     jnp.asarray(table_in), jnp.asarray(side_in))
            alive_j = jnp.asarray(alive)
            s = jax.tree.map(lambda nv, ov: jnp.where(alive_j.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                             if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
            ret += np.where(alive, np.nan_to_num(np.asarray(r)), 0.0)
            tsum += np.where(alive, tipc.sum(-1), 0.0)
            alive &= ~np.asarray(term)
        kp, pos, rot, z = (np.asarray(x) for x in self.final(s))
        a = {k: np.asarray(x) for k, x in s.ts.aux.items()}
        return summary(dict(succ=a["succ"], lifted=a["lifted"], regrasp=a["regrasp"], kp_end=kp, pos_end=pos,
                            rot_end=rot, z_end=z, z_lift=a["rest_z"] + 0.03, ret=ret,
                            alive=alive.astype(np.float32), tips_mean=tsum / env.time_limit,
                            **({"oid": a["oid"]} if "oid" in a else {}), **({"stage": a["stage"]} if "stage" in a else {}),
                            **({"ball_goals": a["goals"], "dropped_table": a["dropped_table"],
                                "best_apex": a["best_apex"], "wall_hits": a["wall_hits"]}
                               if "dropped_table" in a else {})), c["pool"])


def _joint_groups(tk):
    """dof indices of the arm's seven joints (bodies link1..link7, in order) and of the hand's joints (every other hinge;
    not the object's free joint or the inert padding slides some scenes carry), from the task's model."""
    import re
    m = tk.original
    arm = sorted((int(m.body(m.jnt_bodyid[j]).name[-1]), int(m.jnt_dofadr[j])) for j in range(m.njnt)
                 if re.fullmatch(r"link[1-7]", m.body(m.jnt_bodyid[j]).name) and m.jnt_type[j] == 3)
    assert not arm or [k for k, _ in arm] == list(range(1, 8)), arm      # no arm: hand joints only (no speed keys)
    arm_d = [d for _, d in arm]
    hand_d = [int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3 and int(m.jnt_dofadr[j]) not in arm_d]   # hinges: not the inert padding slides
    assert hand_d, "no hand joints"
    return np.asarray(arm_d, np.int32), np.asarray(hand_d)


def joint_speeds(mot):
    """Eval keys from the summed |joint speed| over live world-steps (sums per arm joint, the hand's mean, the count):
    rad/s per arm joint, the groups (joints 1-3 should stay low, the wrist 5-7 and the hand do the turning) and the
    wrist's and hand's speed over joints 1-3's."""
    mot = np.asarray(mot, np.float64)
    if len(mot) != 9:                                  # no 7-joint arm
        return {}
    c = max(mot[-1], 1.0); j = mot[:7] / c; h = float(mot[7] / c)
    a, w = float(j[:3].mean()), float(j[4:7].mean())
    return {**{f"speed_j{k + 1}": round(float(j[k]), 4) for k in range(7)}, "speed_arm123": round(a, 4),
            "speed_wrist567": round(w, 4), "speed_hand": round(h, 4), "wrist_over_arm": round(w / max(a, 1e-9), 3),
            "hand_over_arm": round(h / max(a, 1e-9), 3)}


class ChainEvaluator:
    """Play2Perfect's play protocol in NablaEngine (upstream isaacsimenvs/tasks/play: reset_utils._reset_goal_pose,
    goal_sampling, obs_utils, termination_utils), for policies of either learner to be scored alike:
      - the first goal anywhere in P2P's target volume with a uniformly random orientation ("absolute");
      - on each goal reached, the next one 10 cm per axis at most from the last (clamped to the volume) and turned by
        up to 90 deg about a random axis ("delta");
      - a goal is reached once the farthest of P2P's fixed-size keypoints (run with task.obj_kp_reward=fixed) has
        been within keypoint_scale (1.5) x the tolerance of its goal for 10 control steps, counted in total, not in a
        row (force_consecutive_near_goal_steps = False); the tolerance is pinned (P2P's eval_success_tolerance);
      - the episode ends 10 s after the last goal reached (the timer restarts on each), at 50 goals, or when the
        object leaves the workspace (P2P: falls below the table).
    P2P's volume, x +-0.35, y +-0.2, z 0.6-0.95 in a frame with the robot at +y and the table top at z 0.53, becomes
    x +-0.2 (towards the arm), y +-0.35, z 0.07-0.42 above the table top here. Starts are this task's (on the table),
    not P2P's (dropped from 10 cm with a random orientation). One episode per world, run until all have ended."""

    def __init__(self, task, env, protocol, actor_spec):
        import math
        import jax
        import jax.numpy as jnp
        from .env import mm, mv, norm, quat_mat, rodrigues
        self.env, self.n = env, int(protocol.get("envs", 256))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-p2pchain"]
        act = _actor(actor_spec, protocol)
        sp, tk, n, cfg = env.task.spec, env.task, self.n, task.cfg
        assert not (sp.consts(tk)["pool"] or {}).get("kp_scaled", False), "run with --set task.obj_kp_reward=fixed"
        dt = cfg.episode_s / env.time_limit
        self.dt = dt
        T = int(round(10.0 / dt))                      # P2P: 600 steps of 16.7 ms
        K, need = 50, 10                               # max_consecutive_successes, success_steps
        tol = float(protocol["scenario"].split(":")[1]) * 1.5      # scenario "p2p_chain:<tolerance m>"; keypoint_scale
        cap = K * T
        lo = jnp.asarray([-0.2, -0.35, 0.07], jnp.float32)
        hi = jnp.asarray([0.2, 0.35, 0.42], jnp.float32)
        dd, drot = 0.1, math.radians(90.0)

        def with_goal(a, gpos, Rg):
            ko = sp.kp_world(tk, a["oid"]) if "oid" in a else None
            gkp = (gpos[:, None, :] + mv(Rg[:, None], ko) if ko is not None
                   else gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(sp.consts(tk)["kp"])[None]))
            return {**a, "goal_pos": gpos, "goal_R": Rg.reshape(-1, 9), "goal_kp": gkp.reshape(-1, 12)}

        def set_aux(s, a):
            return s._replace(ts=s.ts._replace(aux=a))

        chained = cfg.goals == "p2p"                   # the env chains the goals itself: pin its tolerance, read its count
        tap = _ForceTap(tk)
        arm_d, hand_d = _joint_groups(tk)              # mean |joint speed| per arm joint and over the hand, while live
        na = len(arm_d)
        self.has_force = tap.HP is not None
        roots = sp.hand_roots()                        # two hands: live steps with the left only, the right only, both on
        HS = (np.stack([_hand_tool_pairs(tk, (r,)) for r in roots]) if len(roots) == 2 else None)   # the object
        self.two = HS is not None

        @jax.jit
        def run(actor, key):
            k0, k1, k2, key = jax.random.split(key, 4)
            s = env.batch_reset(k0, n)
            if chained:
                s = set_aux(s, {**s.ts.aux, "tol": jnp.full((n,), tol / 1.5), "clk": jnp.full((n,), -1e9)})
                if sp.goal_bank is not None:           # the chains kept for scoring
                    a = {**s.ts.aux, "gseed": -1.0 - jnp.arange(n, dtype=jnp.float32) % 512}
                    if hasattr(sp, "bank_start"):      # G1: the object at the chain's own start as well
                        s = sp.bank_start(tk, s, a)
                    else:
                        g0, R0 = sp.bank_goal(a["gseed"], jnp.zeros(n))
                        s = set_aux(s, with_goal(a, sp.clear_table(tk, a, g0, R0), R0))
            else:
                s = set_aux(s, with_goal(s.ts.aux, lo + (hi - lo) * jax.random.uniform(k1, (n, 3)),
                                         quat_mat(jax.random.normal(k2, (n, 4)))))
            if env.late and (not chained or sp.goal_bank is not None):
                s = env._late_reset(s)
            z = jnp.zeros(n)
            c0 = (s, key, z, z, z, jnp.zeros(n, bool), z - 1.0, z, jnp.int32(0), jnp.zeros(FORCE_NBIN), jnp.zeros(na + 2),
                  jnp.zeros(3), jnp.zeros(n, jnp.int32), z, z)

            def cond(c):
                return (c[8] < cap) & ~jnp.all(c[5])

            def body(c):
                s, key, goals, near, timer, done, t1, length, i, hist, mot, touch, last_sole, real_ho, lifted = c
                o, g = env.policy_obs(s)
                s2 = env.batch_step(s, act(actor, o, g))
                live = ~done
                lifted = jnp.where(live, s2.ts.aux["lifted"], lifted)
                hist = tap.add(hist, live)
                v, lf = jnp.abs(s2.ts.qvel), live.astype(jnp.float32)
                mot = mot + jnp.concatenate([lf @ v[:, arm_d], (lf @ jnp.mean(v[:, hand_d], 1))[None], jnp.sum(lf)[None]])
                sole = jnp.zeros(n, jnp.int32)
                if HS is not None:                     # the object touched by the left hand only, the right only, both
                    on = tap.side_forces(jnp.asarray(HS)) > 0                      # (B, 2)
                    touch = touch + jnp.stack([lf @ (on[:, 0] & ~on[:, 1]), lf @ (on[:, 1] & ~on[:, 0]),
                                               lf @ (on[:, 0] & on[:, 1])])
                    sole = jnp.where(on[:, 0] & ~on[:, 1], 1, jnp.where(on[:, 1] & ~on[:, 0], 2, 0))
                if chained:
                    a = s2.ts.aux
                    goals = jnp.where(live, a["goals"], goals)
                    hit = live & (a["since"] == 0)
                    # True contact-based handover: a goal is HIT while strictly held by the OTHER hand alone
                    ho_step = hit & (((last_sole == 1) & (sole == 2)) | ((last_sole == 2) & (sole == 1)))
                    real_ho = real_ho + ho_step.astype(jnp.float32)
                    last_sole = jnp.where(hit & (sole > 0), sole, last_sole)
                    t1 = jnp.where((t1 < 0) & hit, (i + 1) * dt, t1)
                    end = live & (env.terminated(s2) | (a["since"] >= T) | (goals >= K))
                    length = jnp.where(live, (i + 1) * dt, length)
                    return (s2, key, goals, near, a["since"], done | end, t1, length, i + 1, hist, mot, touch,
                            last_sole, real_ho, lifted)
                F = tk.frames(s2.ts)
                _, dmax, _, _ = sp.errors(tk, s2.ts, F)
                near = near + (dmax <= tol)
                hit = (near >= need) & live
                goals = goals + hit
                t1 = jnp.where((t1 < 0) & hit, (i + 1) * dt, t1)
                timer = jnp.where(hit, 0.0, timer + 1.0)
                near = jnp.where(hit, 0.0, near)
                key, ka, kb, kc = jax.random.split(key, 4)
                a = s2.ts.aux
                Rp = a["goal_R"].reshape(-1, 3, 3)
                npos = jnp.clip(a["goal_pos"] + jax.random.uniform(ka, (n, 3), minval=-dd, maxval=dd), lo, hi)
                ax = jax.random.normal(kb, (n, 3))
                nR = mm(rodrigues(ax / norm(ax)[:, None], jax.random.uniform(kc, (n,), minval=-drot, maxval=drot)), Rp)
                s2 = set_aux(s2, with_goal(a, jnp.where(hit[:, None], npos, a["goal_pos"]),
                                           jnp.where(hit[:, None, None], nR, Rp)))
                end = live & (env.terminated(s2) | (timer >= T) | (goals >= K))
                length = jnp.where(live, (i + 1) * dt, length)
                return (s2, key, goals, near, timer, done | end, t1, length, i + 1, hist, mot, touch,
                        last_sole, real_ho, lifted)

            with tap:
                s, _, goals, _, _, done, t1, length, i, hist, mot, touch, _, real_ho, lifted = jax.lax.while_loop(cond, body, c0)
            a = s.ts.aux
            return dict(goals=goals, ended=done.astype(jnp.float32), t_first=t1, length=length,
                        lifted=lifted, steps=i, force_hist=hist, motion=mot, **({"oid": a["oid"]} if "oid" in a else {}),
                        **({"touch": touch, "gseed": a["gseed"], "real_ho": real_ho} if HS is not None else {}))
        self.fn = run

    def evaluate(self, actor):
        import jax
        m = {k: np.asarray(v) for k, v in jax.device_get(self.fn(actor, self.key)).items()}
        hist = m.pop("force_hist")
        mot = m.pop("motion")
        touch = m.pop("touch", None)
        g = m["goals"]
        f = lambda x: float(np.mean(x))
        out = {"goals_per_episode": f(g), "goals_median": float(np.median(g)), "goals_max": float(np.max(g)),
               "share_1_goal": f(g >= 1), "share_5_goals": f(g >= 5), "share_50_goals": f(g >= 50),
               "first_goal_s": f(m["t_first"][g >= 1]) if (g >= 1).any() else None,
               "episode_s": f(m["length"]), "lifted": f(m["lifted"] > 0), "ended": f(m["ended"]),
               "steps": int(m["steps"]), "episodes": len(g), "goals_hist": np.bincount(g.astype(int)).tolist(),
               **force_percentiles(hist if self.has_force else None), **joint_speeds(mot)}
        pool = self.env.task.spec.consts(self.env.task)["pool"]
        if pool is not None and "oid" in m:
            from handplay import p2p_objects
            typ = pool["P"]["type"][m["oid"].astype(int)]
            for k, t in enumerate(p2p_objects.TYPES):
                if (typ == k).any():
                    out[f"goals_{t}"] = f(g[typ == k])
        if touch is not None:                          # two hands: per object kind, handovers reached, hands on the object
            sp = self.env.task.spec
            live = max(float(mot[-1]), 1.0)
            out.update(touch_left_only=float(touch[0]) / live, touch_right_only=float(touch[1]) / live,
                       touch_both=float(touch[2]) / live, **sp.eval_rows(m))
        return out
