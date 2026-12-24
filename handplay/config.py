"""HandplayConfig: typed configuration dataclass for all SuperPlay hand/arm/G1 tasks."""
from dataclasses import dataclass

from nablapo.config.schema import opt
from nablapo.tasks.bench.config import BenchConfig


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
    memory: int = opt(0, "> 0: an LSTM of this many units in front of the actor's MLP (Play2Perfect: 1024); supported "
                         "natively by squarerootminusone/NablaPO", min=0, bitwise=True)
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
