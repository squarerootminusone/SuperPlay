"""Object geometry, contact physics, timestep, and event-split options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class SceneConfig:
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
    objects: str = opt("", "p2p: Play2Perfect's procedural handle-and-head objects in place of the cube, one per world "
                       "(world i gets pool object (i + offset) % N; needs cone=pyramidal; reward and success on "
                       "Play2Perfect's fixed-size keypoints; the policy sees its object scale and scaled keypoints)",
                       choices=("", "p2p"), bitwise=True)
    tool_file: str = opt("", "objects=p2p, or robot=g1 with g1_tools=real: scanned tools as exact smooth surfaces from this file "
                         "(tools/build_tool_bank.py), each with its own mass; the KUKA takes every size, the G1 the original ones",
                         bitwise=True)
    obj_per_type: int = opt(100, "objects: pool objects per distribution (Play2Perfect: 100 x 12 = 1,200)", min=1,
                            bitwise=True)
    obj_kp_reward: str = opt("scaled", "objects: the reward and success keypoints, scaled per world to the object "
                             "(the box corners of its scale x 0.04 x 0.75, the keypoints P2P observes) or fixed "
                             "(Play2Perfect's default config, fixed_size_keypoint_reward: one 0.141 x 0.030 x 0.027 box "
                             "x 0.75 for every object)", choices=("scaled", "fixed"), bitwise=True)
    obj_cyl: bool = opt(True, "objects: keep the cylinder-handle objects (else only cuboid handles)", bitwise=True)
    obj_capsule: bool = opt(False, "objects: collide the round handles as capsules (radius and cylinder length as "
                            "in the pool, so one diameter longer with round ends), as Play2Perfect's Isaac Lab import "
                            "does (replace_cylinders_with_capsules=True); else as cylinders", bitwise=True)
    obj_cuboids: bool = opt(False, "objects: add a 13th distribution of plain cuboids (not Play2Perfect's): full lengths "
                            "30-80 mm, no head, 0.1 kg each, obj_per_type of them", bitwise=True)
    obj_mass_scale: float = opt(1.0, "objects: every object's mass and moments of inertia times this", min=1e-3,
                                bitwise=True)
    obj_mass: str = opt("", "objects: 'real' gives each tool a real tool's mass (p2p_objects.REAL_MASS, by type, the heaviest "
                        "of a type the heaviest real one), mass and moments of inertia scaled together, so the centre of "
                        "mass stays; '': Play2Perfect's densities", choices=("", "real"), bitwise=True)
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
                           "shapes that enclose each link's visual mesh (<body>_e in sharpa_left_hand.xml). tight1/2/2c/3: 1 shape per "
                           "link / about 32 per hand / 32 with boxes in the palm only / 56, fitted to the surface that can "
                           "be touched (<hand>_shapes.json, tools/hand_shapes). exact: the mesh itself, one smooth distance-grid "
                           "surface per link (needs NablaEngine 1.0.5+m38; MuJoCo has no such shape)",
                           choices=("fit", "enclose", "tight1", "tight2", "tight2c", "tight3", "exact"), bitwise=True)
    hand_proxy: bool = opt(True, "hand_shapes=tight2/2c/3: contacts between the hand's own links, with the other hand and with "
                           "the torso use one shape per link (tight1's); off: every fitted shape, whose pairs grow with the "
                           "square of the shapes per link", bitwise=True)
    hand_fine: bool = opt(False, "hand_shapes=exact: contacts between the hand's own links and with the other hand use the "
                          "links' own surfaces instead of hand_proxy's shapes (those keep the torso)", bitwise=True)
    nativeccd: bool = opt(False, "MuJoCo's native CCD on in the scene (box-box by GJK/EPA); off: box-box by the "
                          "separating-axis routine, and MuJoCo C (the evaluator, the checks) collides cylinder pairs "
                          "with libccd, unlike the engine (native CCD); on is the setting that matches with cylinders",
                          bitwise=True)
    adj_clamp_kv: int = opt(1, "the engine adjoint's clamp_kv: 1 drops -kv lambda on a dof whose actuator force is at "
                            "its forcerange (exact: that force no longer depends on the speed); 0 keeps it (MuJoCo "
                            "Warp's adjoint, the engine's old default: the Sharpa servos' gradient is off by up to "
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
    obj_condim: int = opt(3, "the tool geoms' contact dimension; 4 adds torsional friction (a soft fingertip's contact patch "
                          "resists the tool turning about the contact normal) to its contacts with hand and table, 6 also "
                          "rolling friction (needs NablaEngine 1.0.5+m36)", choices=(3, 4, 6), bitwise=True)
    obj_torsion: float = opt(0.005, "obj_condim=4 or 6: the tool geoms' torsional friction, m (about mu x 2/3 of a contact "
                             "patch's radius)", min=0.0, bitwise=True)
    obj_rolling: float = opt(0.001, "obj_condim=6: the tool geoms' rolling friction, m (the contact force's largest offset "
                             "from the contact point: a ball of radius r rolls on a slope steeper than obj_rolling / r)",
                             min=0.0, bitwise=True)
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
    hand_pad: float = opt(0.0, "FORBIDDEN (must stay 0.0): if you are thinking about changing hand_pad, seriously "
                          "consider what you're even doing — inflating collision shapes beyond the visual hand mesh "
                          "makes held objects float off the fingers and corrupts grasp physics. Raises ValueError if > 0.",
                          min=0, bitwise=True)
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
    engine_knobs: str = opt("", "speed settings of the engine for this task, e.g. 'DK_DEFER_BOX=1' (which ones help where: "
                            "NablaEngine docs/speed.md; scripts/profile/tune.py there finds them for a new scene). A variable "
                            "in the environment wins. They can change the order of contacts and so the last digits",
                            bitwise=True)
    calls: bool = opt(False, "one engine call per substep (as adapt and jump do), for their overhead", bitwise=True)
