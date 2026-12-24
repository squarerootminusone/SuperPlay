"""Reset randomization, goal chaining, socket, and curriculum options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class GoalsConfig:
    kp_len: float = opt(0.0, "keypoint distance from the object centre along each axis, m (0: half * kp_scale)",
                        bitwise=True)
    reset_arm_noise: float = opt(0.05, "start: arm joint noise, rad", bitwise=True)
    reset_clear: float = opt(0.0, "start: > 0, the object's placement is redrawn (up to 8 draws, the first clear one) "
                             "until the hand's mesh-enclosing shapes (<body>_e in sharpa_left_hand.xml, after the finger and arm "
                             "noise) are this far (m) from its handle and head; 0: one draw, which can start the hand inside "
                             "the object (about 2% of the starts)", min=0, bitwise=True)
    episode_s: float = opt(4.0, "episode length, s", bitwise=True)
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
    cur_mode: str = opt("batch", "goals=p2p: tolerance and grip_ramp curriculum scope: batch (shared across batch), "
                        "kind (independent per object kind), or episode (stateless within-episode progressive tightening "
                        "tol=max(tol0*0.9^goals, tol1) and grip_ramp from the world's own goals)",
                        choices=("batch", "kind", "episode"), bitwise=True)
