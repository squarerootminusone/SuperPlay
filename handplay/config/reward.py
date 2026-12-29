"""Reward shaping, grip effort, vibration, and stall-penalty weights."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class RewardConfig:
    w_vel_arm: float = opt(0.0, "penalty weight on the arm's joint speeds, per rad/s and joint and control step (a "
                           "smoothed absolute value, quadratic below 0.05 rad/s). Play2Perfect: 0.03 (its 'action "
                           "penalty' is this speed penalty). Counted in the reward term act", min=0.0, bitwise=True)
    w_vel_hand: float = opt(0.0, "the same for the finger joints. Play2Perfect: 0.003", min=0.0, bitwise=True)
    w_vel_arm_j: str = opt("", "seven comma-separated weights, one per arm joint 1..7, in place of w_vel_arm (which must "
                           "then be > 0 to turn the penalty on; its value is not used)", bitwise=True)
    w_stage: float = opt(3.0, "goals=socket: reward of each step once the first stage is done (it outweighs the goal "
                         "terms' drop when the goal moves into the socket)", min=0.0, bitwise=True)
    w_reach: float = opt(0.5, "reward weight: fingertips and palm near the cube", bitwise=True)
    w_lift: float = opt(1.0, "reward weight: cube height up to the goal height", bitwise=True)
    lift_low: bool = opt(False, "reward=levels: the lift term from the object's lowest point (its contact shapes' support, the table top at z = 0) in place of its centre, so that tilting a tool up with one end on the table pays nothing (21 Dec: G1 tools policies levered the handle's far end for the centre's lift)", bitwise=True)
    w_goal: float = opt(2.0, "reward weight: keypoint distance to the goal", bitwise=True)
    goal_scale: float = opt(0.10, "reward=levels: length scale (m) of goal shaping kernel (1/(1+d_r/s) or 1-tanh(d_r/s))",
                            min=1e-3, bitwise=True)
    goal_lin: float = opt(0.0, "reward=levels: workspace-wide linear goal slope added inside goal_s: "
                          "+ goal_lin * max(1.5 - d_r, 0), preserving near-goal precision while keeping non-vanishing "
                          "gradient across the full 1.24 m table (0: off)", min=0.0, bitwise=True)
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
    w_near: float = opt(0.0, "goals=p2p: reward of each step that counts towards a goal (keypoints within 1.5 x the "
                        "tolerance; hold_steps of them reach it). Play2Perfect: 100, half a metre of its progress reward",
                        min=0.0, bitwise=True)
    near_rew_scale: float = opt(1.0, "goals=p2p: scale (< 1.0 tightens) the keypoint and angle threshold where w_near "
                                "is paid, while keeping the goal-advancement threshold unchanged (e.g. 0.90 = 10% tighter "
                                "reward core inside the goal zone)", min=0.1, max=1.0, bitwise=True)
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
    rot_pos_gate: bool = opt(False, "w_rot: multiply rot_s by pure translation gate 1/(1 + d_pos/0.15) so twisting the "
                             "object far from the goal pays little while rotating near the goal keeps full gradient",
                             bitwise=True)
    near_rot: float = opt(0.0, "goals=p2p: if > 0, a term rotin = w_near x the step's change of g, g = 1 within p2p_rot_tol and "
                          "exp(-((angle - p2p_rot_tol) / near_rot)^2) beyond it while the farthest keypoint is in the zone, else 0; "
                          "deg. Closing the angle towards the limit pays up to w_near in all, holding still pays nothing",
                          min=0.0, bitwise=True)
    w_stall: float = opt(0.0, "reward=levels: penalty for barely moving/rotating the object after picking it up (up > 4 cm) "
                         "while NOT yet inside the goal (~near): -w_stall * exp(-(spd / stall_v)^2)", min=0.0, bitwise=True)
    stall_v: float = opt(0.03, "w_stall: object motion scale (m/s, combining |v| and 0.05*|omega|) below which hovering "
                         "outside the goal is penalized", min=1e-4, bitwise=True)
    w_jlim: float = opt(0.0, "reward=levels: Rosenbaum End-State Comfort soft margin penalty on arm joints within "
                        "jlim_margin (fraction of joint range) of their mechanical limits; encourages re-grasping / "
                        "handovers before hitting wrist stops (0: off)", min=0.0, bitwise=True)
    jlim_margin: float = opt(0.15, "w_jlim: outer fraction of each arm joint's range penalized quadratically",
                             min=1e-3, max=0.45, bitwise=True)
    w_arm_torque: float = opt(0.0, "reward=levels: Diedrichsen OFC steady-state arm torque effort cost: "
                              "-w_arm_torque * mean((kp*(tgt - q_arm)/tau_max)^2); penalizes awkward cross-chest "
                              "gravity holding even at qvel=0 (0: off)", min=0.0, bitwise=True)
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
    w_touch_force: float = opt(0.0, "reward=levels: penalty weight on how hard touching fingers push: the sum over the servos "
                               "of fingers whose tip touches the tool of max(kp |target - angle| / limit - touch_force_free, 0)^2",
                               min=0.0, bitwise=True)
    touch_force_free: float = opt(0.2, "w_touch_force: the share of each servo's force limit it may push with at no cost",
                                  min=0.0, bitwise=True)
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
    w_band: float = opt(0.0, "reward=levels: a two-sided band on the hand-tool normal force while the tool is lifted: above "
                        "the band the mean effort of the touching fingers' servos is charged, below it paid, each scaled by "
                        "how far outside; the band is band_lo to band_hi times the force the carry needs, tool mass x "
                        "|tool acceleration + gravity| / band_mu (the upper edge at least band_floor N)", min=0.0, bitwise=True)
    band_lo: float = opt(1.5, "w_band: the band's lower edge over the needed force", min=0.0, bitwise=True)
    band_hi: float = opt(4.0, "w_band: the band's upper edge over the needed force", min=0.0, bitwise=True)
    band_floor: float = opt(2.0, "w_band: the upper edge at least this, N", min=0.0, bitwise=True)
    band_mu: float = opt(1.0, "w_band: the friction coefficient in the needed force", min=0.01, bitwise=True)
