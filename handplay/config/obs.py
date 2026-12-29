"""Observation layout, latency/noise DR, pushes, critic, and logging options."""
from dataclasses import dataclass

from nablapo.config.schema import opt


@dataclass(frozen=True)
class ObsConfig:
    size_obs: bool = opt(True, "with sizes: the policy and the critic see the box's half extents", bitwise=True)
    obs_set: str = opt("p2p", "objects: the policy's observations: p2p (exactly Play2Perfect's actor list: joint_pos, joint_vel, "
                       "prev_action_targets, palm_pos, palm_rot, object_rot, fingertip_pos_rel_palm, keypoints_rel_palm, "
                       "keypoints_rel_goal, object_scales; the default) or all (the port's own fields, Play2Perfect's in its forms beside "
                       "them)", choices=("p2p", "all"), bitwise=True)
    remat_names: bool = opt(False, "with learner.window.remat: the window step keeps only the engine's named "
                            "residuals (its tape, outputs and kinematics) for the backward and recomputes the "
                            "rest (observations, rewards, networks); one stored array per name instead of "
                            "every intermediate, i.e. far fewer copies per step", bitwise=True)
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
                            "last goal and the goals so far. contact (G1): privileged object_vel, object_mass, 10 tip "
                            "contact flags, per-hand normal contact forces/touch, reach distances, lifted/since/goals/dmax",
                            choices=("none", "objvel", "p2p", "contact"), bitwise=True)
    critic_priv_sg: bool = opt(False, "task.critic_extra=p2p: no gradient through the critic's privileged inputs (the "
                               "actor's gradient through the value then reaches the state by the shared inputs only; "
                               "Play2Perfect's PPO has none at all)", bitwise=True)
    log_terms: bool = opt(False, "the training log gets each reward term (rew/<term>, over the reward's maximum like "
                          "rew/reward), the batch's goals per finished episode (rew/gema), the effort cost's weight "
                          "now (rew/grip_w) and the goal tolerance (rew/p2p_tol, m; -1 until the batch gives it), in their "
                          "own units; logging only", bitwise=True)
    log_cur: bool = opt(False, "the training log gets rew/gema, rew/grip_w and rew/p2p_tol only (as log_terms, without "
                        "the reward terms); logging only", bitwise=True)
    row_group_mode: str = opt("kind", "learner.window.group_stats: row grouping: kind (per object kind) or progress "
                              "(2 general groups: goals==0 vs goals>=1)", choices=("kind", "progress"), bitwise=True)
    obs_effort: bool = opt(False, "obs_set=p2p: the policy also sees each finger servo's effort, kp (target - angle) / force "
                           "limit (the real hand can estimate it from motor current)", bitwise=True)
    obs_arm_effort: bool = opt(False, "obs_set=p2p: the policy also sees each active arm servo's clamped torque fraction "
                               "clip(kp (target - angle) - kd qvel, -lim, lim) / lim (joint torque sensor / motor current proxy)",
                               bitwise=True)
    effort_hist: int = opt(0, "> 0: stack the last this many frames of enabled servo effort (obs_effort and/or obs_arm_effort, "
                           "newest first, clipped to [-1, 1], delayed by delay_obs with optional noise_effort); replaces the "
                           "single-frame effort inside obs() so there is no duplication", min=0, bitwise=True)
    noise_effort: float = opt(0.0, "Gaussian sensor noise std (fraction of full-scale actuator torque limit, e.g. 0.02 = 2% FS) "
                              "added to policy servo effort observations (with effort_hist > 0; critic sees clean effort)",
                              min=0.0, bitwise=True)
    obs_mass: bool = opt(False, "obs_set=p2p: the policy and the critic also see the tool's mass, as log(m / 100 g)", bitwise=True)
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
