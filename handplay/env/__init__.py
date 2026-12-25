"""Core differentiable dexterous manipulation environments on NablaEngine: Shadow/Sharpa hands on a servo base or KUKA
iiwa 14 arm for Play2Perfect object play, L-peg socket insertion, and single-arm ball throw/catch/wall tasks.

Package layout:
- constants.py: keypoint templates and Play2Perfect workspace/curriculum constants
- contacts.py:  fingertip, keypoint, contact-gap, and object surface distance helpers
- goals.py:     reset clearance, goal banks, goal filtering, and tolerance curriculum chaining
- rewards.py:   reward, cost, and termination terms
- base.py:      HandPlay task spec (scene setup, constants, reset, step bookkeeping, observations)

All public symbols previously defined in handplay/env.py are re-exported here for backwards compatibility.
"""
from ..ball_play import BALL_GOALS, BallPlayMixin
from ..hand_task import HandTask
from ..so3 import F32, mat2quat, mm, mtv, mv, norm, quat_exp, quat_mat, quat_mul, rodrigues
from .base import HandPlay
from .constants import (BANK_EVAL, GOAL_DRAWS, IIWA_SHOULDER_Z, KP, KP_P2P, P2P_BOX_Y, P2P_DELTA_DEG, P2P_DELTA_M,
                        P2P_FALL, P2P_MAX_GOALS, P2P_VOL_HI, P2P_VOL_LO)

__all__ = (
    "BALL_GOALS", "BANK_EVAL", "BallPlayMixin", "F32", "GOAL_DRAWS", "HandPlay", "HandTask", "IIWA_SHOULDER_Z",
    "KP", "KP_P2P", "P2P_BOX_Y", "P2P_DELTA_DEG", "P2P_DELTA_M", "P2P_FALL", "P2P_MAX_GOALS", "P2P_VOL_HI",
    "P2P_VOL_LO", "mat2quat", "mm", "mtv", "mv", "norm", "quat_exp", "quat_mat", "quat_mul", "rodrigues",
)
