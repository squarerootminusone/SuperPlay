"""Shared geometric and Play2Perfect task constants for HandPlay."""
import numpy as np

KP = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)       # keypoint directions (a tetrahedron)
KP_P2P = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], np.float32)   # Play2Perfect's KEYPOINT_CORNERS
P2P_VOL_LO, P2P_VOL_HI = (-0.2, -0.35, 0.07), (0.2, 0.35, 0.42)
P2P_DELTA_M, P2P_DELTA_DEG, P2P_MAX_GOALS = 0.1, 90.0, 50
IIWA_SHOULDER_Z = 0.36                                 # height of the arm's joint 2 above its base, m
GOAL_DRAWS = 24                                        # candidates per goal with task.goal_reach / goal_clear
P2P_FALL = 0.43                                        # task.table = p2p: episode ends this far below table top (P2P: object z < 0.1, top at 0.53)
P2P_BOX_Y = 0.6                                        # goals = p2p: workspace half width in y (goals reach 0.35)
BANK_EVAL = 512                                        # the bank's last chains, for the evaluator only (gseed < 0)
