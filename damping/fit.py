"""The arm servo computed from the task (results/diag/needs.json): python fit.py
  speed cap   v = 75th percentile of the joint moves between successive goals / T, T = 1.2 s (today's median time per goal)
  bandwidth   the servo settles in T/4: wn = 4 / (zeta T/4), so gain >= inertia x wn^2 (never below Play2Perfect's)
  damping     ratio 0.8 on joints 1-4 (inertia at the start pose), Play2Perfect's on 5-7, as the default
  torque cap  2 x the 99th percentile of the recorded servo torque (the higher of two policies), at most the real arm's"""
import json, pathlib
import numpy as np
N = json.loads((pathlib.Path(__file__).parent / "results/diag/needs.json").read_text())
A, B = N["rec_default_s0"], N["rec_damp08_s0"]
T, Z = 1.2, 0.8
I = np.array([4.8863, 5.1079, 0.8952, 1.2797, 0.0664, 0.0956, 0.0027])
KP0, KD0 = np.array([600, 600, 500, 400, 200, 200, 200.]), np.array([27.027, 27.027, 24.672, 22.067, 9.7525, 9.1477, 9.1477])
REAL = np.array([320, 320, 176, 176, 110, 40, 40.])
dq = np.mean([A["dq_50_75_90_95"][1], B["dq_50_75_90_95"][1]], 0)
v = dq / T
wn = 4 / (Z * T / 4)
kp = np.maximum(KP0, np.round(I * wn ** 2, -1)); kd = np.where(np.arange(7) < 4, 2 * Z * np.sqrt(kp * I), KD0)
tau = np.minimum(REAL, 2 * np.maximum(A["arm_torque_50_95_99"][2], B["arm_torque_50_95_99"][2]))
s = lambda x, n: ",".join(f"{float(y):.{n}f}" for y in x)
print("wn needed", round(wn, 1), "speed caps rad/s", v.round(2), "lag s", (kd / kp).round(3))
print("CAP task.arm_d=" + s(v / 50, 5)); print("GAIN task.arm_kp=" + s(kp, 0) + "|task.arm_effort=" + s(tau, 1))
