"""Forward planar reach in the mounting frame, with J1, J4, J6 held at zero.
The approach direction sweeps from vertically down towards the forward horizontal.
Compare the resulting geometric bounds with the EE command limit of 70 cm along X.
"""
from utils.d1_piper_robot import arm_forward_kinematics
import numpy as np
from scipy.spatial.transform import Rotation

L1 = 0.33823
L2 = np.hypot(0.32075, 0.02301)
L3 = 0.191
beta = 2 * np.pi - 1.7938494 + np.arctan2(-0.32075, -0.02301)
k = np.arctan2(0.02301, 0.32075)


def compute(h, theta, pad):
    th = np.radians(theta)
    x = np.arange(0.30, 0.86, 0.00001)
    u = x - L3 * np.sin(th)
    v = h - 0.123 + L3 * np.cos(th)
    c = (u * u + v * v - L1**2 - L2**2) / (2 * L1 * L2)
    delta = np.arccos(np.clip(c, -1, 1))
    A = np.arctan2(v, u) + np.arctan2(L2 * np.sin(delta), L1 + L2 * np.cos(delta))
    B = A - delta
    q2 = np.pi - 0.1357866 - A
    q3 = delta - beta
    q5 = B - k + np.pi / 2 - th
    ok = (
        (np.abs(c) <= 1)
        & (q2 >= pad)
        & (q2 <= np.pi - pad)
        & (q3 >= -2.9670597 + pad)
        & (q3 <= -pad)
        & (np.abs(q5) <= 1.5620696 - pad)
    )
    if not np.any(ok):
        return 0, None
    j = np.nonzero(ok)[0][-1]
    q = [0, q2[j], q3[j], 0, q5[j], 0]
    p, r = arm_forward_kinematics(q)
    assert abs(p[0] - x[j]) < 0.00001 and abs(p[2] - h) < 0.00001
    assert (
        np.linalg.norm(
            Rotation.from_euler("xyz", r).as_matrix()[:, 2] - np.asarray([np.sin(th), 0, -np.cos(th)])
        )
        < 1e-6
    )
    return round(x[j] * 100, 2), [round(np.rad2deg(i), 2) for i in q]


print("length", L1, L2, L3, L1 + L2 + L3)
print("TCP height in metres, joint reserve (deg), horizontal reach (cm) at tilt 0/15/20/30/45/60/90 deg")
for h in [-0.1, 0, 0.04, 0.1, 0.15, 0.18]:
    print(h)
    for pad in [0, np.radians(5), np.radians(10)]:
        print(
            "pad",
            np.rad2deg(pad),
            [compute(h, theta, pad)[0] for theta in [0, 15, 20, 30, 45, 60, 90]],
            "vertical q",
            compute(h, 0, pad)[1],
        )
