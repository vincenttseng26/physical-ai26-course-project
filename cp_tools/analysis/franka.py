"""Forward kinematics of the arm in the Cup Stacking scene: where is the hand for given joint angles?"""
from __future__ import annotations

import numpy as np

# Modified DH parameters of the Franka Panda (a in m, d in m, alpha in rad), one row per joint.
DH = ((0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2))
HAND = 0.107  # m from the last joint to panda_hand, along its axis
BASE = np.array([9.0, 6.0, 0.9])  # robot base in the frame of the object_position columns; turned by 90 degrees about z


def hand_position(q) -> np.ndarray:
    """Position of panda_hand in m for joint angles (..., 7) in rad, in the frame of the object_position columns."""
    q = np.asarray(q, dtype=float)
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    for i, (a, d, alpha) in enumerate(DH):
        c, s, ca, sa = np.cos(q[..., i]), np.sin(q[..., i]), np.cos(alpha), np.sin(alpha)
        M = np.zeros_like(T)
        M[..., 0, 0], M[..., 0, 1], M[..., 0, 3] = c, -s, a
        M[..., 1, 0], M[..., 1, 1], M[..., 1, 2], M[..., 1, 3] = s * ca, c * ca, -sa, -d * sa
        M[..., 2, 0], M[..., 2, 1], M[..., 2, 2], M[..., 2, 3] = s * sa, c * sa, ca, d * ca
        M[..., 3, 3] = 1
        T = T @ M
    p = T[..., :3, 3] + HAND * T[..., :3, 2]
    return np.stack([BASE[0] - p[..., 1], BASE[1] + p[..., 0], BASE[2] + p[..., 2]], axis=-1)
