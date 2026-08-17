"""Closed-form kinematics for a Go2 leg.

The leg is 3-DoF for a 3D foot position, so the IK is square: no redundancy,
only a knee-branch choice (we always take knee-backward, q2 < 0).

Frames
------
``hip frame``  : origin at the abduction joint, axes aligned with the base.
``base frame`` : origin at the base link, i.e. hip frame + HIP_OFFSET[leg].
``world frame``: base frame rotated by R and translated by p_base.

Everything here is per-leg and allocation-free enough for a 500 Hz loop.
"""

import numpy as np

from .config import L1, L2, L3, LEG_SIDE, HIP_OFFSET


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def quat_to_rot(quat):
    """quat = [x, y, z, w] (ROS convention)."""
    x, y, z, w = quat
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def rot_to_rpy(R):
    """ZYX Euler angles (roll, pitch, yaw) -- the parameterisation Di Carlo's
    linearisation assumes."""
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    if abs(R[2, 0]) < 0.999:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock, should never happen on a quadruped that is upright
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk_hip(leg, q):
    """Foot position in the hip frame. q = [abduction, hip, knee]."""
    q0, q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

    px = -L2 * s1 - L3 * s12
    zp = -L2 * c1 - L3 * c12
    yp = LEG_SIDE[leg] * L1

    c0, s0 = np.cos(q0), np.sin(q0)
    return np.array([px, yp * c0 - zp * s0, yp * s0 + zp * c0])


def fk_base(leg, q):
    return HIP_OFFSET[leg] + fk_hip(leg, q)


def jacobian_hip(leg, q):
    """d(foot position in hip frame) / dq, 3x3.

    Identical to the base-frame Jacobian since HIP_OFFSET is constant.
    """
    q0, q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

    px = -L2 * s1 - L3 * s12
    zp = -L2 * c1 - L3 * c12
    R0 = rot_x(q0)

    p = fk_hip(leg, q)
    # d/dq0 of R_x(q0) p'  ==  e_x x p
    col0 = np.array([0.0, -p[2], p[1]])
    col1 = R0 @ np.array([zp, 0.0, -px])
    col2 = R0 @ np.array([-L3 * c12, 0.0, L3 * s12])
    return np.column_stack((col0, col1, col2))


def foot_angular_velocity_base(leg, q, dq):
    """Angular velocity of the foot link, in the base frame.

    The abduction joint turns about base +x; hip pitch and knee both turn about
    the abduction-rotated +y -- which is exactly what jacobian_hip's columns
    say (col0 is x_hat x p, col1 and col2 are both R_x(q0) applied to a
    y-rotation).  So the foot spins at q0dot about x plus (q1dot + q2dot) about
    R_x(q0) y.
    """
    return (np.array([dq[0], 0.0, 0.0])
            + rot_x(q[0]) @ np.array([0.0, dq[1] + dq[2], 0.0]))


def ik_hip(leg, p, eps=1e-9):
    """Inverse kinematics from a foot position in the hip frame.

    Returns (q, ok).  ``ok`` is False if the target was outside the workspace
    and had to be clamped -- caller should treat that as a planner fault.
    """
    px, py, pz = p
    side = LEG_SIDE[leg]
    l1s = side * L1

    ok = True
    # --- abduction -------------------------------------------------------
    r_yz_sq = py * py + pz * pz
    inner = r_yz_sq - L1 * L1
    if inner < eps:
        inner = eps
        ok = False
    zp = -np.sqrt(inner)                      # foot is below the hip
    q0 = np.arctan2(pz, py) - np.arctan2(zp, l1s)
    q0 = np.arctan2(np.sin(q0), np.cos(q0))   # wrap

    # --- knee ------------------------------------------------------------
    r_sq = px * px + zp * zp
    cos_q2 = (r_sq - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
    if cos_q2 < -1.0 or cos_q2 > 1.0:
        ok = False
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)
    q2 = -np.arccos(cos_q2)                   # knee backwards

    # --- hip pitch -------------------------------------------------------
    a = L2 + L3 * np.cos(q2)
    b = L3 * np.sin(q2)
    q1 = np.arctan2(-px, -zp) - np.arctan2(b, a)
    q1 = np.arctan2(np.sin(q1), np.cos(q1))

    return np.array([q0, q1, q2]), ok


def ik_base(leg, p_base_frame):
    return ik_hip(leg, p_base_frame - HIP_OFFSET[leg])


def foot_positions_world(state_q, p_base, R):
    """All four feet in the world frame."""
    out = np.zeros((4, 3))
    for leg in range(4):
        out[leg] = p_base + R @ fk_base(leg, state_q[3 * leg:3 * leg + 3])
    return out
