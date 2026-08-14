"""Floating-base state, which the low-level interface does not report.

The interface gives joint angles, joint velocities and an IMU.  The planner
needs a CoM position and velocity -- without a velocity there is no DCM, hence
no planner at all.  ``go2_odometry``'s invariant EKF would supply it, but it is
not installed here, so the same estimate is rebuilt from the package's own
closed-form kinematics:

    height    z = foot_radius - mean_stance(p_foot_z)
    velocity  v = -mean_stance(v_foot)      (a stance foot is fixed in world)

with every foot expressed relative to the base but in world axes -- the base is
pinned at the origin and rotated by the IMU attitude.  x/y is the integral of
that velocity and therefore drifts; only relative position is ever used (the
DCM is measured against the feet, which drift with it).

Using this package's FK rather than Pinocchio's is deliberate: the same
kinematics that place the feet also estimate the base, so an error in them
shows up as a fall in simulation instead of being masked by a second model.
"""

import numpy as np

from . import config as C
from . import kinematics as K


def _alpha(cutoff_hz, dt):
    """First-order low-pass coefficient for a sample period dt."""
    if cutoff_hz <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return float(dt / (tau + dt))


class LegOdometry:
    """Base pose and twist in the world frame, all of it in world axes."""

    def __init__(self):
        self.p_world = np.array([0.0, 0.0, C.BODY_HEIGHT])
        self.v_world = np.zeros(3)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.w_world = np.zeros(3)
        self._started = False

    # ------------------------------------------------------------------
    def update(self, q, dq, quat, gyro_body, contact, dt):
        """One estimator tick.  ``contact`` is the 4-vector of stance flags."""
        R = K.quat_to_rot(quat)
        self.quat = np.asarray(quat, dtype=float).copy()
        self.w_world = R @ np.asarray(gyro_body, dtype=float)

        # The point that is actually stationary under a non-slipping foot is the
        # CONTACT point, FOOT_RADIUS below the ankle -- not the ankle itself,
        # which is what the forward kinematics give.  Solving as if the ankle
        # were pinned biases the base velocity by omega_foot x r, and omega_foot
        # is large during a trot: the body pitches and the knee swings through
        # touchdown, so a few rad/s over a 22 mm radius is several cm/s of
        # standing bias.  That bias goes straight into the DCM (xi = p + v/w)
        # and out again as a foothold offset every single step, which is drift.
        d_contact = np.array([0.0, 0.0, -C.FOOT_RADIUS])
        p_rel = np.zeros((4, 3))
        v_rel = np.zeros((4, 3))
        for leg in range(4):
            sl = slice(3 * leg, 3 * leg + 3)
            p_rel[leg] = R @ K.fk_base(leg, q[sl])
            # d/dt (R p_base_frame) = w x (R p) + R J dq
            v_rel[leg] = (np.cross(self.w_world, p_rel[leg])
                          + R @ (K.jacobian_hip(leg, q[sl]) @ dq[sl]))
            # ...then carry it from the ankle down to the contact point.
            w_foot = self.w_world + R @ K.foot_angular_velocity_base(leg, q[sl], dq[sl])
            v_rel[leg] += np.cross(w_foot, d_contact)

        stance = [i for i in range(4) if contact[i]] or list(range(4))
        z_meas = C.FOOT_RADIUS - float(np.mean(p_rel[stance, 2]))
        v_meas = -np.mean(v_rel[stance], axis=0)

        if not self._started:
            self._started = True
            self.p_world[2] = z_meas
            self.v_world[:] = v_meas
        else:
            self.v_world += _alpha(C.VEL_FILTER_HZ, dt) * (v_meas - self.v_world)
            self.p_world[0:2] += self.v_world[0:2] * dt
            self.p_world[2] += _alpha(C.HEIGHT_FILTER_HZ, dt) * (z_meas - self.p_world[2])

    # ------------------------------------------------------------------
    def set_truth(self, pose, twist):
        """Adopt the simulator's base state.

        ``pose`` is world, ``twist`` is the body-frame twist that
        nav_msgs/Odometry carries, so both angular and linear parts are rotated
        into world axes here.
        """
        self._started = True
        self.p_world[:] = pose[0:3]
        self.quat = np.asarray(pose[3:7], dtype=float).copy()
        R = K.quat_to_rot(self.quat)
        self.v_world[:] = R @ twist[0:3]
        self.w_world[:] = R @ twist[3:6]

    # ------------------------------------------------------------------
    def write_to(self, state, t):
        """Fill a config.RobotState with the current estimate."""
        state.t = t
        state.p_base = self.p_world.copy()
        state.quat = self.quat.copy()
        state.v_base = self.v_world.copy()
        state.w_base = self.w_world.copy()
        state.odom_stamp = t
