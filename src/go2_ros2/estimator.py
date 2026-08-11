"""Floating-base state, which the low-level interface does not report.

The interface gives joint angles, joint velocities and an IMU; the MPC needs the
full 19/18 Pinocchio state. Attitude and body rate come from the IMU as-is. For
the rest the kinematics are evaluated with the base pinned at the origin but
rotated by the IMU attitude, so every foot placement is the base-to-foot vector
in world axes:

    height    z = foot_radius - mean_stance(p_foot_z)
    velocity  v = -mean_stance(v_foot)      (a stance foot is fixed in world)

x/y is the integral of that velocity and therefore drifts. That is tolerable
because the reference generator clamps its position target to +/-0.1 m of the
current position, so only relative position is ever used.
"""
import numpy as np
import pinocchio as pin

from .robot import LEGS


def _alpha(cutoff_hz, dt):
    """First-order low-pass coefficient for a sample period dt."""
    if cutoff_hz <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return float(dt / (tau + dt))


class LegOdometry:
    def __init__(self, model, cfg, nominal_height):
        self.model = model
        self.data = model.createData()
        self.foot_fids = [model.getFrameId(f"{leg}_foot_joint") for leg in LEGS]

        self.foot_radius = cfg.foot_radius
        self.vel_cutoff = cfg.vel_filter_hz
        self.height_cutoff = cfg.height_filter_hz

        self._nominal_height = nominal_height
        self.p_world = np.array([0.0, 0.0, nominal_height])
        self.v_world = np.zeros(3)
        self._started = False

    def update(self, q_joint, dq_joint, quat_xyzw, gyro_body, contact, dt):
        """-> (q_pin (19,), dq_pin (18,)); base linear velocity is body frame."""
        q_rel = np.concatenate([np.zeros(3), quat_xyzw, q_joint])
        dq_rel = np.concatenate([np.zeros(3), gyro_body, dq_joint])

        pin.forwardKinematics(self.model, self.data, q_rel, dq_rel)
        pin.updateFramePlacements(self.model, self.data)

        stance = [i for i in range(4) if contact[i]] or list(range(4))
        p_rel = np.array([self.data.oMf[self.foot_fids[i]].translation for i in stance])
        v_rel = np.array([
            pin.getFrameVelocity(self.model, self.data, self.foot_fids[i],
                                 pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).linear
            for i in stance])

        z_meas = self.foot_radius - float(np.mean(p_rel[:, 2]))
        v_meas = -np.mean(v_rel, axis=0)

        if not self._started:
            self._started = True
            self.p_world[2], self.v_world[:] = z_meas, v_meas
        else:
            self.v_world += _alpha(self.vel_cutoff, dt) * (v_meas - self.v_world)
            self.p_world[0:2] += self.v_world[0:2] * dt
            self.p_world[2] += _alpha(self.height_cutoff, dt) * (z_meas - self.p_world[2])

        return self.to_pinocchio(quat_xyzw, gyro_body, q_joint, dq_joint)

    def to_pinocchio(self, quat_xyzw, gyro_body, q_joint, dq_joint):
        qx, qy, qz, qw = quat_xyzw
        R = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
        return (np.concatenate([self.p_world, quat_xyzw, q_joint]),
                np.concatenate([R.T @ self.v_world, gyro_body, dq_joint]))

    def set_truth(self, pose, twist):
        """Adopt the simulator's base state. pose is world, twist is body frame
        (bullet_wrapper rotates both by R.T before publishing), which is already
        Pinocchio's free-flyer convention."""
        self._started = True
        self.p_world[:] = pose[0:3]
        qx, qy, qz, qw = pose[3:7]
        R = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
        self.v_world[:] = R @ twist[0:3]

    def warm_up(self, q_joint, dt):
        """One throwaway update so pinocchio does its first-call allocations off
        the control path -- cold, they cost far more than the steady state."""
        level = np.array([0.0, 0.0, 0.0, 1.0])
        self.update(q_joint, np.zeros(12), level, np.zeros(3), np.ones(4), dt)
        self._started = False
        self.p_world[:] = (0.0, 0.0, self._nominal_height)
        self.v_world[:] = 0.0
