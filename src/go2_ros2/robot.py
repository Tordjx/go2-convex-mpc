"""Model loading and the joint/foot orderings shared across the package."""
import numpy as np

from convex_mpc.go2_robot_data import PinGo2Model

# URDF order throughout: FL, FR, RL, RR, each (hip, thigh, calf).
LEGS = ("FL", "FR", "RL", "RR")
LEG_SLICE = {leg: slice(3 * i, 3 * i + 3) for i, leg in enumerate(LEGS)}

# Unitree orders LowState.foot_force FR, FL, RR, RL.
UNITREE_FOOT_INDEX = [1, 0, 3, 2]

ROBOT_HZ = 500.0        # low-level rate, fixed by the interface


def resolve_urdf(spec):
    """'sim' -> unitree_description, 'bundled' -> this repo's, else a path."""
    if spec == "bundled":
        return None                       # PinGo2Model's own default
    if spec == "sim":
        from unitree_description import GO2_DESCRIPTION_URDF_PATH
        return GO2_DESCRIPTION_URDF_PATH
    return spec


def load_model(cfg):
    """A PinGo2Model with the configured URDF and rotor inertia."""
    return PinGo2Model(resolve_urdf(cfg.robot.urdf), armature=cfg.robot.armature)


def torque_limits(cfg):
    """(12,) per-joint clip, datasheet limits scaled by the safety factor."""
    return cfg.robot.safety_factor * np.tile(cfg.robot.torque_limits, 4)


def state_weights(cfg):
    """The 12 MPC state weights, stacked as [pos, rpy, vel, omega]."""
    w = cfg.mpc.weights
    return list(w.pos) + list(w.rpy) + list(w.vel) + list(w.omega)
