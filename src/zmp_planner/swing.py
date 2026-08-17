"""Swing foot trajectory.

Horizontal: quintic in normalised phase, so velocity *and* acceleration vanish
at both ends.  That matters more than it looks: a nonzero horizontal velocity
at touchdown is what turns a clean footfall into a scuff, and the interaction
with an adapted tau is exactly where the tuning gets fiddly -- a short step with
a tall apex asks for vertical velocities the leg cannot deliver.

Vertical: two-piece Bezier, up to the apex then down, with a small negative
velocity at touchdown so contact is made rather than approached asymptotically.

The whole thing is re-evaluated against the *current* target every tick, so a
foothold that moves mid-swing (before the commit fraction) is tracked smoothly
instead of causing a jump.
"""

import numpy as np

from . import config as C


def _quintic(s):
    """Position, velocity scale for a 0->1 quintic with zero end derivatives."""
    s = np.clip(s, 0.0, 1.0)
    p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    v = 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4
    return p, v


def _vertical(s, z0, z_apex, z_end, td_speed):
    """Two-piece profile with a controlled touchdown velocity."""
    s = np.clip(s, 0.0, 1.0)
    if s < 0.5:
        u = s / 0.5
        p, dp = _quintic(u)
        z = z0 + (z_apex - z0) * p
        dz = (z_apex - z0) * dp / 0.5
    else:
        u = (s - 0.5) / 0.5
        p, dp = _quintic(u)
        z = z_apex + (z_end - z_apex) * p
        dz = (z_end - z_apex) * dp / 0.5
        # blend in a constant descent near touchdown
        w = np.clip((u - 0.75) / 0.25, 0.0, 1.0)
        dz = (1 - w) * dz + w * (-td_speed)
    return z, dz


class SwingTrajectory:
    """One per leg. Reset at liftoff, queried every control tick."""

    def __init__(self):
        self.p_start = np.zeros(3)
        self.p_end = np.zeros(3)
        self.height = C.SWING_HEIGHT

    def start(self, p_start, p_end, height=None):
        self.p_start = np.asarray(p_start, dtype=float).copy()
        self.p_end = np.asarray(p_end, dtype=float).copy()
        self.height = C.SWING_HEIGHT if height is None else height

    def retarget(self, p_end):
        """Move the touchdown point without restarting the trajectory."""
        self.p_end = np.asarray(p_end, dtype=float).copy()

    def sample(self, s, duration):
        """Returns (position, velocity) in the world frame.

        ``s`` is normalised swing phase in [0, 1]; ``duration`` the current
        (possibly retimed) phase length, needed to scale velocities.
        """
        duration = max(duration, 1e-3)
        p, dp = _quintic(s)

        xy = self.p_start[:2] + (self.p_end[:2] - self.p_start[:2]) * p
        dxy = (self.p_end[:2] - self.p_start[:2]) * dp / duration

        z_apex = max(self.p_start[2], self.p_end[2]) + self.height
        # scale the touchdown speed with the step duration: a fast step should
        # not slam, a slow one should not float
        td_speed = np.clip(0.10 * C.T_STEP_NOM / duration, 0.04, 0.30)
        z, dz = _vertical(s, self.p_start[2], z_apex, self.p_end[2], td_speed)

        return (np.array([xy[0], xy[1], z]),
                np.array([dxy[0], dxy[1], dz / duration]))
