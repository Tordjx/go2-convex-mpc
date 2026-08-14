"""Contact sequence state machine.

This is the part that stays hardcoded.  The *sequence* -- alternating diagonal
pairs -- and the duty structure are fixed here; only the phase *durations* are
adapted, and those come from the DCM QP.  That is exactly the scope of
switching-time optimisation: phases can stretch and squeeze, they cannot be
inserted, deleted or reordered.

States
------
STAND    all four feet in contact, no clock running
SWING_A  FL + RR in the air
SWING_B  FR + RL in the air
DS       short all-contact overlap between swing phases

The clock only advances in SWING_*/DS.  In STAND there is no phase to tick, so
"do not shuffle" is structural rather than a special case bolted on top.
"""

from enum import IntEnum
import numpy as np

from . import config as C


class Phase(IntEnum):
    STAND = 0
    SWING_A = 1
    DS = 2
    SWING_B = 3


class GaitScheduler:
    def __init__(self):
        self.phase = Phase.STAND
        self.t_phase = 0.0            # elapsed time in the current phase
        self.t_duration = C.T_STEP_NOM
        self.t_in_stand = C.STAND_DWELL
        self._next_swing = 0          # 0 -> pair A, 1 -> pair B

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    @property
    def swing_legs(self):
        if self.phase == Phase.SWING_A:
            return C.SWING_PAIRS[0]
        if self.phase == Phase.SWING_B:
            return C.SWING_PAIRS[1]
        return ()

    @property
    def next_swing_legs(self):
        return C.SWING_PAIRS[self._next_swing]

    def contact_now(self):
        c = np.ones(4, dtype=bool)
        for leg in self.swing_legs:
            c[leg] = False
        return c

    def swing_progress(self):
        if self.t_duration <= 1e-6:
            return 1.0
        return float(np.clip(self.t_phase / self.t_duration, 0.0, 1.0))

    def time_remaining(self):
        return max(self.t_duration - self.t_phase, 0.0)

    def can_retime(self):
        """After COMMIT_FRACTION the duration is frozen for this step.

        Khadiv's formulation re-solves every tick, but on hardware a tau that
        keeps moving late in the swing rewrites the MPC contact table mid
        horizon: the solution jumps, the warm start goes cold, forces chatter.
        Latching costs a little adaptivity and buys a lot of quiet.
        """
        return (self.phase in (Phase.SWING_A, Phase.SWING_B)
                and self.swing_progress() < C.COMMIT_FRACTION)

    # ------------------------------------------------------------------
    # transitions
    # ------------------------------------------------------------------
    def set_duration(self, t_new):
        if not self.can_retime():
            return
        t_new = float(np.clip(t_new, C.T_STEP_MIN, C.T_STEP_MAX))
        # never retime below what has already elapsed
        self.t_duration = max(t_new, self.t_phase + 0.02)

    def request_step(self):
        """Leave STAND on the next tick."""
        if self.phase == Phase.STAND and self.t_in_stand >= C.STAND_DWELL:
            self._begin(Phase.SWING_A if self._next_swing == 0 else Phase.SWING_B,
                        C.T_STEP_NOM)
            return True
        return False

    def _begin(self, phase, duration):
        self.phase = phase
        self.t_phase = 0.0
        self.t_duration = duration

    def step(self, dt, want_stand):
        """Advance the clock. Returns True on a phase change."""
        if self.phase == Phase.STAND:
            self.t_in_stand += dt
            return False

        self.t_phase += dt
        if self.t_phase < self.t_duration:
            return False

        # phase complete
        if self.phase in (Phase.SWING_A, Phase.SWING_B):
            self._next_swing = 1 - self._next_swing
            if want_stand:
                self._begin(Phase.STAND, 0.0)
                self.t_in_stand = 0.0
            else:
                self._begin(Phase.DS, C.T_DOUBLE)
        elif self.phase == Phase.DS:
            self._begin(Phase.SWING_A if self._next_swing == 0 else Phase.SWING_B,
                        C.T_STEP_NOM)
        return True

    # ------------------------------------------------------------------
    # horizon unrolling -- what the MPC actually consumes
    # ------------------------------------------------------------------
    def contact_table(self, n_knots, dt):
        """Binary contact schedule over the MPC horizon, shape (n_knots, 4).

        Beyond the current phase we extrapolate with nominal durations: only
        the imminent step is genuinely optimised, the rest gets replaced on the
        next tick anyway.
        """
        table = np.ones((n_knots, 4), dtype=bool)

        phase = self.phase
        t_left = self.time_remaining()
        nxt = self._next_swing
        t = 0.0

        for k in range(n_knots):
            while t >= t_left and phase != Phase.STAND:
                t -= t_left
                if phase in (Phase.SWING_A, Phase.SWING_B):
                    nxt = 1 - nxt
                    phase, t_left = Phase.DS, C.T_DOUBLE
                else:
                    phase = Phase.SWING_A if nxt == 0 else Phase.SWING_B
                    t_left = C.T_STEP_NOM

            if phase == Phase.SWING_A:
                table[k, list(C.SWING_PAIRS[0])] = False
            elif phase == Phase.SWING_B:
                table[k, list(C.SWING_PAIRS[1])] = False

            t += dt
        return table
