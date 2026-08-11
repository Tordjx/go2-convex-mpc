import numpy as np
from .go2_robot_data import PinGo2Model

# --------------------------------------------------------------------------------
# Gait Setting
# --------------------------------------------------------------------------------

PHASE_OFFSET = np.array([0.5, 0.0, 0.0, 0.5]).reshape(4)    # trotting gait
HEIGHT_SWING = 0.1 # Height of the swing leg trajectory apex


class Gait():
    def __init__(self, frequency_hz, duty, step_lead=1.0,
                 k_vel_x=0.4, k_vel_y=0.2, k_pos_x=0.1, k_pos_y=0.05,
                 swing_height=HEIGHT_SWING, foot_reach=0.6, schedule=None,
                 touchdown_early=0.0, stance_widen=0.0):
        self.gait_duty = duty
        self.gait_hz = frequency_hz

        self.gait_period = 1 / frequency_hz # Perioid
        self.stance_time = self.gait_duty * self.gait_period
        self.swing_time = (1-self.gait_duty) * self.gait_period

        # Raibert foot placement, all three terms of it.
        #
        # step_lead scales how far ahead of the hip the foot is planted for a
        # given commanded velocity. Raise it when the foot lands behind where the
        # body will be, which drags the support polygon backwards under a body
        # that has already moved on.
        #
        # k_vel_* is the velocity-error gain and deliberately pulls the foot
        # *backwards* when the robot is slower than commanded -- that is how a
        # Raibert step accelerates. Lowering it plants further forward at the
        # cost of weaker speed regulation.
        self.step_lead = step_lead
        self.k_vel_x, self.k_vel_y = k_vel_x, k_vel_y
        self.k_pos_x, self.k_pos_y = k_pos_x, k_pos_y
        self.swing_height = swing_height
        # Usable hip-to-foot distance. Thigh + calf is 0.213 + 0.213 = 0.426 m
        # straight, but the knee locks well before that. Every Raibert term is
        # summed with no bound, so without a clamp the planner routinely asks for
        # touchdowns outside the leg's workspace: the leg extends to its stop,
        # tracking error accumulates all swing, and the foot lands wherever it
        # happened to be.
        self.foot_reach = foot_reach
        # Fraction of the swing the reference clock leads the gait clock by.
        # The foot tracks its swing reference with a roughly constant delay
        # (actuation + measurement filtering + impedance response), so at the
        # stance flip it is still airborne and short of its target: stance
        # force then slams it down behind the planned support point. Leading
        # the clock cancels that delay -- the reference reaches the touchdown
        # target early and holds it there (eval_at clamps s to 1), giving the
        # impedance the tail of the swing to settle the foot on the target.
        # A time SHIFT, not a compression: path velocities are unchanged, so
        # it does not raise the acceleration demand the way shortening the
        # trajectory duration would.
        self.touchdown_early = touchdown_early
        # Lateral splay: each foot is planted this far OUTBOARD of its own hip
        # (so the track grows by twice this). The neutral touchdown sits
        # directly under the hip, which is the narrowest stance the robot can
        # stand in and leaves the roll axis nothing to work with -- the vertical
        # force asymmetry available to arrest a roll scales with the track.
        # Kept small: the offset is spent out of the same reach budget as the
        # Raibert terms (clamp_to_workspace still measures from the true hip),
        # and it costs hip abduction torque to hold all through stance.
        self.stance_widen = stance_widen

        # Speed-scheduled frequency. stride = v/f, so holding f = v/stride keeps
        # the step length constant. Phase is integrated rather than derived from
        # absolute time: with a varying period, mod(offset + t/period, 1) makes
        # the phase jump on every frequency change, teleporting feet between
        # stance and swing mid-step.
        self.schedule = schedule
        self.phase = 0.0
        self.standing = schedule is not None

    @property
    def scheduled(self):
        return self.schedule is not None

    @property
    def gait_time(self):
        """Time argument matching the current phase, for the time-based API."""
        return self.phase * self.gait_period

    def set_frequency(self, hz):
        self.gait_hz = hz
        self.gait_period = 1.0 / hz
        self.stance_time = self.gait_duty * self.gait_period
        self.swing_time = (1.0 - self.gait_duty) * self.gait_period

    def target_hz(self, x_vel, y_vel, yaw_rate,
                  meas_x_vel=0.0, meas_y_vel=0.0, meas_yaw_rate=0.0):
        """Frequency that keeps every axis at its own step length.

        Whether to step at all is decided on the LARGER of command and
        measurement, the cadence on the SMALLER:

        - the stand gate has to see the measurement, because the command can
          fall to zero within one slew step and the body cannot. Stepping is
          what brakes it, so freezing on the command alone plants four legs
          under a body still travelling at speed and it trips over them. It
          also makes a standing robot step out of a shove.
        - the cadence follows the slower of intent and reality, so cadence
          never runs ahead of the ground speed that is actually there:
          accelerating from a stop it stays low until the body catches up, and
          braking it drops to min_hz rather than spinning up on a speed that is
          on its way out.

        Turning counts as ground speed: a foot at yaw_radius sweeps
        |yaw_rate| * radius during stance, in the same units as a stride.
        Returns 0.0 to request a stand (all four feet down); any other return
        means walk, so it is floored at min_hz rather than colliding with that
        sentinel. Unscheduled gaits keep their fixed frequency.
        """
        cfg = self.schedule
        if cfg is None:
            return self.gait_hz

        yaw_r = cfg["yaw_radius"]
        ground = (float(np.hypot(max(abs(x_vel), abs(meas_x_vel)),
                                 max(abs(y_vel), abs(meas_y_vel))))
                  + max(abs(yaw_rate), abs(meas_yaw_rate)) * yaw_r)
        if ground < cfg["stand_below"]:
            return 0.0

        vx = min(abs(x_vel), abs(meas_x_vel))
        vy = min(abs(y_vel), abs(meas_y_vel))
        v_yaw = min(abs(yaw_rate), abs(meas_yaw_rate)) * yaw_r
        rate = max((vx + v_yaw) / cfg["stride"], vy / cfg["stride_lateral"])
        return max(rate, cfg["min_hz"])

    def step(self, dt, target_hz):
        """Advance the phase by dt at a commanded frequency.

        target_hz <= 0 means stand: the gait freezes with all four feet down and
        the robot balances, rather than trotting in place. Otherwise the value is
        clamped to [min_hz, max_hz] and approached at a bounded rate.
        """
        cfg = self.schedule
        if cfg is None:
            return
        if target_hz <= 0.0:
            self.standing = True
            self.phase = 0.0            # resume from a clean diagonal
            return

        self.standing = False
        target = float(np.clip(target_hz, cfg["min_hz"], cfg["max_hz"]))
        # Rate-limit: gait_time is phase*period, so a step change in period would
        # jump the leg controller's swing clock. Slewing makes it a smooth warp.
        limit = cfg["slew_hz_per_s"] * dt
        self.set_frequency(self.gait_hz + float(np.clip(target - self.gait_hz, -limit, limit)))
        self.phase = (self.phase + dt * self.gait_hz) % 1.0

    def nominal_touchdown_world(self, hip_offset, hip_pos_world, R_z):
        """Where the foot goes with no velocity command: under the hip, splayed.

        Outward is away from the body centreline, which the sign of the hip's
        own y offset gives for any leg. Rotated by yaw like every other
        placement term, so the splay stays body-relative through a turn.
        """
        if self.stance_widen == 0.0:
            return [hip_pos_world[0], hip_pos_world[1], 0.02]
        splay = R_z @ np.array([0.0, np.sign(hip_offset[1]) * self.stance_widen, 0.0])
        return [hip_pos_world[0] + splay[0], hip_pos_world[1] + splay[1], 0.02]

    def clamp_to_workspace(self, touchdown, hip_world, base_height):
        """Pull a touchdown back inside the leg's reachable workspace.

        Bounds the sum of all the placement terms at once, which is the only
        thing that can -- tuning each term so their total happens to stay legal
        is not achievable.
        """
        drop = max(base_height - touchdown[2], 0.05)        # hip above the foot
        radial_max = np.sqrt(max(self.foot_reach**2 - drop**2, 1e-4))
        offset = touchdown[0:2] - hip_world[0:2]
        radius = float(np.linalg.norm(offset))
        if radius > radial_max:
            touchdown = np.array(touchdown, dtype=float)
            touchdown[0:2] = hip_world[0:2] + offset * (radial_max / radius)
        return touchdown

    def compute_current_mask(self, time):

        mask = self.compute_contact_table(time, 0, 1)
        return mask
    
    def compute_contact_table(self, t0: float, dt: float, N: int) -> np.ndarray:
        if self.standing:
            return np.ones((4, N), dtype=np.int32)

        # times: (N,)
        t = t0 + np.arange(N) * dt
        t = t + dt/2

        # phases: (4,N)
        phases = np.mod(PHASE_OFFSET[:, None] + t[None, :] / self.gait_period, 1.0)

        # mask: (4,N) with 1=stance, 0=swing
        contact_table = (phases < self.gait_duty).astype(np.int32)
        return contact_table        
    

    def compute_touchdown_world_for_traj_purpose_only(self, go2:PinGo2Model, leg:str):
        base_pos = go2.current_config.base_pos
        base_vel = go2.current_config.base_vel
        R_z = go2.R_z
        yaw_rate = go2.yaw_rate_des_world

        hip_offset = go2.get_hip_offset(leg)
        body_pos = np.array([base_pos[0], base_pos[1], 0])
        hip_pos_world = body_pos + R_z @ hip_offset

        t_swing = self.swing_time
        t_stance = self.stance_time

        # We are planning at takeoff
        T = t_swing + 0.5*t_stance
        pred_time = self.step_lead * T / 2.0

        pos_norminal_term = self.nominal_touchdown_world(hip_offset, hip_pos_world, R_z)
        pos_drift_term = [base_vel[0] * pred_time, base_vel[1] * pred_time, 0]

        dtheta = yaw_rate * pred_time
        center_xy = np.array([base_pos[0], base_pos[1]])  # or base_pos[0:2]
        r_xy = np.array([pos_norminal_term[0], pos_norminal_term[1]]) - center_xy

        rotation_correction_term = np.array([
                                -dtheta * r_xy[1],
                                dtheta * r_xy[0],
                                0.0
                                ])
        pos_touchdown_world = (np.array(pos_norminal_term)
                                + np.array(pos_drift_term)
                                + np.array(rotation_correction_term)
                                )
        pos_touchdown_world = self.clamp_to_workspace(
            pos_touchdown_world, hip_pos_world, base_pos[2])

        return pos_touchdown_world
    

    def compute_swing_traj_and_touchdown(self, go2:PinGo2Model, leg:str):

        # This function should only be called the moment the foot takes off
        base_pos = go2.current_config.base_pos
        pos_com_world = go2.pos_com_world

        vel_com_world = go2.vel_com_world
        R_z = go2.R_z
        yaw_rate = go2.yaw_rate_des_world

        hip_offset = go2.get_hip_offset(leg)
        [foot_pos, foot_vel] = go2.get_single_foot_state_in_world(leg)
        body_pos = np.array([base_pos[0], base_pos[1], 0])


        hip_pos_world = body_pos + R_z @ hip_offset

        x_vel_des = go2.x_vel_des_world
        y_vel_des = go2.y_vel_des_world
        x_pos_des = go2.x_pos_des_world
        y_pos_des = go2.y_pos_des_world

        t_swing = self.swing_time
        t_stance = self.stance_time

        T = t_swing + 0.5*t_stance
        pred_time = self.step_lead * T / 2.0

        # Forward (x) direction
        k_v_x = self.k_vel_x * T
        k_p_x = self.k_pos_x

        # Lateral (y) direction – usually weaker
        k_v_y = self.k_vel_y * T
        k_p_y = self.k_pos_y

        pos_norminal_term = self.nominal_touchdown_world(hip_offset, hip_pos_world, R_z)
        pos_drift_term = [x_vel_des * pred_time, y_vel_des * pred_time, 0]
        pos_correction_term = [k_p_x * (pos_com_world[0] - x_pos_des), k_p_y * (pos_com_world[1] - y_pos_des), 0]
        vel_correction_term = [k_v_x * (vel_com_world[0] - x_vel_des), k_v_y * (vel_com_world[1] - y_vel_des), 0]
        
        dtheta = yaw_rate * pred_time
        center_xy = np.array([base_pos[0], base_pos[1]])  # or base_pos[0:2]
        r_xy = np.array([pos_norminal_term[0], pos_norminal_term[1]]) - center_xy

        rotation_correction_term = np.array([
                                -dtheta * r_xy[1],
                                dtheta * r_xy[0],
                                0.0
                                ])
    
        pos_touchdown_world = (np.array(pos_norminal_term)
                                + np.array(pos_drift_term)
                                + np.array(pos_correction_term)
                                + np.array(vel_correction_term)
                                + np.array(rotation_correction_term)
                                )
        pos_touchdown_world = self.clamp_to_workspace(
            pos_touchdown_world, hip_pos_world, base_pos[2])

        base_eval = self.make_swing_trajectory(foot_pos, pos_touchdown_world, t_swing, h_sw=self.swing_height)
        lead = self.touchdown_early * t_swing
        pos_foot_traj_eval_at_world = lambda t, _f=base_eval, _l=lead: _f(t + _l)
        return pos_foot_traj_eval_at_world, pos_touchdown_world


    def make_swing_trajectory(self, p0, pf, t_swing, h_sw):

        p0 = np.asarray(p0, dtype=float)
        pf = np.asarray(pf, dtype=float)
        T = float(t_swing)
        dp = pf - p0

        def eval_at(t):
            # phase s in [0,1]
            s = np.clip(t / T, 0.0, 1.0)

            # Minimum-jerk basis and its derivatives
            mj   = 10*s**3 - 15*s**4 + 6*s**5
            dmj  = 30*s**2 - 60*s**3 + 30*s**4           # d(mj)/ds
            d2mj = 60*s    - 180*s**2 + 120*s**3         # d^2(mj)/ds^2

            # Base (x,y,z) trajectory
            p = p0 + dp * mj
            v = (dp * dmj) / T
            a = (dp * d2mj) / (T**2)

            # Optional smooth z-bump: b(s)=64*s^3*(1-s)^3, with zero vel/acc at ends
            if h_sw != 0.0:
                b    = 64 * s**3 * (1 - s)**3
                db   = 192 * s**2 * (1 - s)**2 * (1 - 2*s)           # db/ds
                d2b  = 192 * ( 2*s*(1 - s)**2*(1 - 2*s)
                            - 2*s**2*(1 - s)*(1 - 2*s)
                            - 2*s**2*(1 - s)**2 )                  # d^2b/ds^2

                p[2] += h_sw * b
                v[2] += h_sw * db / T
                a[2] += h_sw * d2b / (T**2)

            return p, v, a

        return eval_at
    


