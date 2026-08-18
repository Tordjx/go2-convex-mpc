"""Full locomotion controller for the Go2, on top of
``unitree_control_interface``.

Architecture (two rates, one process, ONE thread)
-------------------------------------------------

    500 Hz  sensor callback           200 Hz  planning timer
    ------------------------------    ---------------------------------
    send the previous tick's command  DCM QP   -> foothold u, timing tau
    read q, dq, IMU -> base state     unroll   -> contact table over N
    advance the gait clock            SRBD QP  -> ground reaction forces
    per-leg torque / impedance map

The planning timer never touches the actuators and the sensor callback never
solves a QP; they meet at one mutex-protected struct.  The command sent at the
top of each tick carries the *previous* tick's torques, because the watchdog
only cares that /lowcmd keeps arriving and computing first would put this
tick's cost inside its gap budget.

Both callbacks run in a *single* executor thread.  Handing the planner its own
thread is the obvious design and it does not work: with two 500 Hz LowState
subscriptions (the interface's and this node's) plus a numpy-heavy QP, the
GIL thrashes badly enough that the control callback measured 1134 ms between
commands against 7 ms single-threaded.  The lock is still needed -- the planner
mutates the shared struct across await points -- but the concurrency it guards
is cooperative, not parallel.

The cost of one thread is that a planning tick blocks the command loop for as
long as it takes, so the planner has to be cheap enough to hide inside the
watchdog's gap tolerance -- n_fail=2 at 100 Hz on the real robot, i.e. 20 ms.
It is: a 4-knot horizon puts the SRBD QP at 48 variables and ~0.3 ms, the DCM
QP at ~0.1 ms, so a whole planning tick costs well under a millisecond.  That
is what made a single process viable on hardware; an earlier 12-knot horizon at
50 Hz cost 25-90 ms per tick and could only ever run in simulation, against the
250 ms budget NFAIL=25 buys.  If you lengthen the horizon again, check `gap` in
the status line before trusting it on the robot.

Teleoperation is :mod:`zmp_planner.teleop`: a joystick or the terminal keyboard
writes slew-limited setpoints, the unlock button hands the robot over, and the
reset button puts simulator and controller back to their start state.
``/cmd_vel`` is accepted too, for scripted runs.

Prerequisites at runtime:
  * ``ros2 run unitree_control_interface shutdown_sportsmode.py`` (real robot)
  * ``ros2 run unitree_control_interface watchdog_node.py ...``

The interface gives joints and an IMU only.  The floating base comes from
:mod:`zmp_planner.estimator` -- without it there is no CoM velocity, hence no
DCM, hence no planner at all.
"""

import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, Float32MultiArray
from unitree_go.msg import LowState

from unitree_control_interface_py import Go2ControlInterface

from . import config as C
from . import kinematics as K
from . import teleop
from .config import limit_motion_demand
from .convex_mpc import ConvexMpc, build_reference
from .dcm_planner import DcmStepPlanner
from .estimator import LegOdometry
from .gait import GaitScheduler, Phase
from .swing import SwingTrajectory

ROBOT_HZ = 500.0                # low-level rate, fixed by the interface
# Unitree orders LowState.foot_force FR, FL, RR, RL; this package is FL, FR,
# RL, RR throughout (URDF order, which is what the interface hands us).
UNITREE_FOOT_INDEX = [1, 0, 3, 2]


def apply_teleop_limits():
    """Make config.py the single source of truth for the operator envelope.

    teleop.py keeps its limits as module-level constants and reads them at call
    time, so assigning them here re-scales the sticks without forking the
    module.  Without this the pad scales to teleop's limits and is then clipped
    to config's, so whichever is smaller silently wins -- a yaw stick that
    saturates at 40 % deflection, or a VY_MAX that never bites.
    """
    teleop.X_VEL_LIM = C.VX_MAX
    teleop.Y_VEL_LIM = C.VY_MAX
    teleop.YAW_RATE_LIM = C.WZ_MAX
    teleop.Z_POS_MIN = C.HEIGHT_MIN
    teleop.Z_POS_MAX = C.HEIGHT_MAX
    teleop.Z_POS_NOMINAL = C.BODY_HEIGHT
    teleop.Z_VEL_LIM = C.Z_VEL_MAX
    teleop.ROLL_RATE_LIM = C.ROLL_RATE_MAX
    teleop.PITCH_RATE_LIM = C.PITCH_RATE_MAX
    teleop.X_VEL_RATE = C.VX_SLEW
    teleop.Y_VEL_RATE = C.VY_SLEW
    teleop.YAW_RATE_RATE = C.WZ_SLEW
    teleop.Z_POS_RATE = C.HEIGHT_SLEW
    # Keyboard increments: ten presses from neutral to full scale, so the key
    # map keeps working when the limits move.
    teleop.X_VEL_STEP = C.VX_MAX / 10.0
    teleop.Y_VEL_STEP = C.VY_MAX / 10.0
    teleop.YAW_RATE_STEP = C.WZ_MAX / 10.0


class Go2Locomotion(Node):

    def __init__(self, opts):
        super().__init__("zmp_planner")
        self.opts = opts
        self.sim = opts.sim

        # ---- components -------------------------------------------------
        self.gait = GaitScheduler()
        self.planner = DcmStepPlanner()
        self.mpc = ConvexMpc()
        self.swings = [SwingTrajectory() for _ in range(4)]
        self.estimator = LegOdometry()

        # ---- shared state ------------------------------------------------
        self.lock = threading.Lock()
        self.state = C.RobotState()
        self.cmd = C.CommandInput()
        # Seeded with the gravity split rather than zero: the first control
        # ticks after handover run before the planning timer has ever fired,
        # and zero force there is a collapse.
        self.forces = ConvexMpc._gravity_fallback(np.ones(4, dtype=bool))
        self.footholds = {}                     # leg -> world xyz target
        self.contact_blend = np.ones(4)         # 1 = stance, 0 = swing
        self.terrain_z = None   # None until the first contact sample
        self.want_stand = True
        self.have_state = False
        self.margin = 0.0
        self.solve_ms = 0.0
        self.mpc_fail = 0
        self.mpc_iter = 0
        self.dcm_iter = 0
        # Watchdog budget diagnostics, reset on every status print.  gap is the
        # wall time between consecutive /lowstate callbacks (i.e. between
        # commands, which is what the watchdog counts); busy is the time this
        # node spends inside one.  gap >> busy means the plant is late, gap ~=
        # busy means the planning thread is starving the command loop.
        self.gap_ms_max = 0.0
        self.busy_ms_max = 0.0
        self._t_wall_prev = None

        # ---- loop state ---------------------------------------------------
        self.tick = 0
        self.t_prev = None
        self.walking = False                    # gait clock running
        self.estopped = False
        self.fault = None
        self.settled_ticks = 0
        self.q_meas = C.Q_STAND.copy()
        self.imu_quat = None                    # xyzw
        self.imu_gyro = np.zeros(3)
        self.foot_force = np.zeros(4)
        self.truth = None                       # (pose(7), twist(6)) in sim
        self._hold_cmd = (C.Q_STAND, np.zeros(12), np.zeros(12),
                          np.full(12, C.HOLD_KP), np.full(12, C.HOLD_KD))
        self._leg_cmd = self._hold_cmd

        # ---- teleop --------------------------------------------------------
        apply_teleop_limits()                   # before any device is built
        self.teleop_cmd = teleop.TeleopCmd()
        self.teleop_cmd.z_pos = self.teleop_cmd.z_pos_set = C.BODY_HEIGHT
        self.device = self._make_input()

        # ---- ROS plumbing -------------------------------------------------
        # No explicit callback groups: everything shares the node's default
        # mutually-exclusive group and one executor thread (see the docstring).
        self.create_subscription(Twist, "/cmd_vel", self._cmd_vel_cb, 10)
        self.create_subscription(LowState, "lowstate", self._lowstate_cb, 10)
        self.create_subscription(Empty, "unlock_ctrl", self._unlock_cb, 1)
        self.create_subscription(Empty, "reset_ctrl", self._reset_cb, 1)
        if self.sim and C.STATE_SOURCE == "truth":
            self.create_subscription(Odometry, "/odometry/filtered",
                                     self._truth_cb, 10)
        self.debug_pub = self.create_publisher(Float32MultiArray, "~/debug", 10)
        self._reset_pub = self.create_publisher(Empty, "/reset", 1) if self.sim else None

        self.robot_if = Go2ControlInterface(
            self, joints_filter_fq_default=C.JOINT_FILTER_HZ)
        self.robot_if.register_callback(self._control_cb)

        self.create_timer(1.0 / C.MPC_RATE, self._planning_cb)
        self.create_timer(1.0 / 50.0, self._poll_input)
        self.create_timer(0.5, self._print_status)

        self.get_logger().info(
            f"mpc {C.MPC_RATE:.0f} Hz, horizon {self.mpc.N} x {self.mpc.dt * 1e3:.0f} ms | "
            f"control {C.CONTROL_RATE:.0f} Hz | state {C.STATE_SOURCE} | "
            f"clock {'ticks' if self._tick_clock else 'wall'} | input {self.device.name}")
        if self.sim and opts.reset_on_start:
            self._reset_sim()
        self.robot_if.start_async(list(C.Q_STAND))
        self.get_logger().info("moving to start configuration...")

    # ==================================================================
    # setup helpers
    # ==================================================================
    def _make_input(self):
        device = teleop.make_input(
            self.opts.input, self.teleop_cmd, self.opts.joystick_path,
            self.opts.joystick_name, keyboard_cls=teleop.TerminalKeyboardInput,
            unlock_button=self.opts.unlock_button)
        if isinstance(device, teleop.TerminalKeyboardInput):
            try:
                device.start()
            except RuntimeError as exc:         # not a tty
                self.get_logger().warn(f"{exc}; unlock with /unlock_ctrl instead")
                return teleop.NullInput(self.teleop_cmd)
        return device

    @property
    def _tick_clock(self):
        """The simulator advances a fixed 1/500 s per message whatever the wall
        clock does, so counting ticks IS simulated time.  Using the wall clock
        would run the gait ahead of the physics."""
        return self.sim and self.opts.clock == "ticks"

    @property
    def _auto_unlock(self):
        return self.opts.auto_unlock == "always" or (
            self.opts.auto_unlock == "sim" and self.sim)

    # ==================================================================
    # subscriptions
    # ==================================================================
    def _lowstate_cb(self, msg):
        w, x, y, z = msg.imu_state.quaternion        # unitree packs w first
        self.imu_quat = np.array([x, y, z, w], dtype=float)
        self.imu_gyro = np.array(msg.imu_state.gyroscope, dtype=float)
        self.foot_force = np.array([msg.foot_force[i] for i in UNITREE_FOOT_INDEX],
                                   dtype=float)

    def _truth_cb(self, msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.truth = (np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w]),
                      np.array([v.x, v.y, v.z, w.x, w.y, w.z]))

    def _cmd_vel_cb(self, msg):
        """Scripted commands, for runs with no operator at the pad.  They land
        on the teleop setpoints so both paths get the same slew limiting."""
        c = self.teleop_cmd
        c.x_vel_set = float(np.clip(msg.linear.x, -C.VX_MAX, C.VX_MAX))
        c.y_vel_set = float(np.clip(msg.linear.y, -C.VY_MAX, C.VY_MAX))
        c.yaw_rate_set = float(np.clip(msg.angular.z, -C.WZ_MAX, C.WZ_MAX))

    def _unlock_cb(self, _msg):
        self.teleop_cmd.unlock_requested = True

    def _reset_cb(self, _msg):
        self.teleop_cmd.reset_requested = True

    # ==================================================================
    # 50 Hz: planner + MPC
    # ==================================================================
    def _planning_cb(self):
        with self.lock:
            if not self.have_state or self.estopped or not self.walking:
                return
            s = C.RobotState(**vars(self.state))
            cmd = C.CommandInput(**vars(self.cmd))
            phase = self.gait.phase
            swing_legs = self.gait.swing_legs
            next_legs = self.gait.next_swing_legs
            t_elapsed = self.gait.t_phase if swing_legs else 0.0
            t_touchdown = self.gait.time_to_touchdown()
            t_step_ref = self.gait.step_duration_ref()
            can_retime = self.gait.can_retime()

        t0 = time.perf_counter()
        R = K.quat_to_rot(s.quat)
        rpy = K.rot_to_rpy(R)
        yaw = rpy[2]
        feet_w = K.foot_positions_world(s.q, s.p_base, R)

        # SRBD treats the base as the CoM: on the Go2 the offset is ~2 cm and
        # constant enough that folding it into the reference height is fine.
        p_com = s.p_base
        v_com = s.v_base

        contact_now = np.ones(4, dtype=bool)
        for leg in swing_legs:
            contact_now[leg] = False

        # Low-pass the ground height.  It is sampled from whichever feet are
        # down, i.e. a different diagonal PAIR every step, so per-foot height
        # error would otherwise drive the height reference as a square wave at
        # the step frequency.  Terrain itself changes slowly; the contact
        # schedule does not.
        terrain_meas = (float(np.mean(feet_w[contact_now, 2]))
                        if contact_now.any() else self.terrain_z)
        if terrain_meas is None:            # no contact and nothing learnt yet
            terrain_meas = p_com[2] - cmd.height
        if self.terrain_z is None:
            terrain_z = terrain_meas
        else:
            a = 1.0 - np.exp(-2.0 * np.pi * C.TERRAIN_FILTER_HZ / C.MPC_RATE)
            terrain_z = self.terrain_z + a * (terrain_meas - self.terrain_z)

        # ---- stand / walk decision ---------------------------------------
        margin = self.planner.dcm_margin(p_com[:2], v_com[:2],
                                         feet_w[:, :2], contact_now)
        # "if I put all four down now, would the DCM be inside?" -- the current
        # diagonal support is a segment and almost always gives a negative
        # margin, so it is the wrong polygon to ask about stopping.
        margin_stand = self.planner.margin_ahead(p_com[:2], v_com[:2],
                                                 feet_w[:, :2],
                                                 np.ones(4, dtype=bool),
                                                 C.DCM_LOOKAHEAD)
        want_stand = cmd.is_idle() and margin_stand > C.DCM_MARGIN_STAND
        should_step = (not cmd.is_idle()) or margin_stand < C.DCM_MARGIN_STEP

        # ---- DCM QP: where and when --------------------------------------
        planning_legs = swing_legs if swing_legs else next_legs
        u_0 = (feet_w[contact_now, :2].mean(axis=0) if contact_now.any()
               else p_com[:2])

        u, T, info = self.planner.solve(
            p_com[:2], v_com[:2], u_0, yaw, cmd, planning_legs, t_elapsed,
            t_touchdown, wz_meas=s.w_base[2], t_step=t_step_ref)

        targets = self.planner.split_virtual_foot(u, yaw, planning_legs,
                                                  height=terrain_z, wz=cmd.wz,
                                                  t_touchdown=t_touchdown)

        # ---- predicted footholds over the horizon -------------------------
        contact_table = self.gait.contact_table(self.mpc.N, self.mpc.dt)
        r_traj = self._predict_feet(feet_w, targets, contact_table,
                                    p_com, cmd, yaw, terrain_z)

        # ---- SRBD QP: how hard --------------------------------------------
        x0 = np.concatenate((rpy, p_com, s.w_base, v_com, [-C.GRAVITY]))
        x_ref, yaw_traj = build_reference(p_com, cmd, yaw,
                                          self.mpc.N, self.mpc.dt)
        x_ref[:, 5] = terrain_z + cmd.height
        forces, ok = self.mpc.solve(x0, x_ref, yaw_traj, r_traj, contact_table)
        solve_ms = (time.perf_counter() - t0) * 1e3

        with self.lock:
            self.forces = forces
            self.footholds = targets
            self.terrain_z = terrain_z
            self.want_stand = want_stand
            self.margin = margin
            self.solve_ms = solve_ms
            self.mpc_iter = self.mpc.iterations
            self.dcm_iter = self.planner.iterations
            if can_retime and info.get("ok", False):
                self.gait.set_duration(T)
            if phase == Phase.STAND and should_step:
                if self.gait.request_step():
                    self._arm_swings(feet_w, targets)
        if not ok:
            self.mpc_fail += 1
            self.get_logger().warn("MPC solve failed, gravity fallback",
                                   throttle_duration_sec=1.0)

        self._publish_debug(margin, info, forces)

    # ------------------------------------------------------------------
    def _predict_feet(self, feet_w, targets, contact_table, p_com, cmd, yaw,
                      terrain_z):
        """r_traj[k, leg] = predicted foot position minus CoM position.

        Stance feet are world-fixed while they stay in contact.  A foot that
        lifts and lands within the horizon jumps to its planned touchdown.
        Beyond that we extrapolate with the hip-nominal position advanced by
        the command, which is crude but only affects the far end of the
        horizon.
        """
        N, dt = self.mpc.N, self.mpc.dt
        r = np.zeros((N, 4, 3))
        current = feet_w.copy()
        landed = np.zeros(4, dtype=bool)
        Rz = K.rot_z(yaw)
        v_world = Rz[:2, :2] @ np.array([cmd.vx, cmd.vy])

        # THE ADVANCE GOES AT THE END OF THE LOOP, AND THE OFF-BY-ONE IS NOT
        # COSMETIC.  r_traj[k] parameterises A_k/B_k, which linearise the
        # dynamics at the START of interval k -- X[0] = A_0 x0 + B_0 u_0, so
        # r[0] is the moment arm at t = 0, about the CoM the robot has NOW.
        # Advancing first made r[0] the moment arm about a CoM one knot (50 ms)
        # in the future, i.e. every first-knot moment was computed about a point
        # v * MPC_DT away in the direction of travel.
        #
        # That is a constant model bias proportional to the COMMANDED velocity
        # (1.5 cm at 0.3 m/s, ~2.4 Nm against the body weight), and an MPC with
        # no integral action answers a constant bias with a constant offset: the
        # body settled into a steady bank INTO the direction of travel, +8.1 deg
        # of roll at vy 0.3 and -13.9 deg of pitch at vx 0.7, and it held there
        # while the QP predicted every tick that it was about to level out.
        #
        # It read as "lateral does not work" because roll is where it hurts --
        # INERTIA is [0.079, 0.209, 0.226], so roll deflects ~2.6x per unit
        # moment, and a trot's diagonal support gives roll no base to push
        # against.  Pitch absorbed the same bug as a nose-down trim.  The tell
        # was that a PUSH behaved perfectly: a push does not set cmd, so p_pred
        # never ran away and the bias was not there.
        #
        # Fixing it: roll 8.14 -> -0.39 deg at vy 0.3, pitch -19.63 -> -0.02 at
        # vx 1.0, and speed tracking improves with it (vx 1.0 achieved 0.843 ->
        # 1.026).  Note build_reference advancing BEFORE it assigns is correct
        # and must stay: x_ref[k] is the reference for X[k], the state at
        # t = (k+1) dt.  The two loops legitimately differ by one knot.
        p_pred = p_com.copy()
        for k in range(N):
            for leg in range(4):
                if contact_table[k, leg]:
                    touchdown = k > 0 and not contact_table[k - 1, leg]
                    if touchdown and not landed[leg] and leg in targets:
                        current[leg] = targets[leg]
                        landed[leg] = True
                    elif touchdown and landed[leg]:
                        # a second landing inside the horizon: nominal foothold
                        hip = p_pred + Rz @ C.FOOT_NOMINAL[leg]
                        current[leg] = np.array([hip[0], hip[1], terrain_z])
                r[k, leg] = current[leg] - p_pred
            p_pred = p_pred + np.array([v_world[0], v_world[1], 0.0]) * dt
        return r

    # ------------------------------------------------------------------
    def _arm_swings(self, feet_w, targets):
        for leg in self.gait.swing_legs:
            end = targets.get(leg, feet_w[leg])
            self.swings[leg].start(feet_w[leg], end)

    # ==================================================================
    # 500 Hz: state estimation and torque mapping
    # ==================================================================
    def _control_cb(self, t, q, dq, _ddq):
        t_wall = time.perf_counter()
        if self._t_wall_prev is not None:
            self.gap_ms_max = max(self.gap_ms_max,
                                  (t_wall - self._t_wall_prev) * 1e3)
        self._t_wall_prev = t_wall
        try:
            if self._tick_clock:
                t = self.tick / ROBOT_HZ
            q = np.asarray(q, dtype=float)
            dq = np.asarray(dq, dtype=float)
            self.q_meas = q
            self.tick += 1

            # Command first, from the previous tick's torques: the watchdog only
            # cares that /lowcmd keeps arriving, and computing first would put
            # this tick's cost inside its gap budget.
            self._send_command()
            if self.estopped:
                return
            if self.teleop_cmd.quit_requested:
                return self._estop("stop requested from the input device")

            self._handover(t, dq)
            if self.imu_quat is None or not self.robot_if.can_be_controlled():
                return

            dt = (1.0 / ROBOT_HZ if self.t_prev is None
                  else float(np.clip(t - self.t_prev, 1e-4, 0.01)))
            self.t_prev = t
            self._update_state(t, q, dq, dt)
            if self.fault is None:
                self._check_safety(t)
            if self.fault is not None:
                return self._estop(self.fault)
            if not self.walking:
                return
            self._leg_cmd = self._compute_legs(dt)
        except Exception as exc:                # never let the loop die silently
            if not rclpy.ok():
                return                          # Ctrl-C tore the context down
            self.get_logger().error(f"control callback failed: {exc!r}")
            self._estop(f"exception in control callback: {exc!r}")
        finally:
            self.busy_ms_max = max(self.busy_ms_max,
                                   (time.perf_counter() - t_wall) * 1e3)

    # ------------------------------------------------------------------
    def _update_state(self, t, q, dq, dt):
        """Estimator tick, then publish into the struct the planner reads."""
        with self.lock:
            contact = self.gait.contact_now() if self.walking else np.ones(4, bool)
        if C.CONTACT_FORCE_THRESHOLD > 0.0 and self.walking:
            loaded = self.foot_force > C.CONTACT_FORCE_THRESHOLD
            if np.any(contact & loaded):
                contact = contact & loaded

        if C.STATE_SOURCE == "truth" and self.truth is not None:
            self.estimator.set_truth(*self.truth)
        else:
            self.estimator.update(q, dq, self.imu_quat, self.imu_gyro, contact, dt)

        with self.lock:
            self.state.q = q
            self.state.dq = dq
            self.estimator.write_to(self.state, t)
            self.have_state = True

    # ------------------------------------------------------------------
    def _compute_legs(self, dt):
        """Stance force -> torque, swing IK, blended across the transition."""
        self.teleop_cmd.slew(dt)
        self._publish_command(dt)

        with self.lock:
            state = C.RobotState(**vars(self.state))
            forces = self.forces.copy()
            targets = dict(self.footholds)
            changed = self.gait.step(dt, self.want_stand)
            swing_legs = self.gait.swing_legs
            s_phase = self.gait.swing_progress()
            duration = self.gait.t_duration

        R = K.quat_to_rot(state.quat)
        feet_w = K.foot_positions_world(state.q, state.p_base, R)

        if changed and swing_legs:
            with self.lock:
                self._arm_swings(feet_w, targets)

        q_des = state.q.copy()
        v_des = np.zeros(12)
        tau_des = np.zeros(12)
        kp = np.zeros(12)
        kd = np.zeros(12)

        for leg in range(4):
            sl = slice(3 * leg, 3 * leg + 3)
            in_swing = leg in swing_legs

            # gain blending across the transition: stepping the gains rather
            # than ramping them gives a visible kick at every footfall
            target_blend = 0.0 if in_swing else 1.0
            rate = dt / max(C.GAIN_RAMP, 1e-3)
            self.contact_blend[leg] += np.clip(
                target_blend - self.contact_blend[leg], -rate, rate)
            a = self.contact_blend[leg]

            # ---- stance branch: force -> torque, transpose not inverse ----
            J = K.jacobian_hip(leg, state.q[sl])
            tau_stance = -J.T @ (R.T @ forces[leg])

            # ---- swing branch: IK on the Bezier arc ----------------------
            if in_swing:
                traj = self.swings[leg]
                if leg in targets:
                    traj.retarget(targets[leg])
                p_w, v_w = traj.sample(s_phase, duration)
                p_b = R.T @ (p_w - state.p_base)
                q_leg, ok = K.ik_base(leg, p_b)
                if not ok:
                    self.get_logger().warn(f"IK clamp on leg {C.LEGS[leg]}",
                                           throttle_duration_sec=1.0)
                v_b = R.T @ (v_w - state.v_base
                             - np.cross(state.w_base, p_w - state.p_base))
                dq_leg = np.linalg.solve(J + 1e-6 * np.eye(3), v_b)
            else:
                q_leg = state.q[sl]
                dq_leg = np.zeros(3)

            q_des[sl] = np.clip(q_leg, C.Q_MIN, C.Q_MAX)
            v_des[sl] = np.clip(dq_leg, -12.0, 12.0)
            tau_des[sl] = a * tau_stance
            kp[sl] = a * C.KP_STANCE + (1 - a) * C.KP_SWING
            kd[sl] = a * C.KD_STANCE + (1 - a) * C.KD_SWING

        tau_des = np.clip(tau_des, -np.tile(C.TAU_MAX, 4), np.tile(C.TAU_MAX, 4))
        return q_des, v_des, tau_des, kp, kd + C.JOINT_KD

    # ------------------------------------------------------------------
    def _publish_command(self, dt_cmd):
        """Teleop setpoints -> the planner's CommandInput, under the lock."""
        c = self.teleop_cmd
        vx, vy, wz = limit_motion_demand(c.x_vel, c.y_vel, c.yaw_rate,
                                         C.MOTION_DEMAND_LIM)
        if c.level_requested:
            c.level_requested = False
            with self.lock:
                self.cmd.roll_ref = self.cmd.pitch_ref = 0.0
        with self.lock:
            self.cmd.vx = float(np.clip(vx, -C.VX_MAX, C.VX_MAX))
            self.cmd.vy = float(np.clip(vy, -C.VY_MAX, C.VY_MAX))
            self.cmd.wz = float(np.clip(wz, -C.WZ_MAX, C.WZ_MAX))
            self.cmd.height = float(c.z_pos)
            self.cmd.roll_ref = float(np.clip(
                self.cmd.roll_ref + c.roll_rate * dt_cmd,
                -C.ROLL_PITCH_REF_LIM, C.ROLL_PITCH_REF_LIM))
            self.cmd.pitch_ref = float(np.clip(
                self.cmd.pitch_ref + c.pitch_rate * dt_cmd,
                -C.ROLL_PITCH_REF_LIM, C.ROLL_PITCH_REF_LIM))

    # ==================================================================
    # handover
    # ==================================================================
    def _handover(self, t, dq):
        """Settle on Q_STAND, unlock, then start the gait once the blend is over."""
        if self.robot_if.can_be_controlled():
            if not self.walking and (self.robot_if.transition_start_t is None
                                     or not self.opts.gait_after_blend):
                # Until the interface finishes blending kp 150 -> 0 the legs are
                # still pinned to Q_STAND, and swinging against that just
                # integrates error into torque.
                self.walking = True
                self.contact_blend[:] = 1.0
                self.get_logger().info("blend complete, gait starting")
            return

        settled = np.abs(dq).max() < C.SETTLE_DQ
        self.settled_ticks = self.settled_ticks + 1 if settled else 0
        steady = self.settled_ticks / ROBOT_HZ >= C.SETTLE_TIME

        # can_be_unlocked() goes true the moment the start routine reaches HOLD,
        # while the robot is still settling; handing over then starts the gait
        # on a body that is already moving.
        if not (self.teleop_cmd.unlock_requested or (self._auto_unlock and steady)):
            return
        self.teleop_cmd.unlock_requested = False
        if not self.robot_if.can_be_unlocked():
            if not self._auto_unlock:
                self.get_logger().warn("unlock ignored: not holding Q_STAND yet")
            return

        self.teleop_cmd.zero()
        self.teleop_cmd.z_pos = self.teleop_cmd.z_pos_set = C.BODY_HEIGHT
        self.teleop_cmd.x_vel_set = self.opts.const_x_vel
        self.teleop_cmd.y_vel_set = self.opts.const_y_vel
        self.teleop_cmd.yaw_rate_set = self.opts.const_yaw_rate
        self.robot_if.unlock(transition_duration=C.UNLOCK_TRANSITION)
        self.get_logger().info("unlocked")

    # ==================================================================
    # reset
    # ==================================================================
    def _reset_sim(self, settle=True):
        """Ask unitree_simulation to restore its start pose, so a run begins
        from the same state rather than from wherever the last one collapsed."""
        if self._reset_pub is None:
            return
        # DDS discovery can take a few seconds on a loaded machine; publishing
        # before the simulator's subscription is matched silently loses it.
        for _ in range(100):
            if self._reset_pub.get_subscription_count() > 0:
                break
            time.sleep(0.05)
        else:
            return self.get_logger().warn("nothing subscribed to /reset; skipping")
        self._reset_pub.publish(Empty())
        if settle:
            time.sleep(self.opts.reset_settle)

    def reset(self):
        """Put simulator and controller back to their start state.

        Also clears an e-stop, since re-running the start routine is how you
        recover from one -- the watchdog is re-armed by start_async.
        """
        self.get_logger().warn("RESET: simulator and controller back to start")
        self._reset_sim(settle=False)           # never block the 500 Hz callback

        # The interface exposes no way back to its start routine once unlocked,
        # so clear the ready flag before re-arming it.
        self.robot_if._is_ready = False
        self.robot_if.start_async(list(C.Q_STAND))

        with self.lock:
            self.gait = GaitScheduler()
            self.planner = DcmStepPlanner()
            self.swings = [SwingTrajectory() for _ in range(4)]
            self.estimator = LegOdometry()
            self.state = C.RobotState()
            self.cmd = C.CommandInput()
            self.forces = ConvexMpc._gravity_fallback(np.ones(4, dtype=bool))
            self.footholds = {}
            self.terrain_z = None           # re-learn the ground, do not carry
            self.contact_blend[:] = 1.0
            # Drop the force warm start too, or the first solve of the new run
            # is pulled towards whatever the last one collapsed into.
            self.mpc.u_prev = np.zeros(12)
            self.have_state = False
            self.want_stand = True
        self.walking = False
        self.estopped = False
        self.fault = None
        self.t_prev = None
        self.settled_ticks = 0
        self.mpc_fail = 0
        self._leg_cmd = self._hold_cmd
        self.teleop_cmd.zero()
        self.teleop_cmd.z_pos = self.teleop_cmd.z_pos_set = C.BODY_HEIGHT

    # ==================================================================
    # commands out
    # ==================================================================
    def _send_command(self):
        if not self.robot_if.can_be_controlled():
            return
        z = np.zeros(12)
        if self.estopped:
            q, v, tau, kp, kd = (self.q_meas, z, z, z, np.full(12, C.ESTOP_KD))
        elif self.walking:
            q, v, tau, kp, kd = self._leg_cmd
        else:                                   # unlocked, gait not begun
            q, v, tau, kp, kd = self._hold_cmd
        try:
            self.robot_if.send_command(list(np.asarray(q, dtype=float)),
                                       list(np.asarray(v, dtype=float)),
                                       list(np.asarray(tau, dtype=float)),
                                       list(np.asarray(kp, dtype=float)),
                                       list(np.asarray(kd, dtype=float)))
        except AssertionError as exc:           # watchdog dropped the soft e-stop
            self.get_logger().warn(f"command rejected: {exc}",
                                   throttle_duration_sec=1.0)

    # ==================================================================
    # safety
    # ==================================================================
    def _check_safety(self, t):
        with self.lock:
            odom_age = t - self.state.odom_stamp if self.state.odom_stamp > 0 else 1e3
            quat = self.state.quat.copy()
        if not self.have_state or odom_age > C.STATE_TIMEOUT:
            self.fault = "state estimate timeout"
        elif C.MAX_TILT > 0.0:
            rpy = K.rot_to_rpy(K.quat_to_rot(quat))
            if max(abs(rpy[0]), abs(rpy[1])) > C.MAX_TILT:
                self.fault = (f"tilt {abs(rpy[0]):.2f}/{abs(rpy[1]):.2f} rad "
                              f"over {C.MAX_TILT}")
        return self.fault

    def _estop(self, reason):
        """Zero stiffness, pure damping: the robot folds instead of falling."""
        if self.estopped:
            return
        self.estopped = True
        self.get_logger().error(
            f"E-STOP: {reason}. Damping only (kd={C.ESTOP_KD}); reset or Ctrl-C.")

    # ==================================================================
    # teleop / diagnostics
    # ==================================================================
    def _poll_input(self):
        try:
            self.device.poll(0.02)
        except Exception as exc:
            return self.get_logger().warn(f"input device failed: {exc!r}",
                                          throttle_duration_sec=5.0)
        if self.teleop_cmd.paused:
            self.teleop_cmd.stop()              # no pause on hardware: stand
        if self.teleop_cmd.reset_requested:
            self.teleop_cmd.reset_requested = False
            self.reset()

    def _publish_debug(self, margin, info, forces):
        msg = Float32MultiArray()
        msg.data = [float(margin), float(info.get("tau", 0.0)),
                    float(info.get("T", 0.0)),
                    float(self.gait.phase), float(self.gait.swing_progress()),
                    float(info.get("reach_saturated", False)),
                    *[float(v) for v in forces[:, 2]]]
        self.debug_pub.publish(msg)

    def _print_status(self):
        if self.estopped:
            return
        if self.walking:
            state = "standing" if self.gait.phase == Phase.STAND else "walking"
        elif self.robot_if.can_be_controlled():
            state = "unlocked"
        elif self.robot_if.can_be_unlocked():
            state = "ready"
        else:
            state = "standing up"
        p, v = self.estimator.p_world, self.estimator.v_world
        rpy = K.rot_to_rpy(K.quat_to_rot(self.estimator.quat))
        tau = np.abs(self._leg_cmd[2]).max()
        print(f"\r[{state:>11s}] z {p[2]:.3f} | v ({v[0]:+.2f},{v[1]:+.2f}) | "
              f"rp ({np.degrees(rpy[0]):+5.1f},{np.degrees(rpy[1]):+5.1f}) deg | "
              f"mpc {self.solve_ms:5.1f} ms (it {self.mpc_iter:3d}/{self.dcm_iter:2d} "
              f"fail {self.mpc_fail:d}) | "
              f"gap {self.gap_ms_max:5.1f}/{self.busy_ms_max:4.1f} ms | "
              f"margin {self.margin:+.3f} | step {self.gait.t_duration:.3f} s | "
              f"tau {tau:5.1f} Nm | {self.teleop_cmd.status()}   ",
              end="", flush=True)
        self.gap_ms_max = self.busy_ms_max = 0.0

    def shutdown(self):
        if isinstance(self.device, teleop.TerminalKeyboardInput):
            self.device.stop()


def run(opts):
    rclpy.init()
    node = Go2Locomotion(opts)
    # Single threaded on purpose -- see the module docstring.  A
    # MultiThreadedExecutor here produced command gaps of over a second: two
    # 500 Hz LowState callbacks (the interface's and this node's) plus the
    # planning timer thrash the GIL badly enough that the control callback
    # spends its time waiting rather than running.  Measured on this machine,
    # worst gap 1134 ms multi-threaded against 7 ms single-threaded.
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print()
