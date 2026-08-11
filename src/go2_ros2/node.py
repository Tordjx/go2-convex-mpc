"""The ROS 2 node: sensors in, joint torques out.

Structurally the unitree_control_interface boilerplate -- start_async(q_base),
then a callback at 500 Hz -- with three things layered on top: a base state
estimator, the MPC in its own process, and the swing/stance leg controller.
"""
import time

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty
from unitree_go.msg import LowState
from unitree_control_interface_py import Go2ControlInterface

from convex_mpc.com_trajectory import limit_motion_demand
from convex_mpc.gait import Gait
from convex_mpc.leg_controller import LegController
from convex_mpc import teleop

from .estimator import LegOdometry
from .footlog import FootLog
from .mpc import Mpc
from .robot import (LEG_SLICE, ROBOT_HZ, UNITREE_FOOT_INDEX, load_model,
                    resolve_urdf, state_weights, torque_limits)


class Go2Node(Node):

    def __init__(self, cfg, sim):
        super().__init__("go2_mpc")
        self.cfg, self.sim = cfg, sim

        self.q_base = list(cfg.robot.q_base)
        self.tau_lim = torque_limits(cfg)
        self.ctrl_decim = max(1, round(ROBOT_HZ / cfg.control.rate_hz))
        self.idle_decim = max(1, round(ROBOT_HZ / cfg.control.idle_rate_hz))
        self.ctrl_dt = self.ctrl_decim / ROBOT_HZ

        gait_kwargs = dict(
            frequency_hz=cfg.gait.frequency_hz, duty=cfg.gait.duty,
            step_lead=cfg.gait.step_lead, swing_height=cfg.gait.swing_height,
            foot_reach=cfg.gait.foot_reach, touchdown_early=cfg.gait.touchdown_early,
            stance_widen=cfg.gait.stance_widen,
            k_vel_x=cfg.gait.raibert.k_vel_x, k_vel_y=cfg.gait.raibert.k_vel_y,
            k_pos_x=cfg.gait.raibert.k_pos_x, k_pos_y=cfg.gait.raibert.k_pos_y,
            schedule=(cfg.gait.schedule.as_dict() if cfg.gait.schedule.enabled else None))
        self.gait = Gait(**gait_kwargs)
        self.legs = self._new_leg_controller()

        self.model = load_model(cfg)
        self.estimator = LegOdometry(self.model.model, cfg.estimator,
                                     teleop.Z_POS_NOMINAL)
        self.estimator.warm_up(np.array(self.q_base), self.ctrl_dt)

        self.mpc = Mpc(cfg, resolve_urdf(cfg.robot.urdf), gait_kwargs,
                       state_weights(cfg), cfg.mpc.weights.force)
        self.mpc.start()

        # --- sensor cache, written by the /lowstate callback
        self.imu_quat = None                # xyzw
        self.imu_gyro = np.zeros(3)
        self.foot_force = np.zeros(4)
        self.truth = None                   # (pose(7), twist(6)) when available

        # --- loop state
        self.tick = 0
        self.t_gait_zero = None             # set once the blend is done
        self.t_prev = None
        self.tau = np.zeros(12)
        self.q_meas = np.array(self.q_base)
        self.settled_ticks = 0
        self.estopped = False
        self.v_body = np.zeros(3)           # measured, yaw frame, previous tick
        self.yaw_rate_meas = 0.0

        self.footlog = (FootLog(cfg.diagnostics.foot_log)
                        if cfg.diagnostics.foot_log else None)
        self.cmd = teleop.TeleopCmd()
        self.device = self._make_input()

        self.robot = Go2ControlInterface(
            self, joints_filter_fq_default=cfg.control.joint_filter_hz)
        self.robot.register_callback(self._on_state)
        self.create_subscription(LowState, "lowstate", self._on_lowstate, 10)
        self.create_subscription(Empty, "unlock_ctrl", self._on_unlock_topic, 1)
        self.create_subscription(Empty, "reset_ctrl", self._on_reset_topic, 1)
        self._reset_pub = self.create_publisher(Empty, "/reset", 1) if sim else None
        if sim and cfg.estimator.source == "truth":
            self.create_subscription(Odometry, "/odometry/filtered", self._on_truth, 10)

        self.create_timer(1.0 / 50.0, self._poll_input)
        self.create_timer(0.5, self._print_status)

        mass = sum(i.mass for i in self.model.model.inertias)
        self.get_logger().info(
            f"gait {cfg.gait.frequency_hz} Hz duty {cfg.gait.duty} | "
            f"control {ROBOT_HZ / self.ctrl_decim:.0f} Hz | "
            f"mpc {1 / self.mpc.dt:.0f} Hz ({cfg.mpc.solver}, pace {cfg.mpc.pace}) | "
            f"model {mass:.2f} kg | state {cfg.estimator.source} | "
            f"clock {'ticks' if self._tick_clock else 'wall'} | input {self.device.name}")
        self.get_logger().info(f"MPC ready after {self.mpc.wait_ready():.1f}s")
        if sim and cfg.sim.reset_on_start:
            self._reset_sim()
        self.robot.start_async(self.q_base)

    def _reset_sim(self, settle=True):
        """Ask unitree_simulation to restore its start pose, so a run begins from
        the same state rather than from wherever the last one collapsed."""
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
            time.sleep(self.cfg.sim.reset_settle)

    def _on_reset_topic(self, _msg):
        self.cmd.reset_requested = True

    def reset(self):
        """Put simulator and controller back to their start state.

        Bound to the pad's reset button, the R key and /reset_ctrl. Also clears
        an e-stop, since re-running the start routine is how you recover from
        one -- the watchdog is re-armed by start_async.
        """
        self.get_logger().warn("RESET: simulator and controller back to start")
        self._reset_sim(settle=False)       # never block the 500 Hz callback

        # The interface exposes no way back to its start routine once unlocked,
        # so clear the ready flag before re-arming it.
        self.robot._is_ready = False
        self.robot.start_async(self.q_base)

        self.t_gait_zero = None
        self.t_prev = None
        self.tau = np.zeros(12)
        self.settled_ticks = 0
        self.estopped = False
        self.v_body = np.zeros(3)
        self.yaw_rate_meas = 0.0
        self.gait.phase = 0.0
        self.gait.standing = self.gait.scheduled
        self.legs = self._new_leg_controller()
        self.estimator = LegOdometry(self.model.model, self.cfg.estimator,
                                     teleop.Z_POS_NOMINAL)
        self.cmd.zero()

    # ------------------------------------------------------------------ setup
    def _new_leg_controller(self):
        return LegController(self.cfg.control.swing_kp, self.cfg.control.swing_kd)

    def _make_input(self):
        t = self.cfg.teleop
        device = teleop.make_input(t.input, self.cmd, t.joystick_path, t.joystick_name,
                                   keyboard_cls=teleop.TerminalKeyboardInput,
                                   unlock_button=t.unlock_button)
        if isinstance(device, teleop.TerminalKeyboardInput):
            try:
                device.start()
            except RuntimeError as exc:     # not a tty
                self.get_logger().warn(f"{exc}; unlock with /unlock_ctrl instead")
                return teleop.NullInput(self.cmd)
        return device

    @property
    def _tick_clock(self):
        return self.sim and self.cfg.sim.clock == "ticks"

    @property
    def _auto_unlock(self):
        mode = self.cfg.handover.auto_unlock
        return mode == "always" or (mode == "sim" and self.sim)

    # ---------------------------------------------------------------- sensors
    def _on_lowstate(self, msg):
        w, x, y, z = msg.imu_state.quaternion        # unitree packs w first
        # dtype matters: the fields are float32 and pinocchio's Quaternion only
        # binds the double overload.
        self.imu_quat = np.array([x, y, z, w], dtype=float)
        self.imu_gyro = np.array(msg.imu_state.gyroscope, dtype=float)
        self.foot_force = np.array([msg.foot_force[i] for i in UNITREE_FOOT_INDEX],
                                   dtype=float)

        # imu_state.rpy is left at zero by unitree_simulation, so take the tilt
        # from the quaternion. float() because the fields are float32 and
        # Boost.Python only binds the double overload.
        # Armed only once the robot is handed over: before that the pose is
        # whatever the last run left behind (possibly collapsed), and the start
        # routine rights the robot from any tilt on its own.
        limit = self.cfg.safety.max_tilt
        if limit > 0.0 and not self.estopped and self.robot.can_be_controlled():
            R = pin.Quaternion(float(w), float(x), float(y), float(z)).toRotationMatrix()
            roll, pitch, _ = pin.rpy.matrixToRpy(R)
            if max(abs(roll), abs(pitch)) > limit:
                self._estop(f"tilt {abs(roll):.2f}/{abs(pitch):.2f} rad over {limit}")

    def _on_truth(self, msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.truth = (np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w]),
                      np.array([v.x, v.y, v.z, w.x, w.y, w.z]))

    def _on_unlock_topic(self, _msg):
        self.cmd.unlock_requested = True

    # ------------------------------------------------------------ 500 Hz loop
    def _on_state(self, t, q, dq, _ddq):
        try:
            # The simulator advances a fixed 1/500 s per message whatever the
            # wall clock does, so counting ticks IS simulated time. Using the
            # wall clock would run the gait ahead of the physics.
            if self._tick_clock:
                t = self.tick / ROBOT_HZ
            q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
            self.q_meas, tick = q, self.tick
            self.tick += 1

            # Command first, from the previous tick's torques. The watchdog only
            # cares that /lowcmd keeps arriving; computing first would put this
            # tick's cost inside its gap budget.
            self._send_command()
            if self.estopped:
                return
            if self.cmd.quit_requested:
                return self._estop("stop requested from the input device")

            self._handover(t, dq)
            if self.imu_quat is None:
                return

            controlled = self.robot.can_be_controlled()
            decim = self.ctrl_decim if controlled else self.idle_decim
            if tick % decim == 0:
                self._control(t, q, dq, controlled)
        except Exception as exc:            # never let the loop die silently
            self.get_logger().error(f"control callback failed: {exc!r}")
            self._estop(f"exception in control callback: {exc!r}")

    def _handover(self, t, dq):
        """Settle on q_base, unlock, then start the gait once the blend is over."""
        if self.robot.can_be_controlled():
            # The interface blends kp 150 -> 0 over handover.transition seconds
            # of wall time. Until it finishes the legs are still pinned to q_base
            # and swinging against that just integrates error into torque.
            if self.t_gait_zero is None and (self.robot.transition_start_t is None
                                             or not self.cfg.handover.gait_after_blend):
                self.t_gait_zero = t
                self.legs = self._new_leg_controller()
                self.get_logger().info("blend complete, gait starting")
            return

        settled = np.abs(dq).max() < self.cfg.handover.settle_dq
        self.settled_ticks = self.settled_ticks + 1 if settled else 0
        steady = self.settled_ticks / ROBOT_HZ >= self.cfg.handover.settle_time

        # can_be_unlocked() goes true the moment the start routine reaches HOLD,
        # while the robot is still settling; handing over then starts the gait on
        # a body that is already moving.
        if not (self.cmd.unlock_requested or (self._auto_unlock and steady)):
            return
        self.cmd.unlock_requested = False
        if not self.robot.can_be_unlocked():
            if not self._auto_unlock:
                self.get_logger().warn("unlock ignored: not holding q_base yet")
            return

        self.cmd.zero()
        const = self.cfg.teleop.constant
        self.cmd.x_vel_set = const.x_vel
        self.cmd.y_vel_set = const.y_vel
        self.cmd.yaw_rate_set = const.yaw_rate
        self.mpc.publish(0.0, *self._pin_state(self.q_meas, np.zeros(12), np.ones(4),
                                               self.ctrl_dt),
                         cmd=self._cmd_vector(),
                         anchor=self.model.compute_com_x_vec().reshape(-1)[0:3].copy())
        self.robot.unlock(transition_duration=self.cfg.handover.transition)
        self.get_logger().info("unlocked")

    def _control(self, t, q, dq, controlled):
        walking = controlled and self.t_gait_zero is not None
        dt = self.ctrl_dt if self.t_prev is None else np.clip(t - self.t_prev, 1e-4, 0.1)

        if self.gait.scheduled:
            # Scheduled on the commanded AND measured motion, so the gait keeps
            # stepping through a command that drops faster than the body can
            # (see Gait.target_hz). The measurement is the previous tick's --
            # this runs before the estimator update, which needs the mask.
            if walking:
                cmd = limit_motion_demand(self.cmd.x_vel, self.cmd.y_vel,
                                          self.cmd.yaw_rate,
                                          self.cfg.mpc.motion_demand_lim)
                self.gait.step(dt, self.gait.target_hz(
                    *cmd, self.v_body[0], self.v_body[1], self.yaw_rate_meas))
            t_gait = self.gait.gait_time
        else:
            t_gait = t - self.t_gait_zero if walking else 0.0

        contact = np.ones(4, dtype=int)
        if walking:
            contact = self.gait.compute_current_mask(t_gait).reshape(4)
            threshold = self.cfg.estimator.contact_force_threshold
            if threshold > 0.0:
                loaded = self.foot_force > threshold
                if np.any(contact * loaded):
                    contact = (contact * loaded).astype(int)

        self.t_prev = t
        q_pin, dq_pin = self._pin_state(q, dq, contact, dt)
        self.model.update_model(q_pin, dq_pin)
        self.cmd.slew(dt)

        # Measured motion in the yaw frame, for the next tick's gait schedule.
        # R_z carries yaw only, so this matches the frame the commands are in.
        self.v_body = self.model.R_z.T @ self.estimator.v_world
        self.yaw_rate_meas = float(self.imu_gyro[2])

        level = self.cmd.level_requested
        self.cmd.level_requested = False
        self.mpc.publish(t_gait, q_pin, dq_pin, self._cmd_vector(), level=level,
                         gait_hz=self.gait.gait_hz, standing=self.gait.standing)
        reason = self.mpc.poll()
        if reason:
            return self._estop(reason)
        if not walking:
            return

        for name, value in self.mpc.desired.items():
            setattr(self.model, name, value)
        tau, outputs = np.zeros(12), {}
        for leg, sl in LEG_SLICE.items():
            outputs[leg] = self.legs.compute_leg_torque(
                leg, self.model, self.gait, self.mpc.forces[sl], t_gait)
            tau[sl] = outputs[leg].tau
        self.tau = np.clip(tau, -self.tau_lim, self.tau_lim)
        if self.footlog is not None:
            # the gait's own mask, not the force-corrected one the estimator
            # uses -- this must match what the leg controller acted on
            self.footlog.add(t_gait, self.model, outputs,
                             self.gait.compute_current_mask(t_gait).reshape(4))

    def _pin_state(self, q, dq, contact, dt):
        if self.cfg.estimator.source == "truth" and self.truth is not None:
            pose, twist = self.truth
            self.estimator.set_truth(pose, twist)
            return np.concatenate([pose, q]), np.concatenate([twist, dq])
        return self.estimator.update(q, dq, self.imu_quat, self.imu_gyro, contact, dt)

    def _cmd_vector(self):
        c = self.cmd
        return (c.x_vel, c.y_vel, c.z_pos, c.yaw_rate,
                c.roll_rate, c.pitch_rate, c.z_vel)

    # --------------------------------------------------------------- commands
    def _send_command(self):
        if not self.robot.can_be_controlled():
            return
        n = np.zeros(12)
        if self.estopped:
            q, tau, kp, kd = self.q_meas, n, n, np.full(12, self.cfg.safety.estop_kd)
        elif self.t_gait_zero is not None:
            q, tau = self.q_meas, self.tau
            kp, kd = n, np.full(12, self.cfg.control.joint_kd)
        else:                               # unlocked but the gait has not begun
            q, tau = self.q_base, n
            kp = np.full(12, self.cfg.control.hold_kp)
            kd = np.full(12, self.cfg.control.hold_kd)
        try:
            self.robot.send_command(list(np.asarray(q, dtype=float)), list(n),
                                    list(tau), list(kp), list(kd))
        except AssertionError as exc:       # watchdog dropped the soft e-stop
            self.get_logger().warn(f"command rejected: {exc}", throttle_duration_sec=1.0)

    def _estop(self, reason):
        if self.estopped:
            return
        self.estopped = True
        self.get_logger().error(
            f"E-STOP: {reason}. Damping only (kd={self.cfg.safety.estop_kd}); Ctrl-C.")

    # ----------------------------------------------------------------- teleop
    def _poll_input(self):
        try:
            self.device.poll(0.02)
        except Exception as exc:
            return self.get_logger().warn(f"input device failed: {exc!r}",
                                          throttle_duration_sec=5.0)
        if self.cmd.paused:
            self.cmd.stop()                 # no pause on hardware: trot in place
        if self.cmd.reset_requested:
            self.cmd.reset_requested = False
            self.reset()

    def _print_status(self):
        if self.footlog is not None:
            self.footlog.flush()
        if self.estopped:
            return
        if self.t_gait_zero is not None:
            state = "standing" if self.gait.standing else "walking"
        elif self.robot.can_be_controlled():
            state = "unlocked"
        elif self.robot.can_be_unlocked():
            state = "ready"
        else:
            state = "standing up"
        p, v = self.estimator.p_world, self.estimator.v_world
        roll, pitch, _ = self._rpy()
        print(f"\r[{state:>11s}] z {p[2]:.3f} | v ({v[0]:+.2f},{v[1]:+.2f}) | "
              f"rp ({np.degrees(roll):+5.1f},{np.degrees(pitch):+5.1f}) deg | "
              f"mpc {self.mpc.solve_ms:5.1f} ms ({self.mpc.rate_hz:4.1f} Hz) "
              f"stale {self.mpc.stale:2d} | tau {np.abs(self.tau).max():5.1f} Nm | "
              f"gait {self.gait.gait_hz:.1f} Hz | {self.cmd.status()}   ",
              end="", flush=True)

    def _rpy(self):
        if self.imu_quat is None:
            return np.zeros(3)
        qx, qy, qz, qw = self.imu_quat
        return pin.rpy.matrixToRpy(pin.Quaternion(qw, qx, qy, qz).toRotationMatrix())

    def shutdown(self):
        if self.footlog is not None:
            self.footlog.close()
        self.mpc.stop()
        if isinstance(self.device, teleop.TerminalKeyboardInput):
            self.device.stop()


def run(cfg, sim):
    rclpy.init()
    node = Go2Node(cfg, sim)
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
