"""The centroidal QP, solved in its own process.

A process and not a thread on purpose: CasADi holds the GIL for the whole solve,
so an in-process MPC stalls the 500 Hz loop feeding /lowcmd for exactly as long
as it takes to solve. Measured one-for-one, and the watchdog kills the robot on a
20 ms command gap.

Communication is two shared double arrays, each with a sequence counter the
writer bumps after filling the rest. Neither side ever waits for the other: the
control loop always applies the newest forces available, however old.
"""
import multiprocessing as mp
import os
import time

import numpy as np

# --- shared array layout ----------------------------------------------------
IN_SEQ, IN_T = 0, 1
IN_Q = slice(2, 21)             # q_pin  (19)
IN_DQ = slice(21, 39)           # dq_pin (18)
IN_CMD = slice(39, 46)          # x_vel y_vel z_pos yaw_rate roll_rate pitch_rate z_vel
IN_LEVEL, IN_ANCHOR_SET = 46, 47
IN_ANCHOR = slice(48, 51)
IN_GAIT_HZ, IN_STANDING = 51, 52       # the node owns the schedule; mirror it
IN_SIZE = 53

OUT_SEQ = 0
OUT_GRF = slice(1, 13)          # first-knot ground reaction forces
OUT_DES = slice(13, 18)         # DES_FIELDS
OUT_MS, OUT_FAILS, OUT_HZ, OUT_READY = 18, 19, 20, 21
OUT_SIZE = 22

# Fields generate_traj() writes on the model and the swing planner reads back.
DES_FIELDS = ("x_pos_des_world", "y_pos_des_world",
              "x_vel_des_world", "y_vel_des_world", "yaw_rate_des_world")


def _worker(*args):
    try:
        _solve_loop(*args)
    except KeyboardInterrupt:
        pass                                # Ctrl-C reaches here too; exit quietly


def _solve_loop(arr_in, arr_out, stop, fresh, cfg):
    from convex_mpc.centroidal_mpc import CentroidalMPC
    from convex_mpc.com_trajectory import ComTraj
    from convex_mpc.gait import Gait
    from convex_mpc.go2_robot_data import PinGo2Model
    from convex_mpc import teleop

    # A free-running QP will eat a whole core; the command loop must win that
    # contention every time. A preempted control process is a dead robot, a late
    # QP solution is merely a slightly stale one.
    try:
        os.nice(cfg["nice"])
    except OSError:
        pass
    if cfg["cpu"] >= 0:
        try:
            os.sched_setaffinity(0, {cfg["cpu"]})
        except OSError:
            pass

    dt = cfg["dt"]
    go2 = PinGo2Model(cfg["urdf"], armature=cfg["armature"])
    for name in DES_FIELDS:
        setattr(go2, name, 0.0)
    gait = Gait(**cfg["gait"])
    traj = ComTraj(go2, motion_demand_lim=cfg["demand_lim"])
    traj.generate_traj(go2, gait, 0.0, 0.0, 0.0, teleop.Z_POS_NOMINAL, 0.0, time_step=dt)
    mpc = CentroidalMPC(go2, traj, **cfg["mpc"])

    mpc.solve_QP(go2, traj, False)          # pay the first factorisation here
    with arr_out.get_lock():
        arr_out[OUT_READY] = 1.0

    fails, last_t, last_pub = 0, None, time.perf_counter()
    while not stop.is_set():
        # Block on the control loop rather than spinning on the lock: hammering
        # it thousands of times a second only steals time from that loop.
        if not fresh.wait(0.05):
            continue
        fresh.clear()

        with arr_in.get_lock():
            t = arr_in[IN_T]
            q, dq = np.array(arr_in[IN_Q]), np.array(arr_in[IN_DQ])
            cmd = np.array(arr_in[IN_CMD])
            level = arr_in[IN_LEVEL] > 0.5
            gait_hz, standing = arr_in[IN_GAIT_HZ], arr_in[IN_STANDING] > 0.5
            anchor = np.array(arr_in[IN_ANCHOR]) if arr_in[IN_ANCHOR_SET] > 0.5 else None
            arr_in[IN_LEVEL] = arr_in[IN_ANCHOR_SET] = 0.0

        # Pace on the gait clock, not the wall clock: U[:,0] is discretised on
        # the assumption it is held for dt, and solving faster than that applies
        # each force over a fraction of the interval it was computed for.
        # t is pinned at 0 before handover, so only gate once it is running.
        if cfg["pace_dt"] and anchor is None and t > 0.0:
            if last_t is not None and 0.0 <= t - last_t < dt:
                continue
        last_t = t

        # Mirror the node's schedule rather than re-deriving it, so both sides
        # agree on the contact table exactly.
        if gait_hz > 0.0:
            gait.set_frequency(gait_hz)
            gait.standing = standing
            dt = gait.gait_period / cfg["knots"]

        started = time.perf_counter()
        try:
            go2.update_model(q, dq)
            if anchor is not None:
                traj.pos_des_world = anchor
                traj.reset_attitude_setpoint()
            elif level:
                traj.reset_attitude_setpoint()

            x_vel, y_vel, z_pos, yaw_rate, roll_rate, pitch_rate, z_vel = cmd
            traj.generate_traj(go2, gait, t, x_vel, y_vel, z_pos, yaw_rate,
                               time_step=dt, roll_rate_des_body=roll_rate,
                               pitch_rate_des_body=pitch_rate, z_vel_des_body=z_vel)
            sol = mpc.solve_QP(go2, traj, False)
            n = traj.N
            forces = sol["x"].full().flatten()[12 * n:].reshape((12, n), order="F")[:, 0]
            fails = 0

            now = time.perf_counter()
            with arr_out.get_lock():
                arr_out[OUT_GRF] = list(forces)
                arr_out[OUT_DES] = [float(getattr(go2, f)) for f in DES_FIELDS]
                arr_out[OUT_MS] = 1e3 * (now - started)
                arr_out[OUT_FAILS] = 0.0
                arr_out[OUT_HZ] = 1.0 / max(now - last_pub, 1e-6)
                arr_out[OUT_SEQ] += 1.0
            last_pub = now
        except RuntimeError as exc:
            # A single miss is survivable -- the leg controller keeps the last
            # forces for another cycle. A run of them means the QP is diverging,
            # which the control side turns into an e-stop.
            fails += 1
            print(f"[mpc] {exc}", flush=True)
            with arr_out.get_lock():
                arr_out[OUT_FAILS] = float(fails)


class Mpc:
    """Handle on the solver process. Publish state, read back forces."""

    def __init__(self, cfg, urdf, gait_kwargs, weights, force_weight):
        self.dt = (1.0 / cfg.gait.frequency_hz) / cfg.mpc.horizon_knots
        self.max_fail = cfg.mpc.max_fail
        self.max_stale = cfg.mpc.max_stale

        ctx = mp.get_context("spawn")       # never fork a live rclpy node
        self._in = ctx.Array("d", IN_SIZE)
        self._out = ctx.Array("d", OUT_SIZE)
        self._stop, self._fresh = ctx.Event(), ctx.Event()
        self._proc = ctx.Process(
            target=_worker, daemon=True,
            args=(self._in, self._out, self._stop, self._fresh, {
                "dt": self.dt, "urdf": urdf, "armature": cfg.robot.armature,
                "nice": cfg.mpc.nice, "cpu": cfg.mpc.cpu,
                "pace_dt": cfg.mpc.pace == "dt",
                "knots": cfg.mpc.horizon_knots,
                "demand_lim": cfg.mpc.motion_demand_lim,
                "gait": gait_kwargs,
                "mpc": {"solver": cfg.mpc.solver, "mu": cfg.mpc.mu,
                        "fz_min": cfg.mpc.fz_min,
                        "fz_max": np.inf if cfg.mpc.fz_max is None else cfg.mpc.fz_max,
                        "Q": weights, "R": [force_weight] * 12},
            }))

        self.forces = np.zeros(12)
        self.desired = dict.fromkeys(DES_FIELDS, 0.0)
        self.solve_ms = self.rate_hz = 0.0
        self.fails = self.stale = 0
        self._seq = 0.0

    # -- lifecycle
    def start(self):
        self._proc.start()

    def wait_ready(self, timeout=60.0):
        """Nothing may stream until the solver is past its own start-up: the
        import, QP build and first factorisation saturate a core, and on a loaded
        machine that alone stalls the command loop past the watchdog's limit."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if not self._proc.is_alive():
                raise RuntimeError("the MPC process died during start-up")
            with self._out.get_lock():
                if self._out[OUT_READY] > 0.5:
                    return time.perf_counter() - t0
            time.sleep(0.05)
        raise RuntimeError(f"MPC process not ready within {timeout}s")

    def stop(self):
        self._stop.set()
        self._fresh.set()
        self._proc.join(timeout=2.0)
        if self._proc.is_alive():
            self._proc.terminate()

    # -- exchange
    def publish(self, t, q, dq, cmd, level=False, anchor=None,
                gait_hz=0.0, standing=False):
        with self._in.get_lock():
            self._in[IN_T] = t
            self._in[IN_GAIT_HZ] = gait_hz
            self._in[IN_STANDING] = 1.0 if standing else 0.0
            self._in[IN_Q] = list(q)
            self._in[IN_DQ] = list(dq)
            self._in[IN_CMD] = list(cmd)
            if level:
                self._in[IN_LEVEL] = 1.0
            if anchor is not None:
                self._in[IN_ANCHOR] = list(anchor)
                self._in[IN_ANCHOR_SET] = 1.0
            self._in[IN_SEQ] += 1.0
        self._fresh.set()

    def poll(self):
        """Refresh the cached solution. -> None, or a reason to e-stop."""
        with self._out.get_lock():
            seq = self._out[OUT_SEQ]
            fresh = seq != self._seq
            if fresh:
                self._seq = seq
                self.forces = np.array(self._out[OUT_GRF])
                self.desired = dict(zip(DES_FIELDS, self._out[OUT_DES]))
            self.solve_ms, self.rate_hz = self._out[OUT_MS], self._out[OUT_HZ]
            self.fails = int(self._out[OUT_FAILS])

        self.stale = 0 if fresh else self.stale + 1
        if self.fails >= self.max_fail:
            return f"{self.fails} consecutive MPC solve failures"
        if 0 < self.max_stale < self.stale:
            return f"no MPC solution for {self.stale} control ticks"
        return None
