"""
Demo 05: Interactive teleoperation (keyboard or joystick)

Launches the MuJoCo passive viewer and runs the full MPC stack live, so the
robot can be driven by hand while the simulation is running (no pre-scripted
command schedule, no replay pass).

Keyboard (focus must be on the MuJoCo viewer window):

    W / S   forward / backward velocity   (+/- 0.1 m/s,   limit +/- 0.8)
    A / D   left / right velocity         (+/- 0.1 m/s,   limit +/- 0.4)
    Q / E   yaw rate left / right         (+/- 0.4 rad/s, limit +/- 3.0)
    T / G   vertical velocity up / down   (+/- 0.05 m/s,  limit +/- 0.15)
    J / L   roll rate left / right        (+/- 0.2 rad/s, limit +/- 1.0)
    I / K   pitch rate nose up / down     (+/- 0.2 rad/s, limit +/- 1.0)
    R / F   body height up / down         (+/- 0.01 m,    range 0.20-0.34)
    H       zero the roll/pitch rates and level the body out
    SPACE   zero every rate command and level out (keeps trotting in place)
    P       pause / resume physics
    BACKSPACE  reset robot to its initial pose
    ESC / close window  quit

Joystick (evdev, Linux; --input joystick):

    left stick  Y / X   forward-backward / lateral velocity
    right stick X / Y   yaw rate / vertical velocity
    d-pad       X / Y   roll rate / pitch rate
    analog triggers     absolute body height (pads that have them)
    BTN_SOUTH (A)       reset robot to its initial pose
    BTN_NORTH (Y)       pause / resume physics
    BTN_EAST  (B)       zero every rate command and level out

Axis ranges and axis roles are read from the device itself, because pads do not
agree on either: an XInput pad reports the right stick as ABS_RX/ABS_RY with
analog triggers on ABS_Z/ABS_RZ, while a DirectInput pad (e.g. the Logitech
Cordless RumblePad 2) reports the right stick as ABS_Z/ABS_RZ with no analog
triggers at all, and raw ranges vary from 0..255 to -32768..32767. Check what
was detected with --list-joysticks / --joystick-monitor, and force a specific
axis with --axis-forward / --axis-lateral / --axis-yaw / --axis-heave /
--axis-roll / --axis-pitch / --axis-height (a leading '-' inverts, e.g.
--axis-yaw -ABS_RZ).

Roll and pitch are commanded as *rates*: the reference generator integrates them
into an attitude setpoint bounded by com_trajectory.ROLL_PITCH_REF_LIM, so
releasing the stick holds the current tilt (H, SPACE or B levels out again).
Vertical velocity likewise integrates the body height setpoint.

Commands are setpoints: the input device drives a setpoint, which is then slew
limited before being handed to the reference generator so the MPC never sees a
step input. The input layer itself lives in convex_mpc.teleop, and is shared
with the real-robot example (examples/ex06_teleop_ros2.py).

Run from the repo root:
    python -m examples.ex05_teleop
    python -m examples.ex05_teleop --input joystick
    python -m examples.ex05_teleop --list-joysticks
    python -m examples.ex05_teleop --joystick-monitor
    python -m examples.ex05_teleop --gait-hz 2.5 --gait-duty 0.65 --realtime 0.5 --plot
"""
import os
os.environ["MPLBACKEND"] = "TkAgg"
import argparse
import time
import mujoco as mj
import mujoco.viewer as mjv
import numpy as np

from convex_mpc.go2_robot_data import PinGo2Model
from convex_mpc.mujoco_model import MuJoCo_GO2_Model
from convex_mpc.com_trajectory import ComTraj
from convex_mpc.centroidal_mpc import CentroidalMPC
from convex_mpc.leg_controller import LegController
from convex_mpc.gait import Gait
from convex_mpc.plot_helper import plot_mpc_result, plot_solve_time, hold_until_all_fig_closed
from convex_mpc.teleop import (
    Z_POS_NOMINAL,
    TeleopCmd,
    add_joystick_arguments,
    axis_overrides_from_args,
    list_joysticks,
    make_input,
    monitor_joystick,
)

# --------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------

# Simulation Setting
INITIAL_X_POS = 0.0
INITIAL_Y_POS = 0.0

RENDER_HZ = 60.0
RENDER_DT = 1.0 / RENDER_HZ

# Gait Setting (defaults, overridable from the command line)
GAIT_HZ = 3.0
GAIT_DUTY = 0.5

# MuJoCo Sim Update Rate
SIM_HZ = 1000
SIM_DT = 1.0 / SIM_HZ

# Leg Controller Update Rate
CTRL_HZ = 200
CTRL_DT = 1.0 / CTRL_HZ

if SIM_HZ % CTRL_HZ != 0:
    raise ValueError(
        f"SIM_HZ ({SIM_HZ}) must be divisible by CTRL_HZ ({CTRL_HZ}) for this decimation method."
    )
CTRL_DECIM = SIM_HZ // CTRL_HZ

# Number of MPC knots per gait cycle (prediction horizon = one full gait cycle)
MPC_HORIZON_KNOTS = 16

# Go2 Joint Torque Limit
HIP_LIM = 23.7
ABD_LIM = 23.7
KNEE_LIM = 45.43
SAFETY = 0.9

TAU_LIM = SAFETY * np.array([
    HIP_LIM, ABD_LIM, KNEE_LIM,   # FL: hip, thigh, calf
    HIP_LIM, ABD_LIM, KNEE_LIM,   # FR
    HIP_LIM, ABD_LIM, KNEE_LIM,   # RL
    HIP_LIM, ABD_LIM, KNEE_LIM,   # RR
])

LEG_SLICE = {
    "FL": slice(0, 3),
    "FR": slice(3, 6),
    "RL": slice(6, 9),
    "RR": slice(9, 12),
}

# --------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Interactive keyboard / joystick teleop for the Go2 convex MPC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", choices=["keyboard", "joystick", "auto"], default="keyboard",
                        help="input device driving the body velocity commands")
    add_joystick_arguments(parser)
    parser.add_argument("--gait-hz", type=float, default=GAIT_HZ,
                        help="gait frequency of the scheduler")
    parser.add_argument("--gait-duty", type=float, default=GAIT_DUTY,
                        help="stance fraction of the gait cycle")
    parser.add_argument("--realtime", type=float, default=1.0,
                        help="target real-time factor (lower = slow motion)")
    parser.add_argument("--plot", action="store_true",
                        help="plot MPC logs after the viewer is closed")
    args = parser.parse_args()

    if args.list_joysticks:
        list_joysticks()
        return

    axis_overrides = axis_overrides_from_args(args)

    if args.joystick_monitor:
        monitor_joystick(args.joystick_path, args.joystick_name, axis_overrides)
        return

    realtime_factor = max(args.realtime, 1e-3)

    # Relation between MPC loop and control loop
    gait_period = 1.0 / args.gait_hz
    mpc_dt = gait_period / MPC_HORIZON_KNOTS
    mpc_hz = 1.0 / mpc_dt
    steps_per_mpc = max(1, int(CTRL_HZ // mpc_hz))  # MPC update every N control ticks

    go2 = PinGo2Model()
    mujoco_go2 = MuJoCo_GO2_Model()
    leg_controller = LegController()
    gait = Gait(args.gait_hz, args.gait_duty, step_lead= 1, k_pos_x= 0.2, k_pos_y= 0.2)

    # Initialize robot configuration
    q_init = np.asarray(go2.current_config.get_q(), dtype=float).copy()
    q_init[0], q_init[1] = INITIAL_X_POS, INITIAL_Y_POS
    mujoco_go2.update_with_q_pin(q_init)

    mujoco_go2.model.opt.timestep = SIM_DT

    cmd = TeleopCmd()
    device = make_input(args.input, cmd, args.joystick_path, args.joystick_name, axis_overrides)

    traj = ComTraj(go2)
    traj.generate_traj(go2, gait, 0.0, cmd.x_vel, cmd.y_vel, cmd.z_pos, cmd.yaw_rate,
                       time_step=mpc_dt)
    mpc = CentroidalMPC(go2, traj, fz_min=0, mu=0.5)

    # Safe defaults until the first solve
    U_opt = np.zeros((12, traj.N), dtype=float)
    tau_hold = np.zeros(12, dtype=float)

    # Logs (only kept when plotting, appended at control rate)
    log_x_vec, log_force, log_tau = [], [], []
    mpc_solve_time_ms, mpc_update_time_ms = [], []

    print(__doc__)
    print(f"Input: {device.name} | gait {args.gait_hz} Hz, duty {args.gait_duty} | "
          f"MPC {mpc_hz:.1f} Hz over {traj.N} knots")

    with mjv.launch_passive(mujoco_go2.model, mujoco_go2.data,
                            key_callback=device.key_callback) as viewer:
        # Track the base with the camera
        viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = mujoco_go2.base_bid
        viewer.cam.fixedcamid = -1
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 90
        viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.sync()

        ctrl_i = 0
        step_i = 0
        wall_anchor = time.perf_counter()
        sim_anchor = float(mujoco_go2.data.time)
        next_render_t = float(mujoco_go2.data.time)
        next_print_wall = time.perf_counter()

        while viewer.is_running() and not cmd.quit_requested:

            if cmd.reset_requested:
                cmd.reset_requested = False
                mj.mj_resetData(mujoco_go2.model, mujoco_go2.data)
                mujoco_go2.update_with_q_pin(q_init)
                mujoco_go2.update_pin_with_mujoco(go2)
                leg_controller = LegController()
                # Re-anchor the reference generator on the reset pose (keeping the
                # ComTraj instance avoids reloading the Pinocchio model mid-run)
                traj.pos_des_world = go2.compute_com_x_vec().reshape(-1)[0:3].copy()
                traj.reset_attitude_setpoint()
                traj.generate_traj(go2, gait, 0.0, 0.0, 0.0, Z_POS_NOMINAL, 0.0,
                                   time_step=mpc_dt)
                U_opt = np.zeros((12, traj.N), dtype=float)
                tau_hold[:] = 0.0
                cmd.zero()
                ctrl_i = 0
                step_i = 0
                sim_anchor = float(mujoco_go2.data.time)
                wall_anchor = time.perf_counter()
                next_render_t = sim_anchor
                viewer.sync()

            if cmd.paused:
                device.poll(RENDER_DT)
                viewer.sync()
                time.sleep(RENDER_DT)
                # Resync pacing so the sim does not try to catch up after a pause
                sim_anchor = float(mujoco_go2.data.time)
                wall_anchor = time.perf_counter()
                next_render_t = sim_anchor
                continue

            time_now_s = float(mujoco_go2.data.time)

            # Control update at CTRL_HZ
            if (step_i % CTRL_DECIM) == 0:
                device.poll(CTRL_DT)
                cmd.slew(CTRL_DT)

                # Update Pinocchio from current MuJoCo state
                mujoco_go2.update_pin_with_mujoco(go2)

                # Update MPC if needed
                if (ctrl_i % steps_per_mpc) == 0:
                    if cmd.level_requested:
                        cmd.level_requested = False
                        traj.reset_attitude_setpoint()

                    traj.generate_traj(go2, gait, time_now_s,
                                       cmd.x_vel, cmd.y_vel, cmd.z_pos, cmd.yaw_rate,
                                       time_step=mpc_dt,
                                       roll_rate_des_body=cmd.roll_rate,
                                       pitch_rate_des_body=cmd.pitch_rate,
                                       z_vel_des_body=cmd.z_vel)

                    sol = mpc.solve_QP(go2, traj, False)
                    mpc_solve_time_ms.append(mpc.solve_time)
                    mpc_update_time_ms.append(mpc.update_time)

                    N = traj.N
                    w_opt = sol["x"].full().flatten()
                    U_opt = w_opt[12 * N:].reshape((12, N), order="F")

                # First GRF from MPC
                force_world = U_opt[:, 0]

                # Compute joint torques
                tau_raw = np.zeros(12, dtype=float)
                for leg, sl in LEG_SLICE.items():
                    res = leg_controller.compute_leg_torque(
                        leg, go2, gait, force_world[sl], time_now_s
                    )
                    tau_raw[sl] = res.tau

                tau_hold = np.clip(tau_raw, -TAU_LIM, TAU_LIM)

                if args.plot:
                    log_x_vec.append(go2.compute_com_x_vec().reshape(-1))
                    log_force.append(force_world.copy())
                    log_tau.append(tau_hold.copy())

                ctrl_i += 1

            # Apply held torques at every SIM step
            mj.mj_step1(mujoco_go2.model, mujoco_go2.data)
            mujoco_go2.set_joint_torque(tau_hold)
            mj.mj_step2(mujoco_go2.model, mujoco_go2.data)
            step_i += 1

            # Render + real-time pacing
            t_after = float(mujoco_go2.data.time)
            if t_after + 1e-12 >= next_render_t:
                viewer.sync()
                next_render_t += RENDER_DT

                lag = (t_after - sim_anchor) / realtime_factor - (time.perf_counter() - wall_anchor)
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.5:
                    # Running slower than requested: give up on catching up
                    sim_anchor = t_after
                    wall_anchor = time.perf_counter()
                    next_render_t = t_after + RENDER_DT

                now = time.perf_counter()
                if now >= next_print_wall:
                    print(f"\rt={t_after:7.2f}s | {cmd.status()}   ", end="", flush=True)
                    next_print_wall = now + 0.1

    print("\nViewer closed.")

    if args.plot and log_x_vec:
        t_vec = np.arange(len(log_x_vec)) * CTRL_DT
        x_vec = np.asarray(log_x_vec).T
        force_world = np.asarray(log_force).T
        tau_cmd = np.asarray(log_tau).T
        plot_mpc_result(t_vec, force_world, tau_cmd, x_vec, block=False)
        plot_solve_time(mpc_solve_time_ms, mpc_update_time_ms, mpc_dt, mpc_hz, block=True)
        hold_until_all_fig_closed()


if __name__ == "__main__":
    main()
