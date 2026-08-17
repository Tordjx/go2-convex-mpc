#!/usr/bin/env bash
# Bring-up helper for the DCM step planner + convex SRBD MPC controller
# (src/zmp_planner).
#
# The controller needs the ROS 2 side (rclpy, unitree_go msgs,
# unitree_control_interface_py) and its own modules in the *same* interpreter.
# The unitree_control_interface conda env hosts both: src/ is on its path through
#   $MAMBA_ROOT_PREFIX/envs/unitree_control_interface/lib/python3.11/site-packages/go2-convex-mpc.pth
#
# SIM=1 (default) talks to unitree_simulation over loopback; SIM=0 uses the
# cyclonedds config for the real robot.
#
# Simulation, one terminal each:
#   1)  ./scripts/go2.sh sim
#   2)  ./scripts/go2.sh watchdog
#   3)  ./scripts/go2.sh zmp --sim
#   4)  ./scripts/go2.sh go          # once "unlock (U)" shows, hand over to the MPC
#       ./scripts/go2.sh reset       # any time: robot and controller back to start
#                                    # (same as the pad's A button, or R)
#   5)  ./scripts/go2.sh rviz        # optional, any time: watch the robot
#
# Keep unlock_base:=True. Hanging the robot instead lets the legs dangle until
# the hips sag to -0.97 rad, past the watchdog's q_min of -0.86, and it stops the
# robot before the controller ever gets to arm it. Collapsed on the floor every
# joint stays inside its bound, so the go-to-start routine can lift it from there.
#
# Real robot, after setting the NIC to a static 192.168.123.222/24:
#   1)  SIM=0 ./scripts/go2.sh sportsmode-off
#   2)  SIM=0 ./scripts/go2.sh watchdog
#   3)  SIM=0 ./scripts/go2.sh zmp
#
# note: no `set -u`, the robostack activation hooks read unbound vars
set -eo pipefail

WS="${WS:-$HOME/unitree_ros2/cyclonedds_ws}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIM="${SIM:-1}"

eval "$(micromamba shell hook -s bash)"
micromamba activate unitree_control_interface
source "$WS/install/setup.bash"

if [ "$SIM" = "1" ]; then
    # Same exports as `autoset_environment_dds.py SIMULATION`. Do NOT use the
    # REAL config here: with no robot on the network its interface autodetect
    # resolves to name="None" and cyclonedds binds to nothing.
    export RCUTILS_COLORIZED_OUTPUT=1
    unset RMW_IMPLEMENTATION
    unset CYCLONEDDS_URI
    export ROS_LOCALHOST_ONLY=1
else
    source <(ros2 run unitree_control_interface autoset_environment_dds.py REAL)
fi

cmd="${1:-run}"; shift || true
case "$cmd" in
  # follow_camera:=False pins the view instead of chasing the robot. The chase
  # camera only drives the camera TARGET, so mouse orbit and zoom keep working.
  sim)            exec ros2 launch unitree_simulation launch_sim.launch.py \
                       robot:=go2 unlock_base:=True "$@" ;;
  # `reset` restarts the controller too (and the simulator with it); `sim-reset`
  # only snaps the simulated robot back, leaving the controller running.
  reset)          exec ros2 topic pub --once /reset_ctrl std_msgs/msg/Empty ;;
  sim-reset)      exec ros2 topic pub --once /reset std_msgs/msg/Empty ;;
  # A watchdog left over from an earlier run keeps publishing is_safe=False and
  # damping /lowcmd, which silently cancels the one you just started.
  # The bracket in each alternative keeps the pattern from matching the shell
  # that is running this script -- otherwise `kill` takes out its own caller.
  kill)           pkill -9 -f "[w]atchdog_node|[s]imulation_node|[z]mp_planner" || true
                  echo "stopped stale nodes"; exit 0 ;;
  go)             exec ros2 topic pub --once /unlock_ctrl std_msgs/msg/Empty ;;
  sportsmode-off) exec ros2 run unitree_control_interface shutdown_sportsmode.py ;;
  # Run the node directly rather than through watchdog.launch.py: the launch file
  # declares "n_fails" but watchdog_node.py reads "n_fail", so the launch argument
  # is a no-op and the tolerance is stuck at 2 ticks (20 ms at freq 100).
  # NFAIL=2 is the real robot's setting; the planner stalls the command loop for
  # longer than that, so simulation runs need it raised. See the README note.
  watchdog)       CFG="$(ros2 pkg prefix unitree_control_interface)/share/unitree_control_interface/config/go2_default_limits.yaml"
                  echo "watchdog: n_fail=${NFAIL:-25} (gap tolerance $(( ${NFAIL:-25} * 10 )) ms)"
                  exec ros2 run unitree_control_interface watchdog_node.py --ros-args \
                       -r __node:=watchdog --params-file "$CFG" \
                       -p robot_type:=go2 -p n_fail:="${NFAIL:-25}" ;;
  topics)         exec ros2 topic list ;;
  # robot_state_publisher + the /lowstate -> /joint_states bridge + rviz2; see
  # scripts/go2_rviz.launch.py for why all three are needed. In simulation the base
  # transform comes from simulation_node (ground truth), on the robot nothing
  # publishes one, so fake it from the IMU: attitude real, position invented.
  rviz)           [ "$SIM" = "1" ] && TF=none || TF=imu
                  exec ros2 launch "$REPO/scripts/go2_rviz.launch.py" tf:="$TF" "$@" ;;
  # The controller. Validate it off-robot first with `./scripts/go2.sh zmp-check`.
  zmp)            cd "$REPO"; exec python -m zmp_planner "$@" ;;
  zmp-check)      cd "$REPO"; exec python -m zmp_planner.sim_check "$@" ;;
  *)              echo "unknown command: $cmd" >&2; exit 1 ;;
esac
