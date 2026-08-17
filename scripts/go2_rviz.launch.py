"""
Everything rviz needs to draw the Go2, in one launch: robot_state_publisher,
the /lowstate -> /joint_states bridge, and rviz2 itself.

Three pieces are needed because the stack provides none of them:

  robot_description   rviz needs the URDF. It has to be set here rather than
                      with `ros2 run ... -p robot_description:=$(cat go2.urdf)`
                      -- the URDF is multi-line XML and rcl aborts parsing it as
                      a command line argument.
  /joint_states       the joints only ever appear inside unitree_go/LowState,
                      which robot_state_publisher cannot read. rviz_bridge.py
                      adapts it, out of process, so it never shares an
                      interpreter with the controller's 500 Hz command loop.
  odom -> base        the URDF root link needs a transform or rviz drops the
                      whole robot. simulation_node broadcasts it (ground truth);
                      on hardware nothing does, hence tf:=imu.

Launched by `./scripts/go2.sh rviz`, which picks tf from SIM. Directly:

    ros2 launch scripts/go2_rviz.launch.py tf:=imu rate:=50.0
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_launch_description():
    default_urdf = os.path.join(
        get_package_share_directory("unitree_description"), "model", "go2", "go2.urdf")
    default_rviz = os.path.join(REPO, "scripts", "go2_debug.rviz")

    urdf_arg = DeclareLaunchArgument(
        "urdf", default_value=default_urdf,
        description="robot description rviz draws; must be the one the plant integrates")
    rviz_config_arg = DeclareLaunchArgument(
        "rviz_config", default_value=default_rviz, description="rviz2 -d configuration")
    tf_arg = DeclareLaunchArgument(
        "tf", default_value="none",
        description="'none' expects odom -> base from elsewhere (simulation_node "
                    "broadcasts it), 'imu' fakes it from the IMU attitude for hardware")
    rate_arg = DeclareLaunchArgument(
        "rate", default_value="50.0",
        description="/joint_states rate, decimated from the 500 Hz /lowstate stream")
    tf_height_arg = DeclareLaunchArgument(
        "tf_height", default_value="0.30", description="fixed base height used by tf:=imu")

    # Read the URDF at launch time rather than through Command('cat ...'): the
    # launch argument may be overridden, and a substitution here would be
    # resolved by a shell that has no reason to exist.
    urdf_path = default_urdf
    for arg in sys.argv:
        if arg.startswith("urdf:="):
            urdf_path = arg[len("urdf:="):]
    if not os.path.isfile(urdf_path):
        raise RuntimeError(f"no robot description at {urdf_path}")
    with open(urdf_path) as handle:
        robot_description = handle.read()

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description}],
    )

    # Not an installed entry point, so run the module the same way go2.sh runs
    # the controller: same interpreter, repo on the path through the .pth file.
    bridge = ExecuteProcess(
        cmd=[sys.executable, "-m", "zmp_planner.rviz_bridge",
             "--tf", LaunchConfiguration("tf"),
             "--rate", LaunchConfiguration("rate"),
             "--tf-height", LaunchConfiguration("tf_height")],
        cwd=REPO,
        output="screen",
    )

    # Closing the rviz window is how you stop watching, so let it take the two
    # helper nodes with it instead of leaving them publishing into nothing.
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", LaunchConfiguration("rviz_config")],
        on_exit=Shutdown(),
    )

    return LaunchDescription([
        urdf_arg, rviz_config_arg, tf_arg, rate_arg, tf_height_arg,
        robot_state_publisher, bridge, rviz,
    ])
