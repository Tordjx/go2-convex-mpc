"""
/lowstate -> /joint_states (+ optional base TF) so rviz can draw the robot.

Nothing in the stack publishes sensor_msgs/JointState: the joints only ever
appear inside unitree_go/LowState, which robot_state_publisher cannot read. This
node is the adapter, and it is deliberately a *separate process* from the
controller -- the whole point of controller_node.py is that nothing may share
the interpreter with its 500 Hz command loop, and serializing 12 joints at
500 Hz is not free.

Base pose:
    * in simulation, simulation_node already broadcasts odom -> base, so leave
      --tf at none and the tree is complete,
    * on hardware nothing does, and rviz drops the whole robot when the root
      frame is missing. --tf imu fakes it from the IMU attitude at a fixed
      height: attitude is real, position is not. Good enough to see the robot
      pitch and roll, useless for anything about where it is.

Usage (the ROS env must already be sourced, see scripts/go2.sh):
    python -m zmp_planner.rviz_bridge --rate 50
"""
import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from unitree_go.msg import LowState

# Order of LowState.motor_state, i.e. Unitree's own (FR, FL, RR, RL) -- not the
# URDF order the controller works in. robot_state_publisher matches on name, so publishing
# them in this order is fine as long as the names line up with the indices.
JOINT_NAMES_UNITREE_ORDER = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]

N_DOF = len(JOINT_NAMES_UNITREE_ORDER)


class RvizBridge(Node):

    def __init__(self, args):
        super().__init__("go2_rviz_bridge")
        self.args = args

        # /lowstate arrives at 500 Hz; rviz redraws at 30. Publishing every
        # message only burns CPU on a machine that is already fighting for it.
        self.decim = max(1, int(round(500.0 / args.rate)))
        self._tick = 0

        self.js_pub = self.create_publisher(JointState, "joint_states", 10)
        self.tf_broadcaster = TransformBroadcaster(self) if args.tf == "imu" else None

        self.create_subscription(LowState, "lowstate", self._lowstate_cb, 10)
        self.get_logger().info(
            f"bridging /lowstate -> /joint_states at ~{500.0 / self.decim:.0f} Hz | "
            f"base tf: {args.tf}")

    def _lowstate_cb(self, msg):
        tick = self._tick
        self._tick += 1
        if tick % self.decim:
            return

        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = JOINT_NAMES_UNITREE_ORDER
        js.position = [float(msg.motor_state[i].q) for i in range(N_DOF)]
        js.velocity = [float(msg.motor_state[i].dq) for i in range(N_DOF)]
        js.effort = [float(msg.motor_state[i].tau_est) for i in range(N_DOF)]
        self.js_pub.publish(js)

        if self.tf_broadcaster is None:
            return

        w, x, y, z = msg.imu_state.quaternion       # unitree packs w first
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.args.odom_frame
        tf.child_frame_id = self.args.base_frame
        tf.transform.translation.z = self.args.tf_height
        tf.transform.rotation.x = float(x)
        tf.transform.rotation.y = float(y)
        tf.transform.rotation.z = float(z)
        tf.transform.rotation.w = float(w)
        self.tf_broadcaster.sendTransform(tf)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Publish /joint_states from /lowstate so rviz can draw the Go2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rate", type=float, default=50.0,
                        help="joint state publish rate, decimated from the 500 Hz stream")
    parser.add_argument("--tf", choices=["none", "imu"], default="none",
                        help="'none' expects the base transform from elsewhere "
                             "(simulation_node broadcasts it); 'imu' fakes it from the "
                             "IMU attitude at --tf-height, for hardware where nothing does")
    parser.add_argument("--tf-height", type=float, default=0.30,
                        help="fixed base height used by --tf imu")
    parser.add_argument("--odom-frame", default="odom", help="parent frame for --tf imu")
    parser.add_argument("--base-frame", default="base",
                        help="URDF root link, and child frame for --tf imu")
    return parser.parse_args(argv)


def main(argv=None):
    argv = remove_ros_args(sys.argv)[1:] if argv is None else argv
    args = parse_args(argv)

    rclpy.init()
    node = RvizBridge(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
