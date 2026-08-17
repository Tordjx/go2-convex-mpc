"""
Plot q / dq / tau from a rosbag2 recording of /lowstate.

rqt_plot is fine for watching one number live, but /lowstate is 500 Hz and the
interesting questions about a gait ("why is RL late", "is the calf saturating on
touchdown") are asked about a whole run, after it has already gone wrong. So:
record, then plot.

    ros2 bag record -o /tmp/run1 /lowstate /odometry/filtered
    python scripts/plot_lowstate.py /tmp/run1
    python scripts/plot_lowstate.py /tmp/run1 --signals q dq --joints thigh calf
    python scripts/plot_lowstate.py /tmp/run1 --legs FL RR --save /tmp/run1.png

Layout is one row per signal, one column per joint within a leg, and all four
legs overlaid in each subplot -- a gait fault usually shows up as one leg not
matching the other three, which is exactly the comparison that puts side by side.

Two things --signals tau will not tell you:

  * it is the motor's own estimate, not the torque ex06 commanded -- the
    commanded value never leaves the control process,
  * it is flat zero in simulation. simulation_node fills only mode, q and dq
    into motor_state, so tau_est is real on hardware and meaningless in pybullet.

The estimated base state and the MPC's forces are not on a topic either, so
nothing here can plot them; they would have to be published from ex06 first.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# The order of LowState.motor_state is Unitree's (FR, FL, RR, RL), not the URDF
# order ex06 works in. Taken from the same place rviz_bridge takes it, because a
# silent disagreement here mislabels every plot rather than raising anything.
from zmp_planner.rviz_bridge import JOINT_NAMES_UNITREE_ORDER

LEGS = ("FL", "FR", "RL", "RR")
JOINT_TYPES = ("hip", "thigh", "calf")

# Consistent colour per leg across every subplot, so a leg can be followed by eye
LEG_COLORS = {"FL": "#1f77b4", "FR": "#d62728", "RL": "#2ca02c", "RR": "#ff7f0e"}

SIGNALS = {
    "q":   ("joint position", "rad"),
    "dq":  ("joint velocity", "rad/s"),
    "tau": ("torque (motor estimate)", "Nm"),
}

# Index of (leg, joint type) in LowState.motor_state
MOTOR_INDEX = {
    (leg, jt): JOINT_NAMES_UNITREE_ORDER.index(f"{leg}_{jt}_joint")
    for leg in LEGS for jt in JOINT_TYPES
}


def read_lowstate(bag_path, topic="/lowstate"):
    """Returns (t seconds from the first message, dict of signal -> (n, 12) array)."""
    if not os.path.isdir(bag_path):
        raise SystemExit(f"no bag directory at {bag_path}")

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                    output_serialization_format="cdr"),
    )

    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        raise SystemExit(f"{bag_path} has no {topic}; it has: {', '.join(sorted(types))}")
    msg_type = get_message(types[topic])

    stamps, q, dq, tau = [], [], [], []
    while reader.has_next():
        name, data, stamp_ns = reader.read_next()
        if name != topic:
            continue
        msg = deserialize_message(data, msg_type)
        stamps.append(stamp_ns)
        q.append([msg.motor_state[i].q for i in range(12)])
        dq.append([msg.motor_state[i].dq for i in range(12)])
        tau.append([msg.motor_state[i].tau_est for i in range(12)])

    if not stamps:
        raise SystemExit(f"{topic} is present in {bag_path} but has no messages")

    t = (np.array(stamps, dtype=float) - stamps[0]) * 1e-9
    return t, {"q": np.array(q), "dq": np.array(dq), "tau": np.array(tau)}


def plot(t, data, signals, legs, joints, title):
    fig, axes = plt.subplots(len(signals), len(joints),
                             figsize=(4.5 * len(joints), 2.6 * len(signals)),
                             sharex=True, squeeze=False)

    for row, signal in enumerate(signals):
        label, unit = SIGNALS[signal]
        values = data[signal]
        for col, joint_type in enumerate(joints):
            ax = axes[row][col]
            for leg in legs:
                ax.plot(t, values[:, MOTOR_INDEX[(leg, joint_type)]],
                        label=leg, color=LEG_COLORS[leg], linewidth=1.0)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(joint_type)
            if col == 0:
                ax.set_ylabel(f"{label}\n[{unit}]")
            if row == len(signals) - 1:
                ax.set_xlabel("time [s]")

    # Figure level, below the axes: in a subplot the legend would sit on top of
    # the data, and a constant signal (a leg that never moves) is exactly the
    # case where it covers the whole trace.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(legs), fontsize="small",
               frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Plot joint states from a rosbag2 recording of /lowstate",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("bag", help="rosbag2 directory, as passed to `ros2 bag record -o`")
    parser.add_argument("--topic", default="/lowstate", help="LowState topic in the bag")
    parser.add_argument("--signals", nargs="+", choices=list(SIGNALS), default=["q", "dq"],
                        help="one row of subplots per signal")
    parser.add_argument("--legs", nargs="+", choices=LEGS, default=list(LEGS),
                        help="legs overlaid in each subplot")
    parser.add_argument("--joints", nargs="+", choices=JOINT_TYPES, default=list(JOINT_TYPES),
                        help="one column of subplots per joint within a leg")
    parser.add_argument("--start", type=float, default=0.0, help="crop to t >= this [s]")
    parser.add_argument("--end", type=float, default=None, help="crop to t <= this [s]")
    parser.add_argument("--save", metavar="PNG", default=None,
                        help="write the figure here instead of opening a window")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if args.save:
        matplotlib.use("Agg")       # no window, and no need for a display

    t, data = read_lowstate(args.bag, args.topic)

    keep = t >= args.start
    if args.end is not None:
        keep &= t <= args.end
    if not np.any(keep):
        raise SystemExit(f"no samples in [{args.start}, {args.end}]; the bag spans "
                         f"0 to {t[-1]:.2f}s")
    t, data = t[keep], {k: v[keep] for k, v in data.items()}

    print(f"{len(t)} samples over {t[-1] - t[0]:.2f}s "
          f"({len(t) / max(t[-1] - t[0], 1e-9):.0f} Hz) from {args.bag}")

    fig = plot(t, data, args.signals, args.legs, args.joints,
               f"{os.path.basename(os.path.normpath(args.bag))} -- {args.topic}")

    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
