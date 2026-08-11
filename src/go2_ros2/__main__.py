"""Entry point: python -m go2_ros2 [--sim] [--config FILE] [--set key=value ...]

Everything tunable lives in default.yaml. --set takes dotted keys, checked
against that file, so a typo is an error:

    python -m go2_ros2 --sim --set gait.frequency_hz=4 --set mpc.mu=0.5
"""
import argparse
import sys

from rclpy.utilities import remove_ros_args

from . import config
from convex_mpc import teleop


def main(argv=None):
    argv = remove_ros_args(sys.argv)[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="go2_ros2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true",
                        help="plant is unitree_simulation rather than the robot")
    parser.add_argument("--config", default=None, metavar="FILE",
                        help="YAML overriding any subset of default.yaml")
    parser.add_argument("--set", default=[], action="append", metavar="KEY=VALUE",
                        dest="overrides", help="override one key, repeatable")
    parser.add_argument("--dump-config", action="store_true",
                        help="print the resolved configuration and exit")
    parser.add_argument("--list-joysticks", action="store_true",
                        help="list input devices with their detected roles and exit")
    args = parser.parse_args(argv)

    if args.list_joysticks:
        return teleop.list_joysticks()

    try:
        cfg = config.load(args.config, args.overrides)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc).strip('"'))
    if args.dump_config:
        import yaml
        return print(yaml.safe_dump(cfg.as_dict(), sort_keys=False))

    from .node import run           # imported late so --help needs no ROS
    run(cfg, args.sim)


if __name__ == "__main__":
    main()
