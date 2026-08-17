"""Entry point: python -m zmp_planner [--sim] [--set KEY=VALUE ...]

Everything tunable lives in config.py, and --set overrides any constant in it,
checked against that module so a typo is an error rather than a silently
ignored setting:

    python -m zmp_planner --sim --set T_STEP_NOM=0.26 --set W_DCM_OFFSET=8

Values are coerced to the type of the constant they replace; a list constant
takes comma-separated values (--set MPC_Q_DIAG=80,80,30,...).
"""
import argparse
import sys

import numpy as np
from rclpy.utilities import remove_ros_args

from . import config
from . import teleop


def _coerce(current, text):
    """Parse `text` into the type of `current`."""
    if isinstance(current, bool):
        low = text.strip().lower()
        if low not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError(f"expected a boolean, got {text!r}")
        return low in ("true", "1", "yes")
    if isinstance(current, (int, np.integer)) and not isinstance(current, bool):
        return int(text)
    if isinstance(current, (float, np.floating)):
        return float(text)
    if isinstance(current, str):
        return text
    if isinstance(current, np.ndarray):
        values = np.array([float(v) for v in text.split(",")])
        if values.size != current.size:
            raise ValueError(f"expected {current.size} comma-separated values, "
                             f"got {values.size}")
        return values.reshape(current.shape)
    if isinstance(current, (list, tuple)):
        parsed = [float(v) for v in text.split(",")]
        return type(current)(parsed)
    raise TypeError(f"cannot override a {type(current).__name__}")


def apply_overrides(overrides):
    """--set KEY=VALUE against config.py's module constants."""
    for item in overrides:
        key, sep, text = item.partition("=")
        key = key.strip().upper()
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        if not key.isupper() or not hasattr(config, key):
            raise KeyError(f"unknown setting {key!r}")
        current = getattr(config, key)
        try:
            setattr(config, key, _coerce(current, text.strip()))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"--set {key}: {exc}") from exc
    config.recompute_derived()
    for message in config.validate():
        print(f"warning: {message}", file=sys.stderr)


def dump_config():
    for key in sorted(k for k in vars(config) if k.isupper()):
        value = getattr(config, key)
        if isinstance(value, np.ndarray):
            value = np.array2string(value, precision=4, separator=",",
                                    max_line_width=200).replace("\n", "")
        print(f"{key} = {value}")


def main(argv=None):
    argv = remove_ros_args(sys.argv)[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="zmp_planner", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true",
                        help="plant is unitree_simulation rather than the robot")
    parser.add_argument("--set", default=[], action="append", metavar="KEY=VALUE",
                        dest="overrides", help="override one config constant, repeatable")
    parser.add_argument("--dump-config", action="store_true",
                        help="print the resolved configuration and exit")

    grp = parser.add_argument_group("teleop")
    grp.add_argument("--input", default="auto",
                     choices=("auto", "joystick", "keyboard", "none"),
                     help="input device; 'auto' falls back to the keyboard")
    grp.add_argument("--joystick-path", default=None, metavar="DEV",
                     help="evdev device path, e.g. /dev/input/event13")
    grp.add_argument("--joystick-name", default=None, metavar="NAME",
                     help="evdev device name; default takes the first gamepad")
    grp.add_argument("--unlock-button", default=None, metavar="BTN",
                     help="button that hands control to the MPC, e.g. BTN_TR")
    grp.add_argument("--list-joysticks", action="store_true",
                     help="list input devices with their detected roles and exit")
    grp.add_argument("--const-x-vel", type=float, default=0.0, metavar="V",
                     help="constant command applied at handover, for headless runs")
    grp.add_argument("--const-y-vel", type=float, default=0.0, metavar="V")
    grp.add_argument("--const-yaw-rate", type=float, default=0.0, metavar="W")

    grp = parser.add_argument_group("handover / simulation")
    grp.add_argument("--auto-unlock", default="sim",
                     choices=("sim", "always", "never"),
                     help="hand over without waiting for the unlock button")
    grp.add_argument("--no-gait-after-blend", dest="gait_after_blend",
                     action="store_false",
                     help="start the gait clock without waiting for the kp blend")
    grp.add_argument("--clock", default="ticks", choices=("ticks", "wall"),
                     help="simulation clock: /lowstate ticks are simulated time")
    grp.add_argument("--no-reset-on-start", dest="reset_on_start",
                     action="store_false",
                     help="do not put the simulated robot back at its start pose")
    grp.add_argument("--reset-settle", type=float, default=1.0, metavar="S",
                     help="seconds to let the simulator settle after a reset")

    opts = parser.parse_args(argv)

    if opts.list_joysticks:
        return teleop.list_joysticks()
    try:
        apply_overrides(opts.overrides)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc).strip('"'))
    if opts.dump_config:
        return dump_config()

    # Imported late, after the overrides land: module-level defaults such as
    # ConvexMpc(horizon=C.MPC_HORIZON) are bound at import time.  It also means
    # --help needs no ROS.
    from .controller_node import run
    run(opts)


if __name__ == "__main__":
    main()
