"""
Teleoperation input layer for the controller.

Everything here is backend agnostic: an input device writes body velocity
setpoints into a TeleopCmd, and the caller slew limits them and hands them to
the reference generator. Nothing in this module imports MuJoCo or matplotlib,
so it can be used on the robot side where only Pinocchio and ROS 2 are
installed.

Three devices are provided:

    KeyboardInput           keys pushed by a viewer (key_callback)
    TerminalKeyboardInput   the same keys read from a terminal (no viewer)
    JoystickInput           analog pad read through evdev (Linux)

Key map (the keyboard is stateful: a key nudges a setpoint and it stays there)

    W / S   forward / back          L / J   lean right / left
    A / D   left / right            K / I   nose down / up
    Q / E   yaw left / right        H       recentre the body pose
    R / F   taller / shorter        U       unlock (hand over to the MPC)
    T / G   heave up / down         SPACE   stop, keep standing
                                    P       pause      BACKSPACE  reset
                                    ESC     quit

``H`` / the pad's recentre button put height back to BODY_HEIGHT and roll and
pitch back to level, without touching the driving command.  The button the pad
picks for it is printed at start-up, because which physical button carries which
evdev code is not obvious on DirectInput pads.
"""
import select
import sys
import time

import numpy as np

# --------------------------------------------------------------------------------
# Teleop Command Limits and Increments
# --------------------------------------------------------------------------------
X_VEL_LIM = 0.8
# 0.4 sustained holds a 16 deg roll lean into the motion (feet land short of
# their targets along the travel direction, so the support edge trails the
# body) -- upright but with no margin left. 0.3 leans ~11 deg.
Y_VEL_LIM = 0.3
YAW_RATE_LIM = 3.0
Z_POS_MIN, Z_POS_MAX = 0.20, 0.34
Z_POS_NOMINAL = 0.27

# Attitude rates: +roll leans right, +pitch drops the nose (x forward, y left, z up).
# The reference generator integrates these into a setpoint bounded by
# config.ROLL_PITCH_REF_LIM, so they hold a tilt rather than tumbling.
ROLL_RATE_LIM = 1.0     # rad/s
PITCH_RATE_LIM = 1.0    # rad/s
Z_VEL_LIM = 0.15        # m/s

X_VEL_STEP = 0.1
Y_VEL_STEP = 0.1
YAW_RATE_STEP = 0.4
Z_POS_STEP = 0.01
ROLL_RATE_STEP = 0.2
PITCH_RATE_STEP = 0.2
Z_VEL_STEP = 0.05

# Slew rate limits applied to the commands sent to the reference generator
X_VEL_RATE = 1.5        # m/s^2
Y_VEL_RATE = 1.0        # m/s^2
YAW_RATE_RATE = 6.0     # rad/s^2
Z_POS_RATE = 0.15       # m/s
ROLL_RATE_RATE = 4.0    # rad/s^2
PITCH_RATE_RATE = 4.0   # rad/s^2
Z_VEL_RATE = 0.6        # m/s^2

# GLFW key codes (letters share their uppercase ASCII value)
KEY_SPACE = 32
KEY_ESCAPE = 256
KEY_BACKSPACE = 259

# --------------------------------------------------------------------------------
# Teleop Command State
# --------------------------------------------------------------------------------
class TeleopCmd:
    """Body velocity setpoints shared by every input device, with slew limiting."""

    def __init__(self):
        # Raw setpoints (written by the input device)
        self.x_vel_set = 0.0
        self.y_vel_set = 0.0
        self.yaw_rate_set = 0.0
        self.z_pos_set = Z_POS_NOMINAL
        self.roll_rate_set = 0.0
        self.pitch_rate_set = 0.0
        self.z_vel_set = 0.0

        # Slew limited commands (what the controller actually sees)
        self.x_vel = 0.0
        self.y_vel = 0.0
        self.yaw_rate = 0.0
        self.z_pos = Z_POS_NOMINAL
        self.roll_rate = 0.0
        self.pitch_rate = 0.0
        self.z_vel = 0.0

        # Flags set by the input device, consumed by the sim / robot loop
        self.paused = False
        self.reset_requested = False
        self.quit_requested = False
        self.level_requested = False
        self.unlock_requested = False   # real robot only: hand control to the MPC

    def stop(self):
        """Zero every rate setpoint (the robot keeps trotting in place) and level out."""
        self.x_vel_set = 0.0
        self.y_vel_set = 0.0
        self.yaw_rate_set = 0.0
        self.roll_rate_set = 0.0
        self.pitch_rate_set = 0.0
        self.z_vel_set = 0.0
        self.level_requested = True

    def recenter(self):
        """Put the body pose references back to neutral, without stopping.

        Height slews rather than jumps -- z_pos chases z_pos_set at Z_POS_RATE --
        and the roll/pitch offsets are zeroed by the controller when it consumes
        level_requested.  The driving command is deliberately left alone: vx, vy
        and yaw_rate are *rate* commands that already self-centre when you let go
        of the stick, so folding them in here would just make this a stop button,
        which the pad already has.
        """
        # z_vel_set has to go too, not just z_pos_set: slew() re-integrates the
        # height setpoint from it every tick, so leaving a heave command standing
        # would walk the setpoint straight back off nominal and the button would
        # look like it did nothing.  On the keyboard that command is latched
        # until you change it, so this is the difference between working and not.
        # Both the raw setpoints AND the slew-limited values, because the slewed
        # ones decay over ~0.2 s and keep integrating during that decay: a
        # standing roll_rate carries roll_ref back off zero the instant the
        # controller has zeroed it (~4 deg of residual lean from a full-stick
        # lean), and a standing z_vel walks z_pos_set ~19 mm below nominal.
        # Zeroing a rate command causes no jump -- position still slews.
        self.z_vel_set = self.z_vel = 0.0
        self.z_pos_set = Z_POS_NOMINAL
        self.roll_rate_set = self.pitch_rate_set = 0.0
        self.roll_rate = self.pitch_rate = 0.0
        self.level_requested = True

    def zero(self):
        self.stop()
        self.z_pos_set = Z_POS_NOMINAL
        self.x_vel = self.y_vel = self.yaw_rate = 0.0
        self.roll_rate = self.pitch_rate = self.z_vel = 0.0
        self.z_pos = Z_POS_NOMINAL

    def slew(self, dt):
        """Move the applied commands toward the setpoints at a bounded rate."""
        def ramp(now, target, rate):
            step = rate * dt
            return now + np.clip(target - now, -step, step)

        self.x_vel = ramp(self.x_vel, self.x_vel_set, X_VEL_RATE)
        self.y_vel = ramp(self.y_vel, self.y_vel_set, Y_VEL_RATE)
        self.yaw_rate = ramp(self.yaw_rate, self.yaw_rate_set, YAW_RATE_RATE)
        # The combined translation + yaw demand is bounded downstream, by
        # config.limit_motion_demand: it is a property of what the
        # controller can hold, not of the input device.
        self.roll_rate = ramp(self.roll_rate, self.roll_rate_set, ROLL_RATE_RATE)
        self.pitch_rate = ramp(self.pitch_rate, self.pitch_rate_set, PITCH_RATE_RATE)
        self.z_vel = ramp(self.z_vel, self.z_vel_set, Z_VEL_RATE)

        # The vertical velocity command integrates the height setpoint, so the
        # MPC gets a consistent position reference and its velocity feedforward
        if self.z_vel:
            self.z_pos_set = float(np.clip(self.z_pos_set + self.z_vel * dt,
                                           Z_POS_MIN, Z_POS_MAX))
        self.z_pos = ramp(self.z_pos, self.z_pos_set, max(Z_POS_RATE, abs(self.z_vel)))

    def status(self):
        return (
            f"vx {self.x_vel:+.2f} | vy {self.y_vel:+.2f} | vz {self.z_vel:+.2f} | "
            f"roll {self.roll_rate:+.2f} | pitch {self.pitch_rate:+.2f} | "
            f"yaw {self.yaw_rate:+.2f} | h {self.z_pos:.3f}"
        )

# --------------------------------------------------------------------------------
# Input Devices
# --------------------------------------------------------------------------------
class KeyboardInput:
    """Discrete key presses nudge the setpoints. Events come from the viewer thread."""

    name = "keyboard"

    def __init__(self, cmd: TeleopCmd):
        self.cmd = cmd

    def key_callback(self, keycode):
        cmd = self.cmd
        if keycode == ord('W'):
            cmd.x_vel_set = min(cmd.x_vel_set + X_VEL_STEP, X_VEL_LIM)
        elif keycode == ord('S'):
            cmd.x_vel_set = max(cmd.x_vel_set - X_VEL_STEP, -X_VEL_LIM)
        elif keycode == ord('A'):
            cmd.y_vel_set = min(cmd.y_vel_set + Y_VEL_STEP, Y_VEL_LIM)
        elif keycode == ord('D'):
            cmd.y_vel_set = max(cmd.y_vel_set - Y_VEL_STEP, -Y_VEL_LIM)
        elif keycode == ord('Q'):
            cmd.yaw_rate_set = min(cmd.yaw_rate_set + YAW_RATE_STEP, YAW_RATE_LIM)
        elif keycode == ord('E'):
            cmd.yaw_rate_set = max(cmd.yaw_rate_set - YAW_RATE_STEP, -YAW_RATE_LIM)
        elif keycode == ord('R'):
            cmd.z_pos_set = min(cmd.z_pos_set + Z_POS_STEP, Z_POS_MAX)
        elif keycode == ord('F'):
            cmd.z_pos_set = max(cmd.z_pos_set - Z_POS_STEP, Z_POS_MIN)
        elif keycode == ord('T'):
            cmd.z_vel_set = min(cmd.z_vel_set + Z_VEL_STEP, Z_VEL_LIM)
        elif keycode == ord('G'):
            cmd.z_vel_set = max(cmd.z_vel_set - Z_VEL_STEP, -Z_VEL_LIM)
        elif keycode == ord('L'):       # lean right
            cmd.roll_rate_set = min(cmd.roll_rate_set + ROLL_RATE_STEP, ROLL_RATE_LIM)
        elif keycode == ord('J'):       # lean left
            cmd.roll_rate_set = max(cmd.roll_rate_set - ROLL_RATE_STEP, -ROLL_RATE_LIM)
        elif keycode == ord('K'):       # nose down
            cmd.pitch_rate_set = min(cmd.pitch_rate_set + PITCH_RATE_STEP, PITCH_RATE_LIM)
        elif keycode == ord('I'):       # nose up
            cmd.pitch_rate_set = max(cmd.pitch_rate_set - PITCH_RATE_STEP, -PITCH_RATE_LIM)
        elif keycode == ord('H'):       # neutral body pose, keep driving
            cmd.recenter()
        elif keycode == ord('U'):       # real robot only: unlock the joints
            cmd.unlock_requested = True
        elif keycode == KEY_SPACE:
            cmd.stop()
        elif keycode == ord('P'):
            cmd.paused = not cmd.paused
        elif keycode == KEY_BACKSPACE:
            cmd.reset_requested = True
        elif keycode == KEY_ESCAPE:
            cmd.quit_requested = True

    def poll(self, dt):
        pass    # nothing to do, the viewer pushes events to key_callback


class TerminalKeyboardInput(KeyboardInput):
    """
    The same key map read straight from the terminal, for runs without a MuJoCo
    viewer window. Puts stdin in cbreak mode (Ctrl-C still works) and decodes
    single characters on poll(); arrow keys and other escape sequences are
    swallowed so they do not read as ESC / quit.
    """

    name = "terminal keyboard"

    def __init__(self, cmd: TeleopCmd):
        super().__init__(cmd)
        self._fd = sys.stdin.fileno()
        self._saved = None

    def start(self):
        import atexit
        import termios
        import tty

        if not sys.stdin.isatty():
            raise RuntimeError("stdin is not a terminal, cannot read keys")
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        # A crash between here and stop() would otherwise leave the shell in cbreak
        atexit.register(self.stop)

    def stop(self):
        import termios

        if self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def _read_available(self):
        chunks = []
        while select.select([sys.stdin], [], [], 0.0)[0]:
            data = sys.stdin.read(1)
            if not data:
                break
            chunks.append(data)
        return "".join(chunks)

    def poll(self, dt):
        if self._saved is None:
            return
        buf = self._read_available()
        i = 0
        while i < len(buf):
            ch = buf[i]
            i += 1
            if ch == "\x1b":
                if i < len(buf) and buf[i] == "[":
                    i += 1                      # CSI: drop the whole sequence
                    while i < len(buf) and not ("A" <= buf[i] <= "Z" or buf[i] == "~"):
                        i += 1
                    i += 1
                    continue
                self.key_callback(KEY_ESCAPE)
            elif ch in ("\x7f", "\b"):
                self.key_callback(KEY_BACKSPACE)
            elif ch == " ":
                self.key_callback(KEY_SPACE)
            elif ch.isalpha():
                self.key_callback(ord(ch.upper()))


class NullInput:
    """No input device: the commands stay at zero (the robot trots in place)."""

    name = "none"

    def __init__(self, cmd: TeleopCmd):
        self.cmd = cmd

    def key_callback(self, keycode):
        pass

    def poll(self, dt):
        pass


def _abs_capabilities(dev):
    """{abs code: AbsInfo} for a device."""
    from evdev import ecodes

    caps = dev.capabilities(absinfo=True).get(ecodes.EV_ABS, [])
    return {code: info for code, info in caps}


def _key_capabilities(dev):
    from evdev import ecodes

    return set(dev.capabilities(absinfo=False).get(ecodes.EV_KEY, []))


def _abs_name(code):
    from evdev import ecodes

    name = ecodes.ABS.get(code, str(code))
    return name[0] if isinstance(name, (list, tuple)) else name


def _btn_name(code):
    from evdev import ecodes

    name = ecodes.BTN.get(code, str(code))
    return name[0] if isinstance(name, (list, tuple)) else name


def parse_button(spec):
    """'BTN_TR' -> code. A bare integer is taken as the evdev code itself."""
    from evdev import ecodes

    spec = str(spec).strip()
    if spec.isdigit():
        return int(spec)
    code = getattr(ecodes, spec.upper(), None)
    if code is None:
        raise ValueError(f"Unknown button {spec!r} (e.g. BTN_TR, BTN_START, BTN_Z)")
    return code


def find_joystick(name=None):
    """
    Open a joystick. With no name, take the first device that looks like a
    gamepad (two absolute axes plus buttons).
    """
    from evdev import InputDevice, list_devices, ecodes

    candidates = []
    for path in sorted(list_devices()):
        try:
            dev = InputDevice(path)
        except (PermissionError, OSError):
            continue

        if name is not None:
            if dev.name == name:
                return dev
            dev.close()
            continue

        abs_codes = set(_abs_capabilities(dev))
        if {ecodes.ABS_X, ecodes.ABS_Y} <= abs_codes and _key_capabilities(dev):
            candidates.append(dev)
        else:
            dev.close()

    if name is not None:
        raise RuntimeError(f"Joystick '{name}' not found (try --list-joysticks)")
    if not candidates:
        raise RuntimeError("No joystick-like evdev device found (try --list-joysticks)")

    for dev in candidates[1:]:
        dev.close()
    return candidates[0]


def detect_axis_roles(abs_codes):
    """
    Guess which axis does what. Pads disagree a lot: XInput exposes the right
    stick as ABS_RX/ABS_RY and the triggers as ABS_Z/ABS_RZ, while DirectInput
    pads (e.g. the Logitech RumblePad 2) expose the right stick as
    ABS_Z/ABS_RZ and have no analog triggers at all.

    Returns {role: (kind, payload)} where kind is 'axis', 'triggers', 'slider'
    or 'hat'.
    """
    from evdev import ecodes as e

    roles = {}

    if e.ABS_Y in abs_codes:
        roles["forward"] = ("axis", (e.ABS_Y, -1.0))     # stick up is negative
    if e.ABS_X in abs_codes:
        roles["lateral"] = ("axis", (e.ABS_X, -1.0))     # stick right is positive, y is left

    xinput_layout = e.ABS_RX in abs_codes and e.ABS_RY in abs_codes
    used = {e.ABS_X, e.ABS_Y}

    if xinput_layout:
        roles["yaw"] = ("axis", (e.ABS_RX, -1.0))
        used.add(e.ABS_RX)
    elif e.ABS_Z in abs_codes:
        roles["yaw"] = ("axis", (e.ABS_Z, -1.0))         # DirectInput right stick X
        used.add(e.ABS_Z)
    elif e.ABS_RZ in abs_codes:
        roles["yaw"] = ("axis", (e.ABS_RZ, -1.0))        # flight stick twist
        used.add(e.ABS_RZ)
    elif e.ABS_HAT0X in abs_codes:
        roles["yaw"] = ("axis", (e.ABS_HAT0X, -1.0))
        used.add(e.ABS_HAT0X)

    # Vertical velocity: the other half of the right stick. Sliders are left out
    # on purpose - they do not self-center, so they suit an absolute height.
    for code in (e.ABS_RY, e.ABS_RZ):
        if code in abs_codes and code not in used:
            roles["heave"] = ("axis", (code, -1.0))      # stick up is negative
            used.add(code)
            break

    # Roll / pitch rates on the d-pad
    if e.ABS_HAT0X in abs_codes and e.ABS_HAT0X not in used:
        roles["roll"] = ("axis", (e.ABS_HAT0X, 1.0))     # d-pad right leans right
        used.add(e.ABS_HAT0X)
    if e.ABS_HAT0Y in abs_codes and e.ABS_HAT0Y not in used:
        roles["pitch"] = ("axis", (e.ABS_HAT0Y, 1.0))    # d-pad up (negative) lifts the nose
        used.add(e.ABS_HAT0Y)

    # Absolute height: analog triggers if there are any, else a spare slider.
    # Pads without either steer height through the vertical velocity command.
    if e.ABS_THROTTLE in abs_codes and e.ABS_BRAKE in abs_codes and e.ABS_THROTTLE not in used:
        roles["height"] = ("triggers", (e.ABS_THROTTLE, e.ABS_BRAKE))
    elif xinput_layout and e.ABS_RZ in abs_codes and e.ABS_Z in abs_codes:
        roles["height"] = ("triggers", (e.ABS_RZ, e.ABS_Z))     # RT up, LT down
    elif e.ABS_THROTTLE in abs_codes and e.ABS_THROTTLE not in used:
        roles["height"] = ("slider", (e.ABS_THROTTLE,))

    return roles


def parse_axis_override(spec):
    """'-ABS_Y' -> (code, -1.0), 'ABS_RX' -> (code, +1.0)."""
    from evdev import ecodes

    sign = 1.0
    spec = spec.strip()
    if spec.startswith("-"):
        sign, spec = -1.0, spec[1:]
    elif spec.startswith("+"):
        spec = spec[1:]

    code = getattr(ecodes, spec.upper(), None)
    if code is None:
        raise ValueError(f"Unknown absolute axis {spec!r} (e.g. ABS_X, ABS_Y, ABS_Z, ABS_RZ)")
    return code, sign


def list_joysticks():
    """Print every evdev device with absolute axes, its ranges and detected roles."""
    from evdev import InputDevice, list_devices

    found = False
    for path in sorted(list_devices()):
        try:
            dev = InputDevice(path)
        except (PermissionError, OSError) as exc:
            print(f"{path:20s} <unreadable: {exc}>")
            continue

        absinfo = _abs_capabilities(dev)
        if not absinfo:
            dev.close()
            continue

        found = True
        print(f"{path:20s} {dev.name!r}")
        for code, info in sorted(absinfo.items()):
            print(f"{'':20s}   {_abs_name(code):12s} min={info.min:<7d} max={info.max:<7d} "
                  f"flat={info.flat} value={info.value}")
        roles = detect_axis_roles(set(absinfo))
        summary = ", ".join(
            f"{role}={'/'.join(_abs_name(c) for c in payload if isinstance(c, int))}"
            for role, (_kind, payload) in roles.items()
        )
        print(f"{'':20s}   roles: {summary or 'none detected'}")
        dev.close()

    if not found:
        print("No evdev device with absolute axes found.")


class JoystickInput:
    """
    Analog joystick read through evdev. Axis ranges and roles are taken from the
    device itself (EVIOCGABS), so pads that report 0..255, 0..1023 or
    -32768..32767 all normalize correctly.
    """

    name = "joystick"

    DEADZONE = 0.08         # floor; the device's own 'flat' value wins if larger

    def __init__(self, cmd: TeleopCmd, path=None, name=None, overrides=None,
                 unlock_button=None):
        from evdev import InputDevice, ecodes

        self.ecodes = ecodes
        self.cmd = cmd

        if path is not None:
            self.dev = InputDevice(path)
        else:
            self.dev = find_joystick(name)

        self.absinfo = _abs_capabilities(self.dev)
        if not self.absinfo:
            raise RuntimeError(f"{self.dev.name!r} reports no absolute axes")

        self.roles = detect_axis_roles(set(self.absinfo))
        for role, override in (overrides or {}).items():
            if override is None:
                continue
            code, sign = parse_axis_override(override)
            if code not in self.absinfo:
                raise RuntimeError(
                    f"{self.dev.name!r} has no {_abs_name(code)} axis "
                    f"(available: {', '.join(_abs_name(c) for c in sorted(self.absinfo))})"
                )
            clash = [r for r, (_k, p) in self.roles.items()
                     if r != role and code in [c for c in p if isinstance(c, int)]]
            if clash:
                print(f"  warning: {_abs_name(code)} is also used for {', '.join(clash)}")
            # 'height' is an absolute level, every other role is a rate axis
            self.roles[role] = ("slider" if role == "height" else "axis", (code, sign))

        # Raw axis values, seeded with the device's current readings so an
        # untouched stick does not read as full deflection before its first event
        self.axes = {code: info.value for code, info in self.absinfo.items()}

        # Buttons: gamepad codes if present, flight-stick codes otherwise
        keys = _key_capabilities(self.dev)
        gamepad = (ecodes.BTN_SOUTH, ecodes.BTN_NORTH, ecodes.BTN_EAST)
        flight = (ecodes.BTN_TRIGGER, ecodes.BTN_THUMB, ecodes.BTN_THUMB2)
        self.btn_reset, self.btn_pause, self.btn_stop = gamepad if set(gamepad) <= keys else flight

        # Unlock is deliberately on a button no other role uses, and is only
        # acted on by the real-robot example. The shoulder comes first because it
        # is the one pad button whose physical position is never in doubt: on
        # DirectInput pads the code named BTN_START is just button index 11,
        # which is often a stick click rather than the button labelled START.
        if unlock_button is not None:
            self.btn_unlock = parse_button(unlock_button)
            if self.btn_unlock not in keys:
                raise RuntimeError(
                    f"{self.dev.name!r} has no {_btn_name(self.btn_unlock)} button "
                    f"(available: {', '.join(_btn_name(b) for b in sorted(keys))})")
        else:
            self.btn_unlock = next(
                (b for b in (ecodes.BTN_TR, ecodes.BTN_START, ecodes.BTN_TOP2)
                 if b in keys), None)

        # Fourth button: body pose back to neutral. Resolved *after* the other
        # three (and after unlock) so it can only ever take a code none of them
        # claimed; pads with nothing spare simply do not get it, and 'H' on the
        # keyboard still works.
        taken = {self.btn_reset, self.btn_pause, self.btn_stop, self.btn_unlock}
        self.btn_level = next(
            (b for b in (ecodes.BTN_WEST, ecodes.BTN_TOP, ecodes.BTN_PINKIE,
                         ecodes.BTN_BASE, ecodes.BTN_BASE2)
             if b in keys and b not in taken), None)

        self.reset_button = False
        self.vs_button = False
        self.picture_button = False
        self.unlock_button = False
        self.level_button = False

        # Previous button states, so a held button does not retrigger every tick
        self._reset_prev = False
        self._vs_prev = False
        self._picture_prev = False
        self._unlock_prev = False
        self._level_prev = False

        print(f"Using joystick {self.dev.name!r} on {self.dev.path}")
        print(f"  axes: " + ", ".join(
            f"{_abs_name(c)}[{i.min},{i.max}]" for c, i in sorted(self.absinfo.items())))
        print(f"  mapping: " + self.mapping_str())
        # Which physical button is which is genuinely not obvious on DirectInput
        # pads (see the btn_unlock comment), so say it rather than make the
        # operator find out by pressing things next to a live robot.
        print(f"  buttons: " + ", ".join(
            f"{name}={_btn_name(code) if code is not None else '<none>'}"
            for name, code in (("recenter", self.btn_level),
                               ("unlock", self.btn_unlock),
                               ("reset", self.btn_reset),
                               ("pause", self.btn_pause),
                               ("stop", self.btn_stop))))

    def mapping_str(self):
        parts = []
        for role in ("forward", "lateral", "yaw", "heave", "roll", "pitch", "height"):
            entry = self.roles.get(role)
            if entry is None:
                parts.append(f"{role}=<none>")
                continue
            kind, payload = entry
            codes = "/".join(_abs_name(c) for c in payload if isinstance(c, int))
            sign = "-" if any(p == -1.0 for p in payload if isinstance(p, float)) else ""
            parts.append(f"{role}={sign}{codes}" + (f"({kind})" if kind != "axis" else ""))
        return ", ".join(parts)

    def key_callback(self, keycode):
        # The viewer window is still useful for pause / reset / quit
        if keycode == KEY_ESCAPE:
            self.cmd.quit_requested = True
        elif keycode == ord('P'):
            self.cmd.paused = not self.cmd.paused
        elif keycode == ord('U'):
            self.cmd.unlock_requested = True
        elif keycode == KEY_BACKSPACE:
            self.cmd.reset_requested = True

    def _centered(self, code):
        """Axis value mapped to [-1, 1] using the device's own range, with deadzone."""
        info = self.absinfo[code]
        span = (info.max - info.min) / 2.0
        if span <= 0:
            return 0.0
        center = (info.max + info.min) / 2.0
        v = float(np.clip((self.axes[code] - center) / span, -1.0, 1.0))

        dz = max(self.DEADZONE, info.flat / span if span else 0.0)
        if abs(v) <= dz:
            return 0.0
        # Rescale so the command is continuous at the edge of the deadzone
        return float(np.sign(v) * (abs(v) - dz) / (1.0 - dz))

    def _unit(self, code):
        """Axis value mapped to [0, 1] using the device's own range (triggers/sliders)."""
        info = self.absinfo[code]
        span = info.max - info.min
        if span <= 0:
            return 0.0
        return float(np.clip((self.axes[code] - info.min) / span, 0.0, 1.0))

    def _apply_event(self, event):
        """Fold one evdev event into the cached axis and button state."""
        ecodes = self.ecodes

        if event.type == ecodes.EV_ABS and event.code in self.axes:
            self.axes[event.code] = event.value
        elif event.type == ecodes.EV_KEY and event.code == self.btn_reset:
            self.reset_button = event.value == 1
        elif event.type == ecodes.EV_KEY and event.code == self.btn_pause:
            self.vs_button = event.value == 1
        elif event.type == ecodes.EV_KEY and event.code == self.btn_stop:
            self.picture_button = event.value == 1
        elif (event.type == ecodes.EV_KEY and self.btn_unlock is not None
              and event.code == self.btn_unlock):
            self.unlock_button = event.value == 1
        elif (event.type == ecodes.EV_KEY and self.btn_level is not None
              and event.code == self.btn_level):
            self.level_button = event.value == 1

    def update(self):
        while True:
            try:
                event = self.dev.read_one()
                if event is None:
                    break
                self._apply_event(event)
            except BlockingIOError:
                break

    def get_goal(self):
        """
        Normalized commands in [-1, 1]:
        [forward, lateral, yaw, heave, roll, pitch, height_level].
        """
        goal = []
        for role in ("forward", "lateral", "yaw", "heave", "roll", "pitch"):
            entry = self.roles.get(role)
            if entry is None:
                goal.append(0.0)
            else:
                code, sign = entry[1]
                v = sign * self._centered(code)
                goal.append(v if v else 0.0)     # avoid -0.0 in the readouts

        entry = self.roles.get("height")
        if entry is None:
            goal.append(0.0)
        else:
            kind, payload = entry
            if kind == "triggers":
                up, down = payload
                goal.append(self._unit(up) - self._unit(down))
            else:   # slider
                goal.append(self._unit(payload[0]))
        return goal

    def poll(self, dt):
        self.update()
        fwd, lat, yaw, heave, roll, pitch, height = self.get_goal()
        cmd = self.cmd

        cmd.x_vel_set = float(np.clip(fwd * X_VEL_LIM, -X_VEL_LIM, X_VEL_LIM))
        cmd.y_vel_set = float(np.clip(lat * Y_VEL_LIM, -Y_VEL_LIM, Y_VEL_LIM))
        cmd.yaw_rate_set = float(np.clip(yaw * YAW_RATE_LIM, -YAW_RATE_LIM, YAW_RATE_LIM))
        cmd.z_vel_set = float(np.clip(heave * Z_VEL_LIM, -Z_VEL_LIM, Z_VEL_LIM))
        cmd.roll_rate_set = float(np.clip(roll * ROLL_RATE_LIM, -ROLL_RATE_LIM, ROLL_RATE_LIM))
        cmd.pitch_rate_set = float(np.clip(pitch * PITCH_RATE_LIM,
                                           -PITCH_RATE_LIM, PITCH_RATE_LIM))

        # An absolute height axis only writes the setpoint while the vertical
        # velocity command is idle, otherwise the two fight over it
        kind = self.roles.get("height", (None, None))[0]
        if kind is not None and cmd.z_vel_set == 0.0:
            if kind == "triggers":
                # Triggers trade off against each other around the nominal height
                z = Z_POS_NOMINAL + max(height, 0.0) * (Z_POS_MAX - Z_POS_NOMINAL) \
                                  + min(height, 0.0) * (Z_POS_NOMINAL - Z_POS_MIN)
            else:   # slider
                z = Z_POS_MIN + height * (Z_POS_MAX - Z_POS_MIN)
            cmd.z_pos_set = float(np.clip(z, Z_POS_MIN, Z_POS_MAX))

        # Rising edges only
        if self.reset_button and not self._reset_prev:
            cmd.reset_requested = True
        if self.vs_button and not self._vs_prev:
            cmd.paused = not cmd.paused
        if self.picture_button and not self._picture_prev:
            cmd.stop()
        if self.unlock_button and not self._unlock_prev:
            cmd.unlock_requested = True
        if self.level_button and not self._level_prev:
            cmd.recenter()

        self._reset_prev = self.reset_button
        self._vs_prev = self.vs_button
        self._picture_prev = self.picture_button
        self._unlock_prev = self.unlock_button
        self._level_prev = self.level_button


def monitor_joystick(path, name, overrides, unlock_button=None):
    """Print live normalized axis values so a mapping can be checked without the sim."""
    from evdev import ecodes

    cmd = TeleopCmd()
    device = JoystickInput(cmd, path=path, name=name, overrides=overrides,
                           unlock_button=unlock_button)
    print(f"  unlock button: {_btn_name(device.btn_unlock)}")
    print("\nMove the sticks and press buttons (Ctrl-C to quit). Every button press is "
          "named below, so you can pick one for --joystick-unlock:\n")
    try:
        while True:
            # Read the raw stream first so a press is named even when it is a
            # button no role is bound to
            for event in iter(device.dev.read_one, None):
                if event.type == ecodes.EV_KEY and event.value == 1:
                    print(f"\n  pressed {_btn_name(event.code)} (code {event.code})")
                device._apply_event(event)

            fwd, lat, yaw, heave, roll, pitch, height = device.get_goal()
            print(f"\rvx {fwd:+.2f} | vy {lat:+.2f} | vz {heave:+.2f} | "
                  f"roll {roll:+.2f} | pitch {pitch:+.2f} | yaw {yaw:+.2f} | "
                  f"h {height:+.2f} | buttons R{int(device.reset_button)} "
                  f"P{int(device.vs_button)} S{int(device.picture_button)} "
                  f"U{int(device.unlock_button)}   ",
                  end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def make_input(mode, cmd, joystick_path, joystick_name, overrides=None, keyboard_cls=KeyboardInput,
               unlock_button=None):
    """Build the requested input device; 'auto' falls back to the keyboard."""
    if mode == "none":
        return NullInput(cmd)

    if mode in ("joystick", "auto"):
        try:
            return JoystickInput(cmd, path=joystick_path, name=joystick_name,
                                 overrides=overrides, unlock_button=unlock_button)
        except Exception as exc:      # evdev missing, no device, no permission
            if mode == "joystick":
                raise
            print(f"Joystick unavailable ({exc}); falling back to keyboard control.")
            return keyboard_cls(cmd)

    return keyboard_cls(cmd)


def add_joystick_arguments(parser):
    """Device selection / axis override flags for the command line."""
    parser.add_argument("--joystick-path", default=None,
                        help="evdev device path (e.g. /dev/input/event13); overrides --joystick-name")
    parser.add_argument("--joystick-name", default=None,
                        help="evdev device name to look for; default takes the first gamepad found")
    parser.add_argument("--list-joysticks", action="store_true",
                        help="list evdev devices with their axis ranges and detected roles, then exit")
    parser.add_argument("--joystick-monitor", action="store_true",
                        help="print live joystick commands (no robot) to check the mapping; "
                             "also names every button as it is pressed")
    parser.add_argument("--joystick-unlock", default=None, metavar="BTN",
                        help="button that hands control to the MPC, e.g. BTN_TR or a raw "
                             "evdev code; use --joystick-monitor to find yours")
    parser.add_argument("--axis-forward", default=None, metavar="AXIS",
                        help="override the forward axis, e.g. -ABS_Y (leading '-' inverts)")
    parser.add_argument("--axis-lateral", default=None, metavar="AXIS",
                        help="override the lateral axis, e.g. -ABS_X")
    parser.add_argument("--axis-yaw", default=None, metavar="AXIS",
                        help="override the yaw axis, e.g. -ABS_Z")
    parser.add_argument("--axis-heave", default=None, metavar="AXIS",
                        help="override the vertical velocity axis, e.g. -ABS_RZ")
    parser.add_argument("--axis-roll", default=None, metavar="AXIS",
                        help="override the roll rate axis, e.g. ABS_HAT0X")
    parser.add_argument("--axis-pitch", default=None, metavar="AXIS",
                        help="override the pitch rate axis, e.g. ABS_HAT0Y")
    parser.add_argument("--axis-height", default=None, metavar="AXIS",
                        help="override the absolute body-height axis, e.g. ABS_THROTTLE")
    return parser


def axis_overrides_from_args(args):
    return {
        "forward": args.axis_forward,
        "lateral": args.axis_lateral,
        "yaw": args.axis_yaw,
        "heave": args.axis_heave,
        "roll": args.axis_roll,
        "pitch": args.axis_pitch,
        "height": args.axis_height,
    }
