"""Go2 constants, gait parameters and controller gains.

Everything tunable lives here.  Values marked ``VERIFY`` should be checked
against your own URDF / hardware before the first untethered run.
"""

from dataclasses import dataclass, field
import numpy as np

# ----------------------------------------------------------------------------
# Leg / joint ordering
# ----------------------------------------------------------------------------
# Internal order used *everywhere* in this package:
LEGS = ("FL", "FR", "RL", "RR")
FL, FR, RL, RR = 0, 1, 2, 3

# The Unitree hardware streams joints in the order FR, FL, RR, RL (hip, thigh,
# calf for each), but unitree_control_interface does NOT pass the raw vectors
# through: UnitreeControlInterface applies _urdf_to_unitree_index_array in both
# directions, so the state callback already hands us URDF order and
# send_command() expects it back.  That permutation is [3,4,5,0,1,2,9,10,11,
# 6,7,8] -- precisely the one this file used to apply a second time, which
# swaps left and right legs.  Do not reintroduce it.
#
# VERIFY on hardware anyway: hold one leg, command a small tau on index 0 and
# check that FL moves.  Getting this wrong is the single most dangerous bug here.

# ----------------------------------------------------------------------------
# Kinematics (go2_description)
# ----------------------------------------------------------------------------
HIP_X = 0.1934        # base -> hip abduction joint, longitudinal
HIP_Y = 0.0465        # base -> hip abduction joint, lateral
L1 = 0.0955           # hip abduction -> thigh joint, lateral
L2 = 0.213            # thigh length
L3 = 0.213            # calf length

# Sign of the lateral offset L1 for each leg (+1 = left)
LEG_SIDE = np.array([+1.0, -1.0, +1.0, -1.0])
# Hip abduction joint position in the base frame
HIP_OFFSET = np.array([
    [+HIP_X, +HIP_Y, 0.0],
    [+HIP_X, -HIP_Y, 0.0],
    [-HIP_X, +HIP_Y, 0.0],
    [-HIP_X, -HIP_Y, 0.0],
])

# Nominal foot position in the base frame at zero abduction: the hip joint
# offset PLUS the abduction link L1.  Dropping L1 here shrinks the stance from
# 28 cm to 9 cm wide, which no amount of MPC tuning can stabilise.
FOOT_NOMINAL = HIP_OFFSET + np.column_stack(
    (np.zeros(4), LEG_SIDE * L1, np.zeros(4)))

# Joint limits (rad), internal order, per leg [abduction, hip, knee]
Q_MIN = np.array([-1.05, -1.57, -2.72])
Q_MAX = np.array([+1.05, +3.49, -0.84])
TAU_MAX = np.array([23.7, 23.7, 45.43])   # N.m, knee has a 1.5x reduction

# ----------------------------------------------------------------------------
# Single rigid body model
# ----------------------------------------------------------------------------
MASS = 16.0
GRAVITY = 9.81
# Composite inertia about the CoM at nominal stance, body frame.  These are NOT
# the trunk-only values from the URDF -- the legs contribute ~30% of Iyy.
# Recompute for your robot with:
#     import pinocchio as pin
#     Ig = pin.ccrba(model, data, q_nom, np.zeros(model.nv))[:3, :3]  # top-left block
INERTIA = np.diag([0.0792, 0.2085, 0.2265])   # VERIFY
INERTIA_INV = np.linalg.inv(INERTIA)

MU = 0.5                  # friction coefficient (pyramid approximation)
FZ_MIN = 5.0              # keep a little preload so contact is not lost
FZ_MAX = 180.0            # ~1.2 * m * g on a single foot

# ----------------------------------------------------------------------------
# Nominal posture
# ----------------------------------------------------------------------------
BODY_HEIGHT = 0.4        # nominal CoM height above the contact plane.  Also the
                          # LIPM height the DCM planner takes omega from, so the
                          # teleop height stick is initialised here rather than at
                          # teleop.Z_POS_NOMINAL.
# Standing pose the interface's start routine drives to, URDF order.  These are
# go2_ros2's proven q_base: the rear legs sit slightly further under the body,
# and every joint stays inside the watchdog's limits while the robot is folded
# on the floor, so the go-to-start routine can lift it from a collapse.
Q_STAND = np.array([0.0, 0.96, -1.8385,
                    0.0, 0.96, -1.8385,
                    0.0, 1.007, -1.8385,
                    0.0, 1.007, -1.8385])
# ----------------------------------------------------------------------------
# Gait -- the part that stays hardcoded
# ----------------------------------------------------------------------------
# Fixed contact *sequence*: two diagonal pairs alternating.  The DCM QP adapts
# the phase *durations*, it cannot reorder or insert phases.
SWING_PAIRS = ((FL, RR), (FR, RL))

T_STEP_NOM = 0.25         # nominal swing phase duration
T_STEP_MIN = 0.01         # lower bound handed to the timing QP
T_STEP_MAX = 0.60         # upper bound; hitting it is the "don't step" signal
T_DOUBLE = 0.04           # double-support overlap between phases
SWING_HEIGHT = 0.08       # apex clearance
COMMIT_FRACTION = 0.55    # after this much of the swing, tau is latched

# Standing / walking hysteresis
V_CMD_DEADBAND = 0.04     # m/s below which we consider the command "stop"
W_CMD_DEADBAND = 0.10     # rad/s
DCM_MARGIN_STAND = 0.035  # m: DCM this far inside support -> allowed to stand
DCM_MARGIN_WALK = 0.075   # m: DCM this far outside -> must start stepping
STAND_DWELL = 0.25        # s, minimum time spent standing before stepping again

# ----------------------------------------------------------------------------
# MPC
# ----------------------------------------------------------------------------
MPC_DT = 0.05            # horizon discretisation
MPC_HORIZON = 4          # -> 0.36 s lookahead, straddles one step boundary
MPC_RATE = 200.0           # Hz

# State weights: [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
MPC_Q_DIAG = np.array([80.0, 80.0, 30.0,
                       1.0, 1.0, 220.0,
                       1.5, 1.5, 3.0,
                       12.0, 12.0, 12.0,
                       0.0])
MPC_R_FORCE = 2e-4        # force regularisation
MPC_R_DFORCE = 8e-4       # penalty on force changes between knots (smoothing)

# ----------------------------------------------------------------------------
# QP solver settings (proxsuite, both QPs)
# ----------------------------------------------------------------------------
# Warm start from the previous solve.  Consecutive MPC problems differ only by
# one control period, so the last iterate is a good guess and the solve gets
# both faster and steadier.  Turn it off to measure a cold solve, or if you
# suspect the warm start is dragging the solution along a stale trajectory.
#
# Note both solvers deliberately DROP the warm start after a failed solve:
# seeding the next problem from the iterate of a genuinely failed one makes the
# failure self-sustaining.
QP_WARM_START = False

# Convex MPC: 144 variables, 336 inequalities, solved every MPC_RATE.  It has a
# hard real-time budget, so it is tuned loose and capped -- a slightly
# inaccurate force applied on time beats an exact one that misses the tick.
# Watch `mpc` and `it` in the status line: iterations pinned at MPC_QP_MAX_ITER
# means the cap is binding and the solution is whatever the solver had reached.
MPC_QP_EPS_ABS = 1e-5
MPC_QP_EPS_REL = 0.0      # 0 disables the relative criterion (absolute only)
MPC_QP_MAX_ITER = 2000

# DCM step planner: 5 variables, 2 equalities.  Tiny, so it can afford a tight
# tolerance -- and it wants one, because tau is exponential and a loose solve
# turns into a visible timing error.
DCM_QP_EPS_ABS = 1e-6
DCM_QP_EPS_REL = 0.0
DCM_QP_MAX_ITER = 2000

# ----------------------------------------------------------------------------
# Low level
# ----------------------------------------------------------------------------
CONTROL_RATE = 500.0
JOINT_FILTER_HZ = 200.0   # interface low pass on the measured joint state

KP_SWING = np.array([28.0, 28.0, 28.0])
KD_SWING = np.array([0.9, 0.9, 0.9])
KP_STANCE = np.array([0.0, 0.0, 0.0])     # pure torque on stance
KD_STANCE = np.array([1.2, 1.2, 1.2])     # damping only, fights encoder noise
GAIN_RAMP = 0.035                           # s, blend across contact transitions

# Raibert / DCM planner weights
W_STEP_LOCATION = 1.0
W_STEP_TIMING = 1.0
W_DCM_OFFSET = 12.0
STEP_REACH_X = 0.2       # kinematic box on the foothold, relative to nominal
STEP_REACH_Y = 0.10

# Safety
MAX_TILT = 0.6            # rad, |roll| or |pitch| beyond this -> damping mode
STATE_TIMEOUT = 0.10      # s without odometry -> damping mode
ESTOP_KD = 3.0            # joint damping applied once stopped

# ----------------------------------------------------------------------------
# State estimation
# ----------------------------------------------------------------------------
# 'leg_odometry'  IMU attitude + stance-foot odometry, the only option on
#                 hardware (go2_odometry is not installed here)
# 'truth'         the simulator's /odometry/filtered, to isolate estimation error
STATE_SOURCE = "leg_odometry"
FOOT_RADIUS = 0.022       # foot frame height when resting on flat ground
# 25 Hz let touchdown transients through to foot placement and cost go2_ros2 a
# fall at speed; 10 Hz filters them for ~16 ms of extra lag.
VEL_FILTER_HZ = 10.0
HEIGHT_FILTER_HZ = 20.0
# Foot force above which a planned stance foot is trusted.  unitree_simulation
# reports a constant 39.4 N on contact, so in sim this is a contact flag only.
CONTACT_FORCE_THRESHOLD = 20.0

# ----------------------------------------------------------------------------
# Handover: settle on Q_STAND, unlock, then start the gait clock
# ----------------------------------------------------------------------------
SETTLE_DQ = 0.05          # joint speed below which the robot counts as settled
SETTLE_TIME = 0.5         # s it must stay settled before handover
# The interface blends kp 150 -> 0 over this much WALL time.  During the blend
# the position hold and the MPC's stance forces add, roughly 2 m g, which
# launches the robot -- keep it short.
UNLOCK_TRANSITION = 0.01
HOLD_KP = 100.0           # position hold on Q_STAND before handover
HOLD_KD = 1.0
JOINT_KD = 0.0            # motor-level damping added to every computed torque


# ----------------------------------------------------------------------------
# Operator command envelope
# ----------------------------------------------------------------------------
# This block is the single source of truth for the operator envelope.  The
# shared convex_mpc.teleop module carries its own limits (tuned for go2_ros2);
# controller_node pushes the values below into it at start-up via
# apply_teleop_limits(), so full stick deflection means VX_MAX here and the
# clip afterwards is a no-op rather than a second, disagreeing limit.
VX_MAX = 2.0
VY_MAX = 1.0
WZ_MAX = 2.0
# Height command range for the height stick / heave axis.  The nominal sits at
# BODY_HEIGHT so the LIPM omega and the operator's neutral agree.
HEIGHT_MIN = 0.20
HEIGHT_MAX = 0.34
Z_VEL_MAX = 0.15          # m/s, heave axis
ROLL_RATE_MAX = 1.0       # rad/s, how fast the sticks lean the body
PITCH_RATE_MAX = 1.0
# Slew limits on the commands handed to the planner.  These are the "feel" of
# the pad: how fast a stick flick becomes a velocity the planner chases.
VX_SLEW = 1.5             # m/s^2
VY_SLEW = 1.0
WZ_SLEW = 6.0             # rad/s^2
HEIGHT_SLEW = 0.15        # m/s
# Combined horizontal demand |vx| + |vy| + |wz|, scaled down as a triple when
# exceeded.  Translation and yaw are each survivable well past this alone, but
# together they bank the robot out of the turn.  0 disables the limit.
MOTION_DEMAND_LIM = 1e3
# Attitude reference the roll/pitch sticks integrate towards, rad.  The MPC
# tracks it through MPC_Q_DIAG's roll/pitch weights.
ROLL_PITCH_REF_LIM = 0.4


@dataclass
class CommandInput:
    """Operator command: body-frame twist, body height and attitude offset."""
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    height: float = BODY_HEIGHT
    roll_ref: float = 0.0
    pitch_ref: float = 0.0

    def is_idle(self) -> bool:
        return (abs(self.vx) < V_CMD_DEADBAND
                and abs(self.vy) < V_CMD_DEADBAND
                and abs(self.wz) < W_CMD_DEADBAND)


def recompute_derived():
    """Rebuild the constants that are computed from other constants.

    ``python -m zmp_planner --set L1=0.1`` writes the module attribute, but
    FOOT_NOMINAL was already built from the old value at import time.  The CLI
    calls this after applying overrides so a derived quantity never disagrees
    with what it was derived from.
    """
    global HIP_OFFSET, FOOT_NOMINAL, INERTIA_INV
    HIP_OFFSET = np.array([
        [+HIP_X, +HIP_Y, 0.0],
        [+HIP_X, -HIP_Y, 0.0],
        [-HIP_X, +HIP_Y, 0.0],
        [-HIP_X, -HIP_Y, 0.0],
    ])
    FOOT_NOMINAL = HIP_OFFSET + np.column_stack(
        (np.zeros(4), LEG_SIDE * L1, np.zeros(4)))
    INERTIA_INV = np.linalg.inv(INERTIA)


@dataclass
class RobotState:
    """Everything the controller needs, in a consistent frame set."""
    t: float = 0.0
    q: np.ndarray = field(default_factory=lambda: np.zeros(12))
    dq: np.ndarray = field(default_factory=lambda: np.zeros(12))
    p_base: np.ndarray = field(default_factory=lambda: np.zeros(3))     # world
    quat: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0, 1.0]))
    v_base: np.ndarray = field(default_factory=lambda: np.zeros(3))     # world
    w_base: np.ndarray = field(default_factory=lambda: np.zeros(3))     # world
    odom_stamp: float = -1.0
