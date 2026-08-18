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

MU = 0.8                  # friction coefficient (pyramid approximation)
FZ_MIN = 5.0              # keep a little preload so contact is not lost
FZ_MAX = 180.0            # ~1.2 * m * g on a single foot

# ----------------------------------------------------------------------------
# Nominal posture
# ----------------------------------------------------------------------------
BODY_HEIGHT = 0.30        # nominal CoM height above the contact plane.  Also the
                          # LIPM height the DCM planner takes omega from, so the
                          # teleop height stick is initialised here rather than at
                          # teleop.Z_POS_NOMINAL -- which is why it MUST lie inside
                          # [HEIGHT_MIN, HEIGHT_MAX].  It did not (0.40 against a
                          # 0.34 ceiling): the setpoint started at 0.40 and snapped
                          # down to the ceiling the first time the height axis
                          # moved, sinking the body 6 cm at HEIGHT_SLEW.  That is
                          # the "legs slowly collapse while standing" report.
                          # validate() now refuses the inconsistent combination.
                          # 0.40 is also unusable on its own terms: with the knee
                          # clamped at Q_MAX[2] the base tops out at 0.411 m, so it
                          # stood 11 mm from the joint limit with no knee margin
                          # left for swing, and omega was computed 8 % low.
# Standing pose the interface's start routine drives to, URDF order.  The rear
# legs sit slightly further under the body,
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

# The DCM QP is the authority on step duration; these are its reference and its
# bounds.  T_STEP_NOM is the swing the robot prefers when nothing is wrong, and
# the QP shortens it on demand -- 0.25 s median cruising, down to ~0.15 s
# recovering from a 0.55 m/s shove.
#
# A SLOW GAIT IS BOUGHT WITH T_DOUBLE, NOT WITH T_STEP_NOM.  Both lower the step
# frequency, but they are not interchangeable: a trot's diagonal support is a
# line with essentially no lateral margin, so a longer *swing* is a longer fall
# sideways, while a longer *double support* is more time on a real four-foot
# polygon where the MPC has full authority.  Measured at a matched 1.25 Hz,
# putting the time into T_DOUBLE instead of T_STEP_NOM is worth ~0.03 m of DCM
# margin, ~25 points of timing-adaptation range, and better speed tracking.
#
# So: to go slower, raise T_DOUBLE.  Measured (T_STEP_NOM 0.28, 0.55 m/s shove
# swept across 8 gait phases, all survived):
#
#   T_DOUBLE   achieved Hz   swing the QP picks   DCM margin med/worst
#     0.04        1.76             0.244            -0.129 / -0.190
#     0.08        1.59             0.235            -0.114 / -0.194
#     0.12        1.45             0.225            -0.117 / -0.211
#     0.16        1.34             0.214            -0.141 / -0.221   <- default
#     0.22        1.19             0.199            -0.152 / -0.272
#     0.28        1.08             0.184            -0.175 / -0.273
#
# Note the third column: as the overlap grows the QP *shortens* the swing on its
# own, because the DCM has built up more by the time the pair lifts.  It keeps
# the exposed phase short and lets the safe phase absorb the extra time, which
# is the behaviour we wanted out of giving it timing authority in the first
# place.  0.22 and 0.28 both survive if you want slower still -- the cost is
# worst-case margin, and sim_check is optimistic about swing tracking, so buy
# that on hardware rather than here.  Raising T_STEP_NOM instead degrades margin
# monotonically and buys nothing.
T_STEP_NOM = 0.3         # preferred swing duration, not a fixed one
T_STEP_MIN = 0.12         # floor: below this the swing leg cannot track the arc,
                          # and a foothold the leg never reaches is worse than a
                          # late one.  Was 0.01, which the QP could have asked for.
T_STEP_MAX = 0.60         # upper bound; hitting it is the "don't step" signal
T_DOUBLE = 0.05           # all-contact overlap -- the slow-gait knob, see above.
                          # 0.28 + 0.16 -> 1.14 Hz.
SWING_HEIGHT = 0.08       # apex clearance
COMMIT_FRACTION = 0.55    # after this much of the swing, tau is latched

# Standing / walking hysteresis
V_CMD_DEADBAND = 0.2     # m/s below which we consider the command "stop"
W_CMD_DEADBAND = 0.20     # rad/s
# Both thresholds are applied to the DCM PREDICTED DCM_LOOKAHEAD ahead, against
# the ALL-STANCE polygon -- see DcmStepPlanner.margin_ahead.  Judging the DCM
# *now* instead is what made a standing robot wait until it was falling before
# lifting a foot.  DCM_MARGIN_STAND > DCM_MARGIN_STEP is the hysteresis band and
# validate() enforces the ordering.
#
# How far ahead to predict.  This used to borrow T_STEP_NOM, which quietly made
# the balance decision a hostage of the gait tuning: the DCM grows
# e^(omega*lead), so at omega 6.26 and T_STEP_NOM 0.5 the decision rode a 22.9x
# extrapolation and fired at 0.04 m/s of drift -- under the estimator's own
# noise floor, so the robot stepped on noise and looked drunk.  Its own constant
# now.  The honest value is the time until a foot could actually be DOWN, which
# under a disturbance is nearer T_STEP_MIN than T_STEP_NOM because the QP
# retimes.  Run `--dump-config` after changing BODY_HEIGHT: omega moves with it
# and so does everything below.
#
#   lead   growth   sideways push that draws a step (at BODY_HEIGHT 0.25)
#   0.15    2.6x            0.35 m/s
#   0.25    4.8x            0.19 m/s      <- default
#   0.35    9.0x            0.10 m/s
#   0.50   22.9x            0.04 m/s      (what it was, far too twitchy)
DCM_LOOKAHEAD = 0.15
DCM_MARGIN_STEP = 0.0     # m: leave STAND once the predicted DCM is outside
DCM_MARGIN_STAND = 0.05   # m: return to STAND only once it is this far inside
STAND_DWELL = 0.25        # s, minimum time spent standing before stepping again

# ----------------------------------------------------------------------------
# MPC
# ----------------------------------------------------------------------------
MPC_DT = 0.05            # horizon discretisation
# Lookahead has to cover most of a half-cycle (T_STEP_NOM + T_DOUBLE) so the
# MPC sees the next liftoff coming and can load the diagonal pair before the
# other two leave.  At 4 x 0.05 = 0.20 s against a 0.47 s half-cycle it did not,
# and the body dropped at every transition: measured z swing 12.4 mm, against
# 4.4 mm at 6 knots.  Longer is NOT better -- beyond the current phase the
# contact table extrapolates with NOMINAL durations, and the QP trusts that, so
# 8 and 10 knots were both worse again (15 mm, 28 mm at 0.7 m/s).  The sweet
# spot is roughly 0.7-0.8 of a half-cycle; validate() warns outside that.
MPC_HORIZON = 6          # -> 0.30 s lookahead
MPC_RATE = 200.0          # Hz.  Short horizon + high rate is what fits the
                          # real robot's 20 ms watchdog: see the README.

# State weights: [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
MPC_Q_DIAG = np.array([80.0, 80.0, 30.0,
                       1.0, 1.0, 220.0,
                       1.5, 1.5, 3.0,
                       12.0, 12.0, 12.0,
                       0.0])
MPC_R_FORCE = 2e-4        # force regularisation
MPC_R_DFORCE = 8e-4       # penalty on force changes between knots (smoothing)

# Offset-free term.  The MPC has no integral action -- it re-solves an open-loop
# problem every tick -- so any CONSTANT model error becomes a CONSTANT tracking
# offset that never washes out: a steady bank into the direction of travel, a
# height that sits off the command.  ConvexMpc estimates the residual wrench the
# model is missing (from its own one-step prediction error) and plans against it.
# That single term absorbs a mass error, an inertia error, swing-leg reaction the
# massless-leg SRBD cannot see, and an IMU tilt bias, without needing to know
# which of them it is.
#
# FILTER_HZ is the only real knob and it wants to be SLOW -- slower than feels
# reasonable.  The residual it is chasing is a BIAS, while the tick-to-tick
# prediction error is dominated by touchdown impacts, which arrive at the step
# rate 1/(T_STEP_NOM + 2*T_DOUBLE) -- 2.5 Hz as tuned.  Anything within about a
# decade of that lets per-step content into the estimate, which the QP then
# leans the body to cancel, and the robot dances at gait frequency.  0.5 Hz was
# a factor of 5 below the step rate and did exactly that on hardware.  0.1 Hz
# is a factor of 25, ~1.6 s time constant, ~5 s to settle -- slow next to a gait
# cycle, instant next to the drift it exists to remove.  Re-check it after
# changing T_STEP_NOM or T_DOUBLE; validate() enforces the ratio.
# The clamps are the safety net -- a runaway estimate is indistinguishable from
# a real disturbance to the QP, which will happily lean the body to cancel it.
# F_MAX 40 N is ~25 % of body weight, M_MAX 15 Nm is body weight on a 0.1 m arm.
MPC_DIST_ENABLE = True
MPC_DIST_FILTER_HZ = 0.1
MPC_DIST_F_MAX = 40.0     # N, per body axis
MPC_DIST_M_MAX = 15.0     # Nm, per body axis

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

# Convex MPC: 48 variables, 112 inequalities, solved every MPC_RATE.  It has a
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

# Raibert / DCM planner weights.
#
# These are NOT comparable at face value: the QP's timing variable is
# tau = exp(omega*T) ~ 5 and moves by O(1), while the foothold moves by O(0.05 m),
# so equal weights make the timing term ~400x the stiffer of the two and freeze
# tau outright.  At W_STEP_TIMING = 1.0 the measured step duration was constant
# to the millisecond even under a 0.55 m/s shove -- the QP had the authority on
# paper and none of it in practice.
#
# 0.01 buys the shape we actually want: ~9 % duration spread in steady walking
# (quiet), ~58 % when shoved (responsive).  Lower it further and the gait starts
# retiming continuously even undisturbed, which chatters the MPC contact table.
W_STEP_LOCATION = 1.0
W_STEP_TIMING = 1e-2
W_DCM_OFFSET = 12.0
# Kinematic box on the foothold, relative to nominal, in the BODY frame.
# At BODY_HEIGHT the leg's absolute horizontal reach is about 0.25 m (knee
# clamped at Q_MAX[2]), so X sits at ~56 % of it and leaves the IK real margin;
# 0.2 was 78 % and put the leg near-singular at full stretch.
# Y must stay well under the 0.142 m nominal half-track, or a swing foot can be
# placed on the far side of the centreline and collide with its neighbour.
STEP_REACH_X = 0.1
STEP_REACH_Y = 0.06

# Safety
MAX_TILT = 1.0            # rad, |roll| or |pitch| beyond this -> damping mode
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
# The ground height under the robot is taken from the feet currently in contact
# -- which during a trot is a different PAIR every step.  Any per-foot height
# error therefore lands in the MPC's height reference as a square wave at the
# step frequency (a plausible +-5 mm spread gives ~2.5 mm), and the MPC tracks
# it faithfully.  Terrain is a slowly varying quantity, so filter it: the
# reference should follow the ground, not the contact schedule.
TERRAIN_FILTER_HZ = 1.0

# Fraction of the leg's horizontal workspace that foot_excursion() aims at when
# it bounds the step duration.  Not 1.0, and not just for safety margin: the
# model UNDER-predicts the real excursion by a median 1.6x (up to 2.4x) against
# measurement, because at speed the foothold does not land symmetrically about
# the hip.  0.65 was measured, not guessed -- it pulls vx 0.8 / wz 2.0 from
# 0.348 m (past the 0.315 m leg) back to 0.276 m, and vx 1.2 / wz 3.0 from
# 0.370 to 0.302, while leaving cases the bound was not binding on untouched.
# Below ~0.65 buys nothing: by then the step is pinned at T_STEP_MIN and there
# is no cadence left to trade.
REACH_BUDGET = 0.65
# 25 Hz let touchdown transients through to foot placement and cost an earlier
# controller a fall at speed; 10 Hz filters them for ~16 ms of extra lag.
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
# This block is the single source of truth for the operator envelope.  teleop.py
# carries its own module-level limits; controller_node pushes the values below
# into it at start-up via apply_teleop_limits(), so full stick deflection means
# VX_MAX here and the clip afterwards is a no-op rather than a second,
# disagreeing limit.
VX_MAX = 1.5
VY_MAX = 1.0
WZ_MAX = 3.0
# Height command range for the height stick / heave axis.  The nominal sits at
# BODY_HEIGHT so the LIPM omega and the operator's neutral agree.
HEIGHT_MIN = 0.22
HEIGHT_MAX = 0.36         # the knee clamp puts the hard ceiling at 0.411 m; stay
                          # well under it so swing IK keeps a usable knee angle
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


def limit_motion_demand(x_vel, y_vel, yaw_rate, limit=MOTION_DEMAND_LIM):
    """Scale (vx, vy, yaw_rate) down together until their sum fits under limit.

    Idempotent, so it costs nothing to apply more than once.  limit <= 0
    disables it.
    """
    demand = abs(x_vel) + abs(y_vel) + abs(yaw_rate)
    if limit <= 0.0 or demand <= limit:
        return x_vel, y_vel, yaw_rate
    scale = limit / demand
    return x_vel * scale, y_vel * scale, yaw_rate * scale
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
    global HIP_OFFSET, FOOT_NOMINAL
    HIP_OFFSET = np.array([
        [+HIP_X, +HIP_Y, 0.0],
        [+HIP_X, -HIP_Y, 0.0],
        [-HIP_X, +HIP_Y, 0.0],
        [-HIP_X, -HIP_Y, 0.0],
    ])
    FOOT_NOMINAL = HIP_OFFSET + np.column_stack(
        (np.zeros(4), LEG_SIDE * L1, np.zeros(4)))


def workspace_horizontal():
    """How far from its hip a foot can be placed, at BODY_HEIGHT, in metres.

    The knee clamp Q_MAX[2] fixes the longest the leg can be; what is left over
    after holding the body up is what is available sideways.
    """
    span = L2 * np.cos(-Q_MAX[2] / 2.0) + L3 * np.cos(Q_MAX[2] / 2.0)
    drop = BODY_HEIGHT - FOOT_RADIUS
    return float(np.sqrt(max(span ** 2 - drop ** 2, 0.0)))


def foot_excursion(vx, vy, wz, stance=None):
    """How far a foot travels relative to its own hip over one stance phase.

    STEP_REACH bounds where a foot *lands*.  It says nothing about the rest of
    the cycle: the foot is then planted for a whole stance while the body drives
    past it, so by liftoff it sits roughly half a stride behind its own hip, and
    that is what actually has to fit inside the leg.  Translation contributes
    half the stride; yaw contributes the chord the hip sweeps, which is NOT
    halved because a rotating body carries the hip away from a foot the planner
    placed for the body's attitude at touchdown.

    Matches measurement within a few mm at 0.35 / 0.90 m/s and at 3 rad/s yaw.
    """
    if stance is None:
        stance = T_STEP_NOM + 2.0 * T_DOUBLE
    r_hip = float(np.linalg.norm(FOOT_NOMINAL[0][:2]))
    translation = np.hypot(vx, vy) * stance / 2.0
    # Clamp the half-angle at pi/2 so this stays monotonic in stance; past a
    # quarter turn the foot is hopelessly out anyway and the inverse below only
    # needs the function to be increasing.
    half = min(abs(wz) * stance / 2.0, 0.5 * np.pi)
    rotation = 2.0 * r_hip * np.sin(half)
    return float(np.hypot(translation, rotation))


def max_stance_for_reach(vx, vy, wz, budget=None):
    """Longest stance phase whose foot excursion still fits inside the leg.

    This is what couples YAW into the step-timing decision.  The DCM recursion
    is purely translational, so a spinning robot puts no pressure on tau at all:
    with the CoM barely moving, (xi_0 - u_0) * tau stays near zero whatever tau
    does, the reach box never binds, and the planner happily holds a long step
    while the legs sweep round and hit each other.  Forward motion has never had
    this problem because it pushes the DCM out and the box does bind.

    Bounding the stance bounds the sweep, and handing that bound to the QP as a
    tau_max turns "the legs are going too far" into "take the step sooner" --
    which is the same answer the box already produces for translation.

    foot_excursion is monotonic in stance, so a short bisection inverts it.
    """
    limit = (REACH_BUDGET if budget is None else budget) * workspace_horizontal()
    lo = T_STEP_MIN + 2.0 * T_DOUBLE
    hi = T_STEP_MAX + 2.0 * T_DOUBLE
    if foot_excursion(vx, vy, wz, hi) <= limit:
        return hi
    if foot_excursion(vx, vy, wz, lo) >= limit:
        return lo
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if foot_excursion(vx, vy, wz, mid) <= limit:
            lo = mid
        else:
            hi = mid
    return lo


def validate():
    """Reject configurations whose constants disagree with each other.

    Every check here exists because the inconsistency it catches shipped once
    and cost a run.  None of them are reachable by reading a single constant --
    they are all relations between two, which is exactly the kind of thing a
    ``--set`` sweep breaks silently.  Raises ValueError listing every problem
    rather than the first, so one run of ``--dump-config`` tells you all of it.

    Returns a list of *warnings*: things that are survivable but will bite at
    the edge of the envelope, as opposed to combinations that are simply
    inconsistent.  The operator limits are warnings rather than errors because
    they are limits, not commands -- the robot only reaches them at full stick.
    """
    bad = []
    warn = []

    # The teleop height stick is initialised at BODY_HEIGHT but clamped into
    # [HEIGHT_MIN, HEIGHT_MAX].  Outside the window the setpoint snaps to the
    # ceiling the first time the axis moves and the body sinks the difference.
    if not (HEIGHT_MIN <= BODY_HEIGHT <= HEIGHT_MAX):
        bad.append(f"BODY_HEIGHT {BODY_HEIGHT} outside the operator window "
                   f"[{HEIGHT_MIN}, {HEIGHT_MAX}]: the height setpoint would "
                   f"snap to the nearest bound and sink the body")

    # A foothold may not be placed on the far side of the body centreline.
    half_track = float(np.min(np.abs(FOOT_NOMINAL[:, 1])))
    if STEP_REACH_Y >= half_track:
        bad.append(f"STEP_REACH_Y {STEP_REACH_Y} >= nominal half-track "
                   f"{half_track:.3f}: a swing foot can cross the centreline "
                   f"into its neighbour")

    # Both reach limits have to fit inside the leg's horizontal workspace at the
    # commanded height, with the knee held at its clamp.
    drop = BODY_HEIGHT - FOOT_RADIUS
    span = L2 * np.cos(-Q_MAX[2] / 2.0) + L3 * np.cos(Q_MAX[2] / 2.0)
    if drop >= span:
        bad.append(f"BODY_HEIGHT {BODY_HEIGHT} needs a hip-to-foot drop of "
                   f"{drop:.3f} m but the knee clamp Q_MAX[2]={Q_MAX[2]} allows "
                   f"only {span:.3f} m (max base height {span + FOOT_RADIUS:.3f})")
    else:
        horiz = float(np.sqrt(span ** 2 - drop ** 2))
        if max(STEP_REACH_X, STEP_REACH_Y) > 0.8 * horiz:
            bad.append(f"reach box ({STEP_REACH_X}, {STEP_REACH_Y}) exceeds 80 % "
                       f"of the {horiz:.3f} m horizontal workspace at "
                       f"BODY_HEIGHT: the IK will run out of leg")

    # Stand/walk hysteresis has to have a band, in the right direction.
    step_hz = 1.0 / (T_STEP_NOM + 2.0 * T_DOUBLE)
    if MPC_DIST_ENABLE and MPC_DIST_FILTER_HZ > 0.1 * step_hz:
        warn.append(f"MPC_DIST_FILTER_HZ {MPC_DIST_FILTER_HZ} against a "
                   f"{step_hz:.2f} Hz step rate: the residual estimate needs to "
                   f"sit a decade below touchdown (<= {0.1 * step_hz:.2f} Hz) or "
                   f"it absorbs per-step content and the QP leans the body to "
                   f"cancel it -- the robot dances at gait frequency")
    if DCM_MARGIN_STAND <= DCM_MARGIN_STEP:
        bad.append(f"DCM_MARGIN_STAND {DCM_MARGIN_STAND} <= DCM_MARGIN_STEP "
                   f"{DCM_MARGIN_STEP}: no hysteresis, the gait will chatter "
                   f"between standing and stepping")

    # The operator envelope has to fit inside the leg.  This is the one that
    # looks like "the reach box does not work": STEP_REACH bounds the touchdown
    # point and holds to a couple of mm, but the foot's excursion from its hip
    # is set at LIFTOFF by how far the body drove during stance, and nothing in
    # the planner bounds that.  Ask for more than the leg has and the swing IK
    # simply clamps.
    horiz = workspace_horizontal()
    stance = T_STEP_NOM + 2.0 * T_DOUBLE
    for name, lim, args in (("VX_MAX", VX_MAX, (VX_MAX, 0.0, 0.0)),
                            ("VY_MAX", VY_MAX, (0.0, VY_MAX, 0.0)),
                            ("WZ_MAX", WZ_MAX, (0.0, 0.0, WZ_MAX))):
        need = foot_excursion(*args)
        if need > 0.9 * horiz:
            usable = lim * 0.9 * horiz / need if need > 0 else lim
            warn.append(f"{name} {lim} needs {need:.3f} m of hip-relative foot "
                        f"travel over a {stance:.2f} s stance, but the leg only "
                        f"has {horiz:.3f} m -- the swing IK clamps above about "
                        f"{usable:.2f}. Lower it, or shorten the stance "
                        f"(T_STEP_NOM / T_DOUBLE)")

    # Lookahead against the gait period -- see MPC_HORIZON.
    half_cycle = T_STEP_NOM + T_DOUBLE
    look = MPC_HORIZON * MPC_DT
    if not (0.6 * half_cycle <= look <= 1.0 * half_cycle):
        warn.append(f"MPC lookahead {look:.2f} s against a {half_cycle:.2f} s "
                    f"half-cycle: aim for 0.7-0.8 of it ({0.7*half_cycle:.2f}-"
                    f"{0.8*half_cycle:.2f} s). Too short and the MPC cannot see "
                    f"the next liftoff; too long and it over-trusts the "
                    f"nominal-duration extrapolation past the current phase")

    # The timing QP's bounds have to bracket its own reference.
    if not (T_STEP_MIN <= T_STEP_NOM <= T_STEP_MAX):
        bad.append(f"T_STEP_NOM {T_STEP_NOM} outside [{T_STEP_MIN}, {T_STEP_MAX}]")
    if T_STEP_MIN < 0.06:
        bad.append(f"T_STEP_MIN {T_STEP_MIN} is shorter than a swing leg can "
                   f"track; the QP will ask for footfalls the robot cannot make")

    if bad:
        raise ValueError("inconsistent configuration:\n  - " + "\n  - ".join(bad))
    return warn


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
