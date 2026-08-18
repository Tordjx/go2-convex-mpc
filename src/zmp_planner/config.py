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

MU = 0.5                  # friction coefficient (pyramid approximation)
FZ_MIN = 5.0              # keep a little preload so contact is not lost
FZ_MAX = 180.0            # ~1.2 * m * g on a single foot

# ----------------------------------------------------------------------------
# Nominal posture
# ----------------------------------------------------------------------------
BODY_HEIGHT = 0.25        # nominal CoM height above the contact plane.  Also the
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
# bounds.  T_STEP_NOM is the swing the robot PREFERS when nothing is wrong; it is
# tau_nom in the QP's cost, so the QP is free to leave it and does.
#
# HOW THE "SLOW GAIT THAT SPEEDS UP WHEN IT HAS TO" ACTUALLY WORKS.  Three things
# can shorten a step, and only one of them should:
#
#   1. max_stance_for_reach()  <- this one.  The leg has a finite sweep, so above
#      some speed a 0.5 s swing simply does not fit and the stance must shorten.
#      It is velocity-scheduled, physical, and tuned by REACH_BUDGET (see there
#      for the measured schedule -- 0.5 s below ~0.45 m/s, 0.29 s at 0.7,
#      0.19 s at 1.0).
#   2. The reach box binding.  This used to be the dominant one and it was an
#      accident: STEP_REACH_X = 0.06 was narrower than the foothold the planner
#      itself was aiming at, so the box clipped the reference and the QP escaped
#      through tau.  The gait was permanently short (0.216 s at 0.7 m/s, pinned
#      at T_STEP_MIN by 1.1) for no physical reason.  See STEP_REACH_X.
#   3. A disturbance pushing the DCM out.  This is the emergency response and it
#      is what step-timing adaptation is FOR.
#
# With (2) removed, (1) sets the cadence and (3) is left with the range it needs.
#
# THE PRICE OF A SLOW GAIT, measured, because it is not free: a longer swing at a
# given speed is a longer stance, which is more hip-relative excursion AND more
# time balancing on a diagonal LINE.  At 0.7 m/s, going from a 0.36 s swing to
# 0.47 s cost roll 2.2 -> 6.4 deg peak-to-peak and z swing 13.6 -> 17.9 mm.
# REACH_BUDGET is where that trade is made; 0.58 buys most of the slow gait back
# without the roll (4.0 deg at 0.7 m/s, and BETTER than the old tuning at 1.1).
#
# T_DOUBLE is the other way to lower the step frequency, and it is NOT
# interchangeable with T_STEP_NOM: a trot's diagonal support is a line with
# essentially no lateral margin, so a longer *swing* is a longer fall sideways,
# while a longer *double support* is more time on a real four-foot polygon where
# the MPC has full authority.  At a matched 1.25 Hz, putting the time into
# T_DOUBLE was worth ~0.03 m of DCM margin and ~25 points of timing range.
#
# DO NOT raise T_DOUBLE to go slower here, though: it sets the MINIMUM stance
# (T_STEP_MIN + 2*T_DOUBLE), so it caps top speed through the reach budget --
# 1.58 m/s at DS 0.07 against 0.89 m/s at DS 0.17, and a 0.40/0.17 split fell
# outright at 1.3 m/s where 0.50/0.07 survived.  The T_DOUBLE table that used to
# live here was measured at ~1.3 Hz with the old (short) gait and does not extend
# to the top of the envelope.
T_STEP_NOM = 0.5         # preferred swing duration, not a fixed one
T_STEP_MIN = 0.12         # floor: below this the swing leg cannot track the arc,
                          # and a foothold the leg never reaches is worse than a
                          # late one.  Was 0.01, which the QP could have asked for.
T_STEP_MAX = 0.60         # upper bound; hitting it is the "don't step" signal
T_DOUBLE = 0.04           # all-contact overlap -- the slow-gait knob, see above.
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
DCM_LOOKAHEAD = 0.25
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
# spot is roughly 0.7-0.8 of a half-cycle at THAT nominal swing (0.28 s).
#
# With T_STEP_NOM = 0.5 that rule inverts, measured on the simulated robot: 8
# knots (0.40 s, i.e. 0.74 of a half-cycle) gave roll p-p 18.7 deg against 5.5 at
# 6 knots, z swing 41 mm against 18, worse speed tracking, and twice the planning
# tick (2 ms against 1 ms median).  Scaling dt to hold the ratio was equally bad.
# The slower the nominal swing, the further past the current phase the horizon
# reaches, and everything out there is nominal-duration extrapolation the QP
# believes.  6 x 50 ms = 0.55 of a half-cycle is the measured sweet spot here.
MPC_HORIZON = 6          # -> 0.30 s lookahead
MPC_RATE = 200.0          # Hz.  Short horizon + high rate is what fits the
                          # real robot's 20 ms watchdog: see the README.

# TRIED AND REJECTED: scaling MPC_DT with the current half-cycle, so the horizon
# would hold 0.7-0.8 of it at every cadence instead of only at the nominal one.
# The idea is sound -- with the timing QP retiming from 0.60 s down to 0.16 s, a
# fixed 6 x 50 ms is 0.47 of a slow half-cycle and 1.5 of a fast one -- and it is
# free in solve time, since the QP keeps its size and A_k/B_k are rebuilt anyway.
# It is also much worse: at 0.75 of a half-cycle (dt 60 ms at cruise) roll p-p
# went 4.0 -> 10.4 deg at 0.7 m/s and 2.8 -> 13.7 at 1.1, mean pitch fell to
# -14 deg, and speed dropped 0.47 -> 0.27 m/s.  The second-order ZOH is the
# binding constraint, not the lookahead length: past ~50 ms the discretisation
# error costs more than seeing further ahead buys.  Keep MPC_DT fixed and buy
# lookahead with knots (MPC_HORIZON) if you ever want more of it.

# State weights: [roll pitch yaw | x y z | wx wy wz | vx vy vz | g]
# Roll is weighted far above pitch on purpose.  A trot stands on a diagonal
# LINE, so roll is the axis with almost no support geometry behind it, and it is
# the one that collapses when the robot moves sideways -- 12 deg p2p at 0.4 m/s
# lateral against 1.6 deg forward.  300 roughly halves it.  Do NOT reach for the
# angular-RATE weights (indices 6,7) instead: 5 took pitch from 0.9 to 5.8 deg
# and 15 put the robot on the floor.  A trot needs its body-rate oscillation.
MPC_Q_DIAG = np.array([300.0, 80.0, 30.0,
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
# Scale on the steady-state foothold lead in the location reference (see
# dcm_planner: u_nom = CoM_td + v_td/omega - b_nom).  1.0 = the template's own
# algebra, 0 = land under the body centre, which is the foothold for standing
# still and is what the reference used to say at every speed.
FOOTHOLD_LEAD = 1.0
# Kinematic box on the foothold, relative to the hip at touchdown, in the BODY
# frame.  This is a statement about the LEG, and it has to be as wide as the leg
# actually is -- not as wide as feels safe.  Sized too small it does not make the
# robot careful, it makes it slow and busy:
#
#   STEP_REACH_X   reach saturated   swing the QP takes at 0.7 / 1.1 m/s
#     0.06             98 %              0.216 / 0.120  (0.120 = T_STEP_MIN)
#     0.10             --                0.342 / 0.195
#     0.14             --                0.355 / 0.281   <- default
#     0.18             --                0.354 / 0.290
#     0.205            --                0.354 / 0.290
#
# Read the third column: at 0.06 the box, not the leg, was what shortened every
# step.  A trot walking at v must land its foot roughly half a stride ahead of
# the hip (v*stance/2 = 0.14 m at 0.7 m/s), so a 0.06 m box is *infeasible* above
# ~0.25 m/s and the QP escaped the only way it could -- by collapsing tau onto
# T_STEP_MIN.  The gait was therefore permanently "accelerated" and had no timing
# range left when a disturbance needed it (spread 204 % at 1.1 m/s means the
# duration was pinned at the floor and only recovered between steps).
#
# 0.14 is the knee of the curve: 0.18 and 0.205 measure identically, so the box
# stops binding at 0.14 and there is nothing to buy above it.  Note this is NOT
# the leg running out -- 0.14 is 68 % of the 0.205 m excursion budget
# (excursion_limits) and 44 % of the 0.315 m workspace.  What bounds the leg over
# a whole stance is max_stance_for_reach(), which shortens the step when the
# SWEEP stops fitting; that is the mechanism that should accelerate the gait, and
# it is velocity-scheduled and physical.  The box is only there to keep one
# foothold inside the leg.
#
# Y must stay well under the 0.142 m nominal half-track, or a swing foot can be
# placed on the far side of the centreline and collide with its neighbour.
#
# 0.03 IS DELIBERATE AND IT IS MEANT TO BIND.  Read against the table above that
# looks like the mistake the table is warning about, so: the box is being used
# here as a step-SIZE limit, not only as a statement about leg reach.  It binds
# from 0.21 m/s upward and the timing QP absorbs the difference by shortening the
# step, which is the intended behaviour, not an accident.  validate() reports the
# bind speed for both axes as a warning -- that is information, not a defect.
# Anything diagnosing "the robot will not go faster / leans instead of stepping"
# has to look past this constant, because it is doing what it was set to do.
STEP_REACH_X = 0.03
STEP_REACH_Y = 0.03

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
# it bounds the step duration.  SINCE THE EXCURSION MODEL BECAME HONEST ABOUT THE
# ASYMMETRIC STANCE (see _translation_excursion) THIS IS THE MAIN CADENCE KNOB:
# it is what decides the speed above which the gait stops being slow.  Smaller
# budget -> the sweep stops fitting sooner -> max_stance_for_reach shortens the
# step earlier.  The schedule it produces (swing duration the bound allows):
#
#     v m/s    0.65    0.58    0.50
#      0.30   0.600   0.600   0.593
#      0.45   0.517   0.463   0.400
#      0.70   0.332   0.294   0.248
#      1.00   0.221   0.191   0.156
#
# Measured on the simulated robot, and this is the trade the whole gait turns on
# -- a slower gait at a given speed is a longer stance, which is more excursion
# and more time balancing on the diagonal LINE, so it costs roll and bounce:
#
#            0.7 m/s: roll p-p / z p-p / swing     1.1 m/s: roll / z / swing
#   0.65        6.4 deg / 17.9 mm / 0.473 s          5.5 / 34.1 / 0.389
#   0.58        4.0 deg / 16.1 mm / 0.442 s          2.8 / 22.0 / 0.325   <- default
#   0.50        3.5 deg / 16.4 mm / 0.402 s          3.2 / 31.7 / 0.339
#
# 0.58 is the knee: at 1.1 m/s it is better on roll than the OLD tuning was
# (2.8 deg against 4.1) while running a 20 % slower gait, and it holds speed
# (0.69 m/s against 0.70) where 0.65 and 0.50 both lose it and crab sideways
# (vy 0.36 and 0.41 m/s against 0.11).  Lower is not monotonically calmer --
# by 0.50 the step is short enough that the shortening itself costs tracking.
#
# The old value 0.65 was calibrated against the SYMMETRIC excursion model, which
# under-predicted the real sweep by ~1.6x; with the honest model that slack is
# gone, so the number had to be re-derived rather than kept.
REACH_BUDGET = 0.58
# Closest two feet may come to each other before it counts as a collision.  Sets
# the LATERAL excursion budget (see excursion_limits): sideways, planted feet
# drift toward their neighbour and the left-right gap closes by the excursion.
MIN_FOOT_GAP = 0.12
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
# MEASURED, not aspirational.  The whole envelope was swept on the simulated
# robot at the tuning above; nothing fell anywhere in it, but "did not fall" is
# not the same as "usable", and these are the points where it stops being usable:
#
#   command      achieved   roll p-p   z p-p    lateral drift   verdict
#   vx 0.30        0.20      3.1 deg   10 mm       0.01 m/s     clean
#   vx 0.70        0.43      5.5 deg   18 mm       0.20 m/s     usable
#   vx 1.10        0.63      3.7 deg   32 mm       0.36 m/s     degrading
#   vx 1.40        0.71      4.0 deg   78 mm       0.53 m/s     no
#   vy 0.40        0.05      3.4 deg   10 mm    (9.5 deg lean)  leans, barely moves
#   vy 0.70        0.12      5.9 deg   29 mm   (15.9 deg lean)  no
#   wz 2.0         1.48      1.4 deg   15 mm                    clean
#   wz 3.0         2.01      1.1 deg   16 mm                    clean
#
# So: yaw is the good axis, forward is fine to about 1.0, and LATERAL BARELY
# WORKS AT ALL -- at 0.4 m/s commanded the robot leans 9.5 deg and translates
# 0.05 m/s, which is a lean, not a step.  That is a pre-existing property of this
# stack (a trot's diagonal support is a line, so lateral authority comes only
# from GRF distribution) and none of the foothold/timing work touched it.
#
# The leg-kinematic ceilings at the stance floor are vx 1.37, vy 1.23, wz 3.91;
# the limits below are BELOW those on purpose, because the body gives up before
# the leg does.  Raise them only against fresh measurement.
VX_MAX = 1.0
VY_MAX = 0.4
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


def foothold_lead(speed, stance):
    """How far AHEAD of its hip the planner aims to land a foot, in metres.

    The planner's location reference is the LIPM steady-state foothold
    (dcm_planner: u_nom = CoM_td + v/omega - b_nom), so the landing offset is

        FOOTHOLD_LEAD * v * (1/omega - t_cycle / (exp(omega t_cycle) - 1))

    and NOT the textbook half stride v*stance/2 -- at omega*t_cycle ~ 2.5 the two
    differ by more than a factor of two (0.10 m against 0.19 m at 0.74 m/s).
    Which one it is decides how much leg the stance costs, which is why the
    excursion model below has to ask rather than assume.
    """
    if stance is None:
        stance = T_STEP_NOM + 2.0 * T_DOUBLE
    omega = np.sqrt(GRAVITY / BODY_HEIGHT)
    t_cycle = max(stance - T_DOUBLE, 1e-3)     # touchdown to touchdown
    wt = omega * t_cycle
    return float(FOOTHOLD_LEAD * abs(speed)
                 * (1.0 / omega - t_cycle / max(np.exp(wt) - 1.0, 1e-9)))


def _translation_excursion(speed, stance):
    """Worst hip-relative offset a planted foot reaches, along the travel axis.

    THE STANCE IS NOT SYMMETRIC ABOUT THE HIP.  This used to return
    speed*stance/2, i.e. "the foot lands half a stride ahead and leaves half a
    stride behind", which is true only if the planner aims at the half stride.
    It aims at foothold_lead() instead -- roughly half of that -- so the foot
    lands close to the hip and spends the whole stance walking BACKWARDS out of
    the leg, and the liftoff end is the one that runs out:

        lands at   lead
        lifts at   lead - speed*stance

    Measured at 0.74 m/s with a 0.53 s stance: the old model predicted 0.195 m,
    the honest one predicts 0.289 m, and the robot showed 0.268 m.  Believing
    the symmetric model let the timing bound (max_stance_for_reach) hold a 0.45 s
    step where the leg had room for 0.33, and the cost was not subtle -- roll
    peak-to-peak 15 deg, 40 mm of height swing, and the front and rear feet
    closing to 10 mm of each other.
    """
    lead = foothold_lead(speed, stance)
    return max(lead, abs(speed) * stance - lead)


def foot_excursion(vx, vy, wz, stance=None):
    """How far a foot travels relative to its own hip over one stance phase.

    STEP_REACH bounds where a foot *lands*.  It says nothing about the rest of
    the cycle: the foot is then planted for a whole stance while the body drives
    past it, and by liftoff it is further out than it ever was at touchdown --
    see _translation_excursion.  Yaw contributes the chord the hip sweeps, which
    is likewise NOT halved, because a rotating body carries the hip away from a
    foot the planner placed for the body's attitude at touchdown.
    """
    if stance is None:
        stance = T_STEP_NOM + 2.0 * T_DOUBLE
    r_hip = float(np.linalg.norm(FOOT_NOMINAL[0][:2]))
    translation = _translation_excursion(np.hypot(vx, vy), stance)
    # Clamp the half-angle at pi/2 so this stays monotonic in stance; past a
    # quarter turn the foot is hopelessly out anyway and the inverse below only
    # needs the function to be increasing.
    half = min(abs(wz) * stance / 2.0, 0.5 * np.pi)
    rotation = 2.0 * r_hip * np.sin(half)
    return float(np.hypot(translation, rotation))


def foot_excursion_xy(vx, vy, wz, stance=None):
    """(longitudinal, lateral) hip-relative foot travel over one stance.

    The scalar foot_excursion() above is isotropic, which is fine for warning
    about leg REACH but wrong for the lateral direction, where the binding
    constraint is not the leg at all -- it is the gap to the foot on the other
    side.  Sideways, every planted foot drifts toward its neighbour, so the
    left-right gap closes by the excursion directly.
    """
    if stance is None:
        stance = T_STEP_NOM + 2.0 * T_DOUBLE
    r_hip = float(np.linalg.norm(FOOT_NOMINAL[0][:2]))
    half = min(abs(wz) * stance / 2.0, 0.5 * np.pi)
    rot = 2.0 * r_hip * np.sin(half)
    return (float(np.hypot(_translation_excursion(vx, stance), rot)),
            float(np.hypot(_translation_excursion(vy, stance), rot)))


def excursion_limits():
    """(longitudinal, lateral) budgets, in metres.

    Longitudinal is leg reach.  Lateral is whichever runs out first: the leg, or
    the left-right foot gap closing to MIN_FOOT_GAP.  On this robot the track is
    the tighter of the two -- 0.284 m between left and right feet against a
    0.315 m leg -- which is why sideways motion collides before it runs out of
    leg, and why an isotropic budget never caught it.
    """
    horiz = REACH_BUDGET * workspace_horizontal()
    track = 2.0 * float(np.min(np.abs(FOOT_NOMINAL[:, 1])))
    return horiz, min(horiz, track - MIN_FOOT_GAP)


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
    if budget is None:
        lim_x, lim_y = excursion_limits()
    else:
        lim_x = lim_y = budget * workspace_horizontal()

    def fits(stance):
        ex, ey = foot_excursion_xy(vx, vy, wz, stance)
        return ex <= lim_x and ey <= lim_y

    lo = T_STEP_MIN + 2.0 * T_DOUBLE
    hi = T_STEP_MAX + 2.0 * T_DOUBLE
    if fits(hi):
        return hi
    if not fits(lo):
        return lo
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if fits(mid):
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
    # Judge each limit at the stance the gait would ACTUALLY use there, not at
    # the nominal one: max_stance_for_reach shortens the step as the speed rises,
    # which is the whole point of giving the QP timing authority, so measuring
    # the envelope at T_STEP_NOM condemns speeds the robot reaches perfectly well
    # with a quicker cadence.  What is left after the cadence has been spent --
    # the excursion at the SHORTEST step the scheduler may pick -- is the real
    # limit, and there is nothing further to trade.
    lim_x, lim_y = excursion_limits()
    stance_floor = T_STEP_MIN + 2.0 * T_DOUBLE
    for name, lim, args, budget in (
            ("VX_MAX", VX_MAX, (VX_MAX, 0.0, 0.0), lim_x),
            ("VY_MAX", VY_MAX, (0.0, VY_MAX, 0.0), lim_y),
            ("WZ_MAX", WZ_MAX, (0.0, 0.0, WZ_MAX), lim_x)):
        need = foot_excursion(*args, stance=stance_floor)
        if need > budget:
            usable = lim * budget / need if need > 0 else lim
            warn.append(f"{name} {lim} still needs {need:.3f} m of hip-relative "
                        f"foot travel at the SHORTEST step the scheduler can "
                        f"pick ({stance_floor:.2f} s stance), against a "
                        f"{budget:.3f} m budget -- the cadence has already been "
                        f"spent, so the swing IK clamps above about {usable:.2f} "
                        f"and there is nothing left to trade. Lower {name}, or "
                        f"lower T_STEP_MIN / T_DOUBLE to buy stance floor")

    # Lookahead against the gait period -- see MPC_HORIZON.  The old rule here
    # was "aim for 0.7-0.8 of a half-cycle", which was measured at T_STEP_NOM
    # 0.28 and is WRONG for a slow gait: at T_STEP_NOM 0.5 both ways of buying
    # more lookahead were tried on the simulated robot and both were much worse
    # (roll p-p 5.5 -> 18.7 deg, z swing 18 -> 41 mm at 0.7 m/s).  The reason is
    # in contact_table: past the current phase it extrapolates with NOMINAL
    # durations, and the QP trusts that completely, so a longer horizon buys more
    # confident nonsense the slower the gait's nominal is.  Only the too-LONG
    # side is worth warning about now.
    half_cycle = T_STEP_NOM + T_DOUBLE
    look = MPC_HORIZON * MPC_DT
    if look > 0.8 * half_cycle:
        warn.append(f"MPC lookahead {look:.2f} s is {look/half_cycle:.2f} of a "
                    f"{half_cycle:.2f} s half-cycle: past ~0.6 the far knots are "
                    f"mostly nominal-duration extrapolation and the QP trusts it. "
                    f"Measured at 0.55 (6 x 50 ms against T_STEP_NOM 0.5), and "
                    f"both 8 knots and a scaled dt were far worse")

    # The reach box has to be wide enough for the foothold the planner AIMS at.
    # This is the relation that made the box look broken: the location reference
    # is the hip plus foothold_lead(), and clipping the reference the planner just
    # computed does not make the step safer, it makes the QP fight itself and
    # dump the residual into the step timing.  Report the speed where the box
    # starts to bind rather than a yes/no, because that speed IS the honest
    # envelope for a slow gait.
    stance_nom = T_STEP_NOM + 2.0 * T_DOUBLE
    lead_per_ms = foothold_lead(1.0, stance_nom)        # linear in speed
    if lead_per_ms > 1e-9:
        # Both axes.  Only X was reported before, which left the LATERAL bind
        # speed invisible -- and the two are not interchangeable, because
        # V_CMD_DEADBAND gates the lateral side as well: a command under it does
        # not walk at all, so if Y binds below the deadband then every lateral
        # command that moves the robot is also clipped.  Whether that is wanted
        # is a tuning decision (see STEP_REACH_X); this only makes it visible.
        for name, reach, lim_name, lim in (
                ("STEP_REACH_X", STEP_REACH_X, "VX_MAX", VX_MAX),
                ("STEP_REACH_Y", STEP_REACH_Y, "VY_MAX", VY_MAX)):
            v_bind = reach / lead_per_ms
            if v_bind >= lim:
                continue
            tail = ""
            if name == "STEP_REACH_Y" and v_bind <= V_CMD_DEADBAND:
                tail = (f" -- at or below V_CMD_DEADBAND {V_CMD_DEADBAND}, so "
                        f"the box binds across the whole walking lateral range")
            warn.append(f"{name} {reach} is the foothold lead at "
                        f"{v_bind:.2f} m/s, below {lim_name} {lim}: above that "
                        f"speed the box clips the planner's own reference and the "
                        f"timing QP absorbs the difference. Fine as the point "
                        f"where the gait starts to shorten, wrong if you expected "
                        f"{lim} m/s at the nominal cadence{tail}")
    if FOOTHOLD_LEAD < 0.0:
        bad.append(f"FOOTHOLD_LEAD {FOOTHOLD_LEAD} is negative: that aims the "
                   f"foothold behind the hip and accelerates the fall it is "
                   f"supposed to arrest")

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
