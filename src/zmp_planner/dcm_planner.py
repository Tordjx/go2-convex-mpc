"""Joint foothold + step-timing planner, DCM-based.

Formulation follows Khadiv, Herzog, Moftah & Righetti (T-RO 2020), adapted to a
quadruped trot.  The trick that keeps it a QP is the change of variable

    tau = exp(omega * T)

which turns the exponential DCM recursion into something *linear* in the
decision variables.

Decision variables (5):   z = [u_x, u_y, b_x, b_y, tau]

    u  : location of the next "virtual foot" (midpoint of the upcoming
         diagonal pair's touchdown positions)
    b  : DCM offset from u at the end of the step
    tau: exp(omega * T_remaining)

Constraint (2 equalities, linear):

    u + b = (xi_0 - u_0) * tau + u_0

where xi_0 is the current DCM and u_0 the current support centroid.  Both are
known constants at solve time, which is what kills the bilinearity.

Cost: keep u, b and tau near their nominal (steady-state walking) values.

Why it fixes the shuffle: when the DCM sits comfortably inside the support
polygon, the tau required to reach the nominal b blows up, so the solution
saturates against tau_max.  "Do not step when there is nothing to do" becomes a
constraint the solver respects rather than a hand-written special case.

Quadruped caveats worth remembering:
  * LIPM assumes constant CoM height, point support, massless legs.
  * A trot's diagonal support is a *line segment*, so lateral DCM margin is
    essentially zero -- the roll authority comes from GRF distribution across
    the pair, which is the MPC's job, not this template's.
  * One scalar tau maps cleanly onto trot by symmetry, and onto nothing else.
"""

import numpy as np
import proxsuite

from . import config as C
from .kinematics import rot_z


def arc_displacement(yaw, v_body, wz, t):
    """World xy displacement of a body holding a body-frame velocity while yawing.

    Closed form of

        dp = integral_0^t Rz(yaw + wz s) v ds

    The planner used to freeze ``v_world = Rz(yaw) v`` and multiply by t, which
    is only correct at wz = 0.  Coupled commands are the common case on the pad
    and the error is large: at 1.5 rad/s the body turns 34 deg during a 0.4 s
    swing, so a "forward" command was integrated 34 deg off by touchdown.  The
    foothold went to the side of the arc, the DCM reference disagreed with the
    yaw reference the MPC was tracking, and forward+yaw did not advance at all
    (measured vx -0.05 m/s for a 0.5 m/s command, in the SRBD check and on the
    simulated robot alike).  ``convex_mpc.build_reference`` already integrates
    the rotation knot by knot; this is the same statement, exactly.
    """
    v = np.asarray(v_body, dtype=float)
    if abs(wz) < 1e-4:                      # straight line: the old expression
        return rot_z(yaw)[:2, :2] @ v * t
    ds = np.sin(yaw + wz * t) - np.sin(yaw)
    dc = np.cos(yaw + wz * t) - np.cos(yaw)
    return np.array([[ds, dc], [-dc, ds]]) @ v / wz


class DcmStepPlanner:
    def __init__(self):
        self.omega = np.sqrt(C.GRAVITY / C.BODY_HEIGHT)
        self.qp = proxsuite.proxqp.dense.QP(5, 2, 5)
        self._initialised = False
        self.saturated_high = False
        self.reach_saturated = False
        self.iterations = 0
        self.status = ""

    # ------------------------------------------------------------------
    @staticmethod
    def _guess(warm):
        """Warm start from the last iterate, or fall back to a fresh guess."""
        g = proxsuite.proxqp.InitialGuess
        return (g.WARM_START_WITH_PREVIOUS_RESULT if warm
                else g.EQUALITY_CONSTRAINED_INITIAL_GUESS)

    # ------------------------------------------------------------------
    def dcm(self, p_com_xy, v_com_xy):
        return p_com_xy + v_com_xy / self.omega

    # ------------------------------------------------------------------
    def solve(self, p_com_xy, v_com_xy, u_0, yaw, cmd, swing_legs,
              t_elapsed=0.0, t_touchdown=None, wz_meas=None, t_step=None):
        """Returns (u, T_total, info).

        p_com_xy : CoM position, world, xy
        v_com_xy : CoM velocity, world, xy
        u_0      : current support centroid, world xy (the "stance foot")
        yaw      : body yaw
        cmd      : CommandInput
        swing_legs: leg indices about to touch down
        t_elapsed: time already spent in the current swing phase
        t_step   : swing duration this step is expected to have -- the one the
                   QP settled on last tick, not the one it prefers.  See the
                   b_nom comment below; passing None falls back to T_STEP_NOM,
                   which is what the speed bias came from.

        ``tau`` is parameterised over the time *remaining* in the step, not the
        full step.  This is not cosmetic: with a full-step tau, re-solving at
        50 Hz asks every tick for a foothold exp(omega*T) ~ 5.6 times the
        current DCM offset away, which is a positive feedback loop and drives
        a steady lateral drift.  With remaining time, tau -> 1 as the foot
        approaches touchdown and u -> the instantaneous capture point.
        """
        omega = self.omega
        xi_0 = self.dcm(p_com_xy, v_com_xy)

        # Two different times, and conflating them is a bug worth naming.
        #
        # t_left_nom is the duration we would LIKE this step to have left, and
        # it is the right thing to pull tau towards -- it is the reference.
        #
        # t_td is how long until the foot ACTUALLY lands.  Everything predicting
        # where the hip will be by then must use it.  They were the same
        # quantity back when timing never moved; now that the QP retimes hard,
        # anchoring the reach box on t_left_nom placed the box around a point
        # the robot never reaches, and the foot landed v*(t_left_nom - T) past
        # it.  Measured with a 2 cm box at 0.9 m/s: touchdowns 7.3 cm out.
        t_left_nom = max(C.T_STEP_NOM - t_elapsed, 0.03)
        # No floor on t_td: it legitimately goes to zero as the foot lands, and
        # flooring it at 10 ms predicts the hip 10 ms further down the track than
        # it will be, biasing the whole box forward by v*(floor - t_left) right
        # when the box matters most.  Only cosh/sinh and a multiply use it.
        t_td = t_left_nom if t_touchdown is None else max(float(t_touchdown), 0.0)
        tau_nom = np.exp(omega * t_left_nom)
        tau_min = np.exp(omega * max(C.T_STEP_MIN - t_elapsed, 0.02))
        # Upper bound on the step from LEG REACH, not just from T_STEP_MAX.
        # Translation already reaches tau through the reach box; yaw cannot,
        # because the DCM recursion has no notion of it.  This closes that gap:
        # the faster the body spins, the shorter the longest step whose stance
        # sweep still fits the leg, and the QP is simply told so.
        # Measured yaw rate, not just the commanded one: the legs follow the
        # body, and the body overshoots the command.  Taking the larger of the
        # two keeps the bound honest whichever is leading.
        wz_eff = abs(cmd.wz) if wz_meas is None else max(abs(cmd.wz), abs(wz_meas))
        # v_com_xy is WORLD; max_stance_for_reach's two budgets are BODY frame and
        # they are not the same number -- longitudinal is leg reach (0.183 m),
        # lateral is the left-right foot gap closing to MIN_FOOT_GAP (0.164 m).
        # Handing it world components asks the wrong budget of a yawed robot: at
        # yaw 90 deg a purely forward walk was judged against the collision limit
        # and a strafe against the leg limit, i.e. exactly backwards.  Same
        # argument as the reach box being written in the body frame below.
        v_body = rot_z(yaw)[:2, :2].T @ v_com_xy
        stance_ok = C.max_stance_for_reach(v_body[0], v_body[1], wz_eff)
        t_step_max = min(C.T_STEP_MAX, stance_ok - 2.0 * C.T_DOUBLE)
        tau_max = np.exp(omega * max(t_step_max - t_elapsed, 0.05))

        # --- nominal quantities -------------------------------------------
        # THE STEP DURATION b_nom IS BUILT FROM HAS TO BE THE ONE THE ROBOT WILL
        # TAKE, NOT THE ONE IT PREFERS.  Below, (exp(omega T) - 1) b = stride is
        # a steady-state *identity*, not a preference: b is what the DCM offset
        # has to be for a stride of v*T to repeat.  Feeding it T_STEP_NOM while
        # the timing QP was retiming to 0.36 s asked for a stride of
        # v*T_STEP_NOM to be delivered inside a 0.36 s step, which no gait can
        # do, so the equality delivered a *shorter* stride instead and the robot
        # simply walked slower than commanded.  The bias is exactly
        #
        #   achieved/commanded = T_nom (e^{w T_a} - 1) / (T_a (e^{w T_nom} - 1))
        #
        # -- 0.76 at T_a = 0.44, 0.54 at 0.36, 0.29 at 0.20 -- and that is what
        # the measurements showed: 0.78x in sim_check (T_a 0.44) and 0.66x on the
        # simulated robot (T_a 0.36).  It was read as "poor speed tracking" for a
        # long time; it is one algebraic inconsistency, and it gets worse the
        # harder the QP retimes, which is exactly when you least want it.
        #
        # tau_nom above still pulls towards T_STEP_NOM: the *preference* for a
        # slow gait belongs there, and the QP is free to leave it.  This line is
        # about being consistent with the step actually being taken.
        t_step = C.T_STEP_NOM if t_step is None else float(t_step)
        # The recursion's step is touchdown to touchdown, which in a trot with an
        # overlap is the swing PLUS the double support, not the swing alone.
        t_cycle = max(t_step + C.T_DOUBLE, 1e-3)
        step_len = arc_displacement(yaw, (cmd.vx, cmd.vy), cmd.wz, t_cycle)
        b_nom = step_len / max(np.exp(omega * t_cycle) - 1.0, 1e-6)

        # nominal foothold: where the swinging pair should land if the robot were
        # already walking steadily at the commanded velocity.  This is the
        # Raibert term surviving as a *reference* rather than as the law itself,
        # so it is built from the COMMAND.  The body frame it is expressed in is
        # the one the body will HAVE at touchdown -- yaw + wz * t_td -- for the
        # same reason split_virtual_foot uses that yaw: the leg lands on the
        # robot's future attitude, not its present one.
        #
        # THE LEAD TERM IS NOT DECORATION.  Steady state means xi(T) = u + b, and
        # xi = x + v/omega, so at touchdown the new support must sit
        #
        #     u = x_td + v_td/omega - b
        #
        # ahead of the CoM -- 0.086 m at 0.7 m/s, 0.18 m at 1.5.  Without it the
        # reference said "land directly under the body centre", which is the
        # foothold for standing still, so the location cost fought the DCM
        # equality at every step: the equality wants the stride, the location
        # term pulls it back to zero, and the compromise walks at 0.82x the
        # command.  That is a SECOND speed bias on top of the b_nom one below --
        # they compound (0.66x measured on the robot) and they have to be fixed
        # together or the second one masks the first.
        #
        # Note this is the template's own algebra, not a heuristic: it is exact
        # for the LIPM at the reference b and it vanishes at v = 0.  It is
        # deliberately NOT the textbook half-stride v*T/2 (0.136 m at 0.7 m/s),
        # which assumes the CoM sits symmetric about the support -- true for
        # omega*T ~ 1, wrong at the omega*T ~ 2.4 a slow trot runs at.
        foot_mid = np.mean([C.FOOT_NOMINAL[l][:2] for l in swing_legs], axis=0)
        Rz2 = rot_z(yaw + cmd.wz * t_td)[:2, :2]
        v_td = Rz2 @ np.array([cmd.vx, cmd.vy])      # world velocity at touchdown
        u_nom = (p_com_xy + arc_displacement(yaw, (cmd.vx, cmd.vy), cmd.wz, t_td)
                 + Rz2 @ foot_mid
                 + C.FOOTHOLD_LEAD * (v_td / omega - b_nom))

        # ...and the reach anchor is built from the MEASURED velocity: where the
        # hips will actually be at touchdown, at the speed the robot is really
        # going.  The two differ by (v_cmd - v_meas) * t_left, and anchoring the
        # box on u_nom instead let that drift straight through into the
        # foothold: commanding 0.8 m/s while travelling 0.3 planted the foot
        # 0.15 m in front of its own hip, whose braking impulse slowed the robot
        # further and widened the gap again.  Separating the two makes the box a
        # statement about the leg (0.16 m from the hip, whatever the command is
        # doing) rather than about the operator's intention.
        # Predict the CoM with the LIPM, not with p + v*t.  The rest of this
        # file models the CoM as an inverted pendulum accelerating away from
        # u_0; extrapolating it linearly here contradicts that, and the error is
        # one-sided (the pendulum always runs further than the straight line),
        # so the box ends up centred short of the hip and every touchdown lands
        # slightly outside it.  Same closed form the DCM recursion comes from:
        #
        #   x(t) = u_0 + (x_0 - u_0) cosh(w t) + (v_0 / w) sinh(w t)
        #
        # Support is u_0 for the whole prediction because we only predict up to
        # touchdown, which is precisely when it changes.
        wt = omega * t_td
        p_com_td = (u_0 + (p_com_xy - u_0) * np.cosh(wt)
                    + v_com_xy * np.sinh(wt) / omega)
        u_reach = p_com_td + Rz2 @ foot_mid

        # --- QP ------------------------------------------------------------
        H = np.diag([C.W_STEP_LOCATION, C.W_STEP_LOCATION,
                     C.W_DCM_OFFSET, C.W_DCM_OFFSET,
                     C.W_STEP_TIMING]) * 2.0
        g = -2.0 * np.array([
            C.W_STEP_LOCATION * u_nom[0],
            C.W_STEP_LOCATION * u_nom[1],
            C.W_DCM_OFFSET * b_nom[0],
            C.W_DCM_OFFSET * b_nom[1],
            C.W_STEP_TIMING * tau_nom,
        ])

        d = xi_0 - u_0
        A = np.array([
            [1.0, 0.0, 1.0, 0.0, -d[0]],
            [0.0, 1.0, 0.0, 1.0, -d[1]],
        ])
        b_eq = u_0.copy()

        # Kinematic reach box, centred on the hips at touchdown.  b is free.
        #
        # The box has to be expressed in the BODY frame: it is a statement about
        # the leg, and the leg does not know which way north is.  Bounding u's
        # *world* components instead lets a yawed robot trade longitudinal reach
        # for lateral reach -- at yaw 45 deg a purely forward command leaks
        # ~0.06 m sideways, and at yaw 90 deg the two limits swap outright, so
        # STEP_REACH_X becomes 0.2 m of lateral travel.  That is past the
        # 0.142 m half-track, i.e. the swing foot crosses the centreline into
        # its neighbour and the legs collide.  Rotating the two constraint rows
        # costs nothing and keeps the QP the same size.
        #
        # Rz2 is the yaw at TOUCHDOWN, not now: the leg has to reach the foothold
        # when it lands, and while turning those are different frames (34 deg
        # apart at 1.5 rad/s over a 0.4 s swing).
        reach_body = Rz2.T @ u_reach
        lb = np.array([reach_body[0] - C.STEP_REACH_X,
                       reach_body[1] - C.STEP_REACH_Y,
                       -1e3, -1e3, tau_min])
        ub = np.array([reach_body[0] + C.STEP_REACH_X,
                       reach_body[1] + C.STEP_REACH_Y,
                       +1e3, +1e3, tau_max])
        Cmat = np.eye(5)
        Cmat[:2, :2] = Rz2.T

        if not self._initialised:
            self.qp.settings.eps_abs = C.DCM_QP_EPS_ABS
            self.qp.settings.eps_rel = C.DCM_QP_EPS_REL
            self.qp.settings.max_iter = C.DCM_QP_MAX_ITER
            self.qp.settings.verbose = False
            self.qp.settings.initial_guess = self._guess(warm=C.QP_WARM_START)
            self.qp.init(H, g, A, b_eq, Cmat, lb, ub)
            self._initialised = True
        else:
            self.qp.update(H=H, g=g, A=A, b=b_eq, C=Cmat, l=lb, u=ub)
        self.qp.solve()

        qp_info = self.qp.results.info
        self.status = str(qp_info.status)
        self.iterations = int(qp_info.iter)
        solved = "SOLVED" in self.status

        # Never seed the next problem from a failed iterate (see convex_mpc).
        self.qp.settings.initial_guess = self._guess(
            warm=C.QP_WARM_START and solved)

        z = np.array(self.qp.results.x).flatten()
        if not np.all(np.isfinite(z)):
            # fall back to the pure Raibert reference rather than dropping a leg
            return u_nom, C.T_STEP_NOM, {"ok": False, "tau": tau_nom}

        tau = float(np.clip(z[4], tau_min, tau_max))
        T = t_elapsed + np.log(tau) / omega      # total phase duration

        # Re-impose the reach box on the solution.  tau was already clipped here
        # and u was not, which left the one output that must never be trusted
        # blindly -- the foothold -- riding on the solver converging.  An
        # iterate that stops early sits outside the box, and the leg it belongs
        # to finds that out by hitting its neighbour.  Clip in the body frame,
        # the same frame the constraint rows are written in.
        reach_lim = np.array([C.STEP_REACH_X, C.STEP_REACH_Y])
        offset = np.clip(Rz2.T @ (z[:2] - u_reach), -reach_lim, reach_lim)
        u = u_reach + Rz2 @ offset

        self.saturated_high = tau > 0.98 * tau_max

        # Sitting on the reach box is the signal that foothold adjustment has
        # run out of leg -- which is exactly when step-timing adaptation is
        # supposed to take over, so it is worth being able to see it.
        self.reach_saturated = bool(
            abs(offset[0]) >= C.STEP_REACH_X - 1e-4
            or abs(offset[1]) >= C.STEP_REACH_Y - 1e-4)

        info = {
            "ok": True,
            "tau": tau,
            "T": T,
            "reach_saturated": self.reach_saturated,
            "saturated_high": self.saturated_high,
        }
        return u, T, info

    # ------------------------------------------------------------------
    def split_virtual_foot(self, u, yaw, swing_legs, height=0.0, wz=0.0,
                           t_touchdown=0.0):
        """Turn the virtual foot into two real touchdown positions.

        Each foot of the pair keeps its nominal lateral/longitudinal offset
        relative to the pair's hip midpoint, rotated into the world -- at the
        yaw the body will HAVE when the foot lands, not the yaw it has now.
        Those differ by wz * t_touchdown, which is 1.2 rad at 3 rad/s over a
        0.4 s swing; placing the pair at the current yaw puts each foot most of
        a hip-offset away from the hip it belongs to, and the leg spends the
        swing chasing a target that is rotating out from under it.
        """
        Rz = rot_z(yaw + wz * t_touchdown)[:2, :2]
        foot_mid = np.mean([C.FOOT_NOMINAL[l][:2] for l in swing_legs], axis=0)
        out = {}
        for leg in swing_legs:
            offset = C.FOOT_NOMINAL[leg][:2] - foot_mid
            xy = u + Rz @ offset
            out[leg] = np.array([xy[0], xy[1], height])
        return out

    # ------------------------------------------------------------------
    def dcm_margin(self, p_com_xy, v_com_xy, foot_xy, contact):
        """Signed distance from the DCM *now* to the support polygon boundary.

        Positive = inside.  With fewer than three contacts the polygon
        degenerates to a segment and we return the perpendicular distance to it
        (which is why a trot has essentially no lateral margin).
        """
        return self.margin_of(self.dcm(p_com_xy, v_com_xy), foot_xy, contact)

    # ------------------------------------------------------------------
    def margin_ahead(self, p_com_xy, v_com_xy, foot_xy, contact, t_lead):
        """Margin of the DCM predicted ``t_lead`` ahead, support held fixed.

        This is the quantity the stand/walk decision has to be made on, and the
        distinction is not academic.  Deciding to step is not the same as having
        a foot on the ground: the swing takes T_STEP_NOM, and over that the DCM
        grows by exp(omega * t_lead) -- 4.7x at the nominal swing.  Judging the
        *current* DCM against the polygon therefore lifts a foot only once the
        robot is already past saving.  Measured on the old current-DCM test, a
        standing robot did not step until its CoM was moving sideways at
        1.20 m/s, by which point the DCM was 0.88 m outside the polygon one
        swing later.  On the predicted DCM the same trigger fires at 0.17 m/s.

        The support is held fixed on purpose: the question being asked is "if I
        do nothing, will I still be recoverable when a foot could next be
        down?", so the answer must not assume the step it is deciding whether
        to take.
        """
        xi = self.dcm(p_com_xy, v_com_xy)
        pts = foot_xy[contact]
        if len(pts) == 0:
            return -1.0
        u_0 = pts.mean(axis=0)
        xi_ahead = u_0 + (xi - u_0) * np.exp(self.omega * t_lead)
        return self.margin_of(xi_ahead, foot_xy, contact)

    # ------------------------------------------------------------------
    @staticmethod
    def margin_of(xi, foot_xy, contact):
        """Signed distance from a DCM point to the support polygon boundary."""
        pts = foot_xy[contact]
        if len(pts) == 0:
            return -1.0
        if len(pts) == 1:
            return -np.linalg.norm(xi - pts[0])
        if len(pts) == 2:
            a, b = pts
            ab = b - a
            n = np.linalg.norm(ab)
            if n < 1e-6:
                return -np.linalg.norm(xi - a)
            t = np.clip(np.dot(xi - a, ab) / (n * n), 0.0, 1.0)
            return -np.linalg.norm(xi - (a + t * ab))

        # convex hull of <=4 points: order by angle about the centroid
        ctr = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - ctr[1], pts[:, 0] - ctr[0]))
        hull = pts[order]
        margin = np.inf
        for i in range(len(hull)):
            a, b = hull[i], hull[(i + 1) % len(hull)]
            e = b - a
            n = np.array([-e[1], e[0]])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            margin = min(margin, np.dot(n / nn, xi - a))
        return float(margin)
