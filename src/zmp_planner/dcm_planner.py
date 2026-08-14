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
              t_elapsed=0.0):
        """Returns (u, T_total, info).

        p_com_xy : CoM position, world, xy
        v_com_xy : CoM velocity, world, xy
        u_0      : current support centroid, world xy (the "stance foot")
        yaw      : body yaw
        cmd      : CommandInput
        swing_legs: leg indices about to touch down
        t_elapsed: time already spent in the current swing phase

        ``tau`` is parameterised over the time *remaining* in the step, not the
        full step.  This is not cosmetic: with a full-step tau, re-solving at
        50 Hz asks every tick for a foothold exp(omega*T) ~ 5.6 times the
        current DCM offset away, which is a positive feedback loop and drives
        a steady lateral drift.  With remaining time, tau -> 1 as the foot
        approaches touchdown and u -> the instantaneous capture point.
        """
        omega = self.omega
        xi_0 = self.dcm(p_com_xy, v_com_xy)

        t_left_nom = max(C.T_STEP_NOM - t_elapsed, 0.03)
        tau_nom = np.exp(omega * t_left_nom)
        tau_min = np.exp(omega * max(C.T_STEP_MIN - t_elapsed, 0.02))
        tau_max = np.exp(omega * max(C.T_STEP_MAX - t_elapsed, 0.05))

        # --- nominal quantities -------------------------------------------
        v_world = rot_z(yaw)[:2, :2] @ np.array([cmd.vx, cmd.vy])
        step_len = v_world * C.T_STEP_NOM
        # steady state over a *whole* step: (exp(omega T) - 1) b = step length.
        # b is the end-of-step offset, so this reference does not depend on how
        # much of the current step has already elapsed.
        b_nom = step_len / max(np.exp(omega * C.T_STEP_NOM) - 1.0, 1e-6)

        # nominal foothold: hips of the swinging pair at predicted touchdown.
        # This is the Raibert term surviving as a *reference* rather than as
        # the law itself, so it is built from the COMMAND: it says where we
        # would like to step if the robot were already at the commanded speed.
        foot_mid = np.mean([C.FOOT_NOMINAL[l][:2] for l in swing_legs], axis=0)
        Rz2 = rot_z(yaw)[:2, :2]
        u_nom = p_com_xy + v_world * t_left_nom + Rz2 @ foot_mid

        # ...and the reach anchor is built from the MEASURED velocity: where the
        # hips will actually be at touchdown, at the speed the robot is really
        # going.  The two differ by (v_cmd - v_meas) * t_left, and anchoring the
        # box on u_nom instead let that drift straight through into the
        # foothold: commanding 0.8 m/s while travelling 0.3 planted the foot
        # 0.15 m in front of its own hip, whose braking impulse slowed the robot
        # further and widened the gap again.  Separating the two makes the box a
        # statement about the leg (0.16 m from the hip, whatever the command is
        # doing) rather than about the operator's intention.
        u_reach = p_com_xy + v_com_xy * t_left_nom + Rz2 @ foot_mid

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

        # kinematic reach box, centred on the hips at touchdown. b is free.
        lb = np.array([u_reach[0] - C.STEP_REACH_X, u_reach[1] - C.STEP_REACH_Y,
                       -1e3, -1e3, tau_min])
        ub = np.array([u_reach[0] + C.STEP_REACH_X, u_reach[1] + C.STEP_REACH_Y,
                       +1e3, +1e3, tau_max])
        Cmat = np.eye(5)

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

        u = z[:2]
        tau = float(np.clip(z[4], tau_min, tau_max))
        T = t_elapsed + np.log(tau) / omega      # total phase duration

        self.saturated_high = tau > 0.98 * tau_max

        # Sitting on the reach box is the signal that foothold adjustment has
        # run out of leg -- which is exactly when step-timing adaptation is
        # supposed to take over, so it is worth being able to see it.
        offset = np.abs(u - u_reach)
        self.reach_saturated = bool(offset[0] >= C.STEP_REACH_X - 1e-4
                                    or offset[1] >= C.STEP_REACH_Y - 1e-4)

        info = {
            "ok": True,
            "tau": tau,
            "T": T,
            "reach_saturated": self.reach_saturated,
            "saturated_high": self.saturated_high,
        }
        return u, T, info

    # ------------------------------------------------------------------
    def split_virtual_foot(self, u, yaw, swing_legs, height=0.0):
        """Turn the virtual foot into two real touchdown positions.

        Each foot of the pair keeps its nominal lateral/longitudinal offset
        relative to the pair's hip midpoint, rotated into the world.
        """
        Rz = rot_z(yaw)[:2, :2]
        foot_mid = np.mean([C.FOOT_NOMINAL[l][:2] for l in swing_legs], axis=0)
        out = {}
        for leg in swing_legs:
            offset = C.FOOT_NOMINAL[leg][:2] - foot_mid
            xy = u + Rz @ offset
            out[leg] = np.array([xy[0], xy[1], height])
        return out

    # ------------------------------------------------------------------
    def dcm_margin(self, p_com_xy, v_com_xy, foot_xy, contact):
        """Signed distance from the DCM to the support polygon boundary.

        Positive = inside.  Used for the stand/walk hysteresis.  With fewer
        than three contacts the polygon degenerates to a segment and we return
        the perpendicular distance to it (which is why a trot has essentially
        no lateral margin).
        """
        xi = self.dcm(p_com_xy, v_com_xy)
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
