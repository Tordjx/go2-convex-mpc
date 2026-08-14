"""Convex MPC over single rigid body dynamics (Di Carlo et al., IROS 2018).

State (13):  x = [rpy(3) | p(3) | omega(3) | v(3) | g]
Input (12):  u = [f_FL | f_FR | f_RL | f_RR], world frame ground reaction forces

Continuous dynamics, with the two standard approximations:

    d(rpy)   = Rz(yaw)^T omega          (yaw-only linearisation of the
                                         angular velocity -> Euler rate map)
    d(p)     = v
    d(omega) = Ig^-1 sum_i skew(r_i) f_i
    d(v)     = (1/m) sum_i f_i + g

The gravity augmentation makes the whole thing affine-free, which is what lets
the condensed problem be a plain QP.

Two departures from the original paper, both cheap:
  * A_k and B_k are rebuilt at every knot from the *predicted* yaw and the
    *predicted* foot positions, instead of frozen at the current state.  With
    the DCM planner supplying future footholds we have those for free, and it
    removes the dominant modelling error at speed.
  * A first-difference penalty on the forces, which buys a lot of smoothness at
    the joint level for one extra term in the Hessian.

The contact schedule enters as *parameters*, never as variables: swing feet get
their force box collapsed to zero.  That is precisely what keeps this convex,
and precisely why the gait had to be decided upstream.
"""

import numpy as np
import proxsuite

from . import config as C
from .kinematics import rot_z

NX = 13
NU = 12


def skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


class ConvexMpc:
    def __init__(self, horizon=C.MPC_HORIZON, dt=C.MPC_DT):
        self.N = horizon
        self.dt = dt
        self.nvar = NU * horizon
        self.n_in = 4 * 4 * horizon + self.nvar  # pyramid rows + force boxes

        self.qp = proxsuite.proxqp.dense.QP(self.nvar, 0, self.n_in)
        self._initialised = False

        self.L = np.tile(C.MPC_Q_DIAG, horizon)         # state weights
        self.u_prev = np.zeros(NU)
        self.iterations = 0
        self.status = ""

        # preallocated pyramid block (constant)
        self._Cpyr = self._build_pyramid()

    # ------------------------------------------------------------------
    @staticmethod
    def _guess(warm):
        """Warm start from the last iterate, or fall back to a fresh guess."""
        g = proxsuite.proxqp.InitialGuess
        return (g.WARM_START_WITH_PREVIOUS_RESULT if warm
                else g.EQUALITY_CONSTRAINED_INITIAL_GUESS)

    # ------------------------------------------------------------------
    def _build_pyramid(self):
        """|fx| <= mu fz, |fy| <= mu fz, written as rows <= 0."""
        blk = np.array([
            [1.0, 0.0, -C.MU],
            [-1.0, 0.0, -C.MU],
            [0.0, 1.0, -C.MU],
            [0.0, -1.0, -C.MU],
        ])
        rows = 4 * 4 * self.N
        Cm = np.zeros((rows, self.nvar))
        for k in range(self.N):
            for leg in range(4):
                r0 = 16 * k + 4 * leg
                c0 = NU * k + 3 * leg
                Cm[r0:r0 + 4, c0:c0 + 3] = blk
        return Cm

    # ------------------------------------------------------------------
    def _dynamics(self, yaw, r_feet):
        """Discrete A, B at one knot. r_feet: (4,3) foot positions - CoM."""
        Rz = rot_z(yaw)
        Ig = Rz @ C.INERTIA @ Rz.T
        Ig_inv = np.linalg.inv(Ig)

        Ac = np.zeros((NX, NX))
        Ac[0:3, 6:9] = Rz.T
        Ac[3:6, 9:12] = np.eye(3)
        Ac[11, 12] = 1.0

        Bc = np.zeros((NX, NU))
        for leg in range(4):
            Bc[6:9, 3 * leg:3 * leg + 3] = Ig_inv @ skew(r_feet[leg])
            Bc[9:12, 3 * leg:3 * leg + 3] = np.eye(3) / C.MASS

        # second-order ZOH: enough at dt = 30 ms, and it matters for the
        # rotational block where Ac is not nilpotent-small
        Ad = np.eye(NX) + Ac * self.dt + 0.5 * (Ac @ Ac) * self.dt ** 2
        Bd = (np.eye(NX) * self.dt + 0.5 * Ac * self.dt ** 2) @ Bc
        return Ad, Bd

    # ------------------------------------------------------------------
    def _condense(self, x0, yaw_traj, r_traj):
        """Build X = Aqp x0 + Bqp U for a time-varying system."""
        N = self.N
        Aqp = np.zeros((NX * N, NX))
        Bqp = np.zeros((NX * N, NU * N))

        Ad_list, Bd_list = [], []
        for k in range(N):
            Ad, Bd = self._dynamics(yaw_traj[k], r_traj[k])
            Ad_list.append(Ad)
            Bd_list.append(Bd)

        # forward recursion
        prev_A = np.eye(NX)
        for k in range(N):
            Ak = Ad_list[k]
            Aqp[NX * k:NX * (k + 1)] = Ak @ prev_A
            if k > 0:
                Bqp[NX * k:NX * (k + 1), :NU * k] = (
                    Ak @ Bqp[NX * (k - 1):NX * k, :NU * k])
            Bqp[NX * k:NX * (k + 1), NU * k:NU * (k + 1)] = Bd_list[k]
            prev_A = Aqp[NX * k:NX * (k + 1)]
        return Aqp, Bqp

    # ------------------------------------------------------------------
    def solve(self, x0, x_ref, yaw_traj, r_traj, contact_table):
        """
        x0            : (13,) current state
        x_ref         : (N, 13) reference trajectory
        yaw_traj      : (N,) predicted yaw at each knot
        r_traj        : (N, 4, 3) foot position minus CoM position, world
        contact_table : (N, 4) bool
        Returns (4,3) forces to apply now, in the world frame.
        """
        N = self.N
        Aqp, Bqp = self._condense(x0, yaw_traj, r_traj)

        L = np.diag(self.L)
        # force regularisation + first difference smoothing
        K = np.eye(self.nvar) * C.MPC_R_FORCE
        D = np.zeros((self.nvar, self.nvar))
        for k in range(N):
            D[NU * k:NU * (k + 1), NU * k:NU * (k + 1)] = np.eye(NU)
            if k > 0:
                D[NU * k:NU * (k + 1), NU * (k - 1):NU * k] = -np.eye(NU)
        K = K + C.MPC_R_DFORCE * (D.T @ D)

        err0 = Aqp @ x0 - x_ref.reshape(-1)
        H = 2.0 * (Bqp.T @ L @ Bqp + K)
        H = 0.5 * (H + H.T)
        g = 2.0 * (Bqp.T @ L @ err0)
        # tie the first input to the previous solution through the difference
        # term (D's first block has no predecessor otherwise)
        g[:NU] -= 2.0 * C.MPC_R_DFORCE * self.u_prev

        # ---- constraints -------------------------------------------------
        lo = np.zeros(self.nvar)
        hi = np.zeros(self.nvar)
        for k in range(N):
            for leg in range(4):
                i = NU * k + 3 * leg
                if contact_table[k, leg]:
                    lo[i:i + 3] = [-C.MU * C.FZ_MAX, -C.MU * C.FZ_MAX, C.FZ_MIN]
                    hi[i:i + 3] = [+C.MU * C.FZ_MAX, +C.MU * C.FZ_MAX, C.FZ_MAX]
                # swing: box collapses to zero -- the schedule entering the QP

        Cm = np.vstack((self._Cpyr, np.eye(self.nvar)))
        l_in = np.concatenate((np.full(4 * 4 * N, -1e20), lo))
        u_in = np.concatenate((np.zeros(4 * 4 * N), hi))

        if not self._initialised:
            self.qp.settings.eps_abs = C.MPC_QP_EPS_ABS
            self.qp.settings.eps_rel = C.MPC_QP_EPS_REL
            self.qp.settings.max_iter = C.MPC_QP_MAX_ITER
            self.qp.settings.verbose = False
            self.qp.settings.initial_guess = self._guess(warm=C.QP_WARM_START)
            self.qp.init(H, g, None, None, Cm, l_in, u_in)
            self._initialised = True
        else:
            self.qp.update(H=H, g=g, C=Cm, l=l_in, u=u_in)
        self.qp.solve()

        info = self.qp.results.info
        self.status = str(info.status)
        self.iterations = int(info.iter)
        solved = "SOLVED" in self.status

        # Only carry the iterate forward if it came from a solve worth trusting.
        # Re-seeding from a failed one makes the failure self-sustaining.
        self.qp.settings.initial_guess = self._guess(
            warm=C.QP_WARM_START and solved)

        sol = np.array(self.qp.results.x).flatten()
        if not np.all(np.isfinite(sol)):
            return self._gravity_fallback(contact_table[0]), False

        u0 = sol[:NU]
        self.u_prev = u0.copy()
        return u0.reshape(4, 3), True

    # ------------------------------------------------------------------
    @staticmethod
    def _gravity_fallback(contact):
        """Split body weight evenly across the feet in contact.

        Used if the QP ever fails: not good locomotion, but it keeps the robot
        holding itself up for the tick it takes to recover.
        """
        f = np.zeros((4, 3))
        n = max(int(np.sum(contact)), 1)
        for leg in range(4):
            if contact[leg]:
                f[leg, 2] = C.MASS * C.GRAVITY / n
        return f


def build_reference(p_com, cmd, yaw, N, dt):
    """Reference trajectory + predicted yaw sequence.

    Deliberately simple: hold the commanded roll/pitch offset (zero unless the
    operator is leaning the body), integrate the commanded twist, hold the
    commanded height.  Anything cleverer belongs in the planner, not here.
    """
    x_ref = np.zeros((N, NX))
    yaw_traj = np.zeros(N)

    v_world = rot_z(yaw)[:2, :2] @ np.array([cmd.vx, cmd.vy])
    p = p_com.copy()
    psi = yaw

    for k in range(N):
        psi = psi + cmd.wz * dt
        v_world = rot_z(psi)[:2, :2] @ np.array([cmd.vx, cmd.vy])
        p = p + np.array([v_world[0], v_world[1], 0.0]) * dt

        x_ref[k, 0:3] = [cmd.roll_ref, cmd.pitch_ref, psi]
        x_ref[k, 3:6] = [p[0], p[1], cmd.height]
        x_ref[k, 6:9] = [0.0, 0.0, cmd.wz]
        x_ref[k, 9:12] = [v_world[0], v_world[1], 0.0]
        x_ref[k, 12] = -C.GRAVITY
        yaw_traj[k] = psi

    return x_ref, yaw_traj
