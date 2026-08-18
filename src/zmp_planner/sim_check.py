"""ROS-free closed-loop check of the planner + MPC + scheduler stack.

Integrates the same SRBD the MPC assumes, with feet placed exactly where the
planner asks (perfect swing tracking).  That is optimistic about the low level
but honest about the layer being tested: if the loop is unstable *here*, no
amount of gain tuning at 500 Hz will save it on hardware.

Run:  python -m zmp_planner.sim_check
"""

import numpy as np

from . import config as C
from . import kinematics as K
from .convex_mpc import ConvexMpc, build_reference
from .dcm_planner import DcmStepPlanner
from .gait import GaitScheduler, Phase
from .swing import SwingTrajectory


class SrbdSim:
    def __init__(self):
        self.p = np.array([0.0, 0.0, C.BODY_HEIGHT])
        self.v = np.zeros(3)
        self.rpy = np.zeros(3)
        self.w = np.zeros(3)
        # world frame: base at BODY_HEIGHT, feet on the ground plane z = 0
        self.feet = np.array([self.p + C.FOOT_NOMINAL[l]
                              + np.array([0.0, 0.0, -C.BODY_HEIGHT])
                              for l in range(4)])

    def step(self, forces, dt):
        Rz = K.rot_z(self.rpy[2])
        Ig = Rz @ C.INERTIA @ Rz.T
        tau = np.zeros(3)
        for leg in range(4):
            tau += np.cross(self.feet[leg] - self.p, forces[leg])
        self.w += np.linalg.solve(Ig, tau) * dt
        self.rpy += (Rz.T @ self.w) * dt
        acc = forces.sum(axis=0) / C.MASS + np.array([0, 0, -C.GRAVITY])
        self.v += acc * dt
        self.p += self.v * dt


def run(duration=6.0, cmd_schedule=None, verbose=True, push=None):
    dt = 1.0 / C.CONTROL_RATE
    sim = SrbdSim()
    gait = GaitScheduler()
    planner = DcmStepPlanner()
    mpc = ConvexMpc()
    swings = [SwingTrajectory() for _ in range(4)]

    cmd = C.CommandInput()
    forces = np.zeros((4, 3))
    targets = {}
    mpc_period = 1.0 / C.MPC_RATE
    t_next_mpc = 0.0

    want_stand = False
    log = {"t": [], "phase": [], "margin": [], "T": [], "p": [], "v": [],
           "n_stance": [], "tau_sat": [], "rpy": [], "u": [], "step_dur": []}
    steps_taken = 0
    pushed = False

    n = int(duration / dt)
    for i in range(n):
        t = i * dt
        if cmd_schedule is not None:
            cmd = cmd_schedule(t, cmd)

        # A shove is the only thing that asks the timing QP a hard question:
        # foothold adjustment answers small disturbances on its own, and step
        # timing only earns its keep once the reach box saturates.
        if push is not None and not pushed and t >= push[0]:
            pushed = True
            sim.v[:2] += np.asarray(push[1], dtype=float)

        contact = gait.contact_now()
        yaw = sim.rpy[2]

        if t >= t_next_mpc:
            t_next_mpc += mpc_period
            terrain_z = float(np.mean(sim.feet[contact, 2])) if contact.any() else 0.0
            margin = planner.dcm_margin(sim.p[:2], sim.v[:2],
                                        sim.feet[:, :2], contact)
            # "if I put all four down now, would the DCM be inside?" -- the
            # current diagonal support is a segment and almost always gives a
            # negative margin, so it is the wrong polygon to ask about stopping
            margin_stand = planner.margin_ahead(sim.p[:2], sim.v[:2],
                                                sim.feet[:, :2],
                                                np.ones(4, dtype=bool),
                                                C.DCM_LOOKAHEAD)
            want_stand = cmd.is_idle() and margin_stand > C.DCM_MARGIN_STAND
            should_step = (not cmd.is_idle()) or margin_stand < C.DCM_MARGIN_STEP

            planning_legs = gait.swing_legs if gait.swing_legs else gait.next_swing_legs
            u0 = sim.feet[contact, :2].mean(axis=0) if contact.any() else sim.p[:2]
            u, T, info = planner.solve(sim.p[:2], sim.v[:2], u0, yaw, cmd,
                                       planning_legs,
                                       gait.t_phase if gait.swing_legs else 0.0,
                                       gait.time_to_touchdown(),
                                       wz_meas=sim.w[2],
                                       t_step=gait.step_duration_ref())
            targets = planner.split_virtual_foot(u, yaw, planning_legs,
                                                 height=terrain_z, wz=cmd.wz,
                                                 t_touchdown=gait.time_to_touchdown())

            if gait.can_retime() and info["ok"]:
                gait.set_duration(T)
            if gait.phase == Phase.STAND and should_step:
                if gait.request_step():
                    steps_taken += 1
                    for leg in gait.swing_legs:
                        swings[leg].start(sim.feet[leg],
                                          targets.get(leg, sim.feet[leg]))

            table = gait.contact_table(mpc.N, mpc.dt)
            r_traj = np.zeros((mpc.N, 4, 3))
            cur = sim.feet.copy()
            landed = np.zeros(4, dtype=bool)
            p_pred = sim.p.copy()
            v_world = K.rot_z(yaw)[:2, :2] @ np.array([cmd.vx, cmd.vy])
            # Advance at the END: r_traj[k] is the moment arm at the START of
            # interval k, so r_traj[0] must be about the CoM now.  See the long
            # note in controller_node._predict_feet -- advancing first is what
            # banked the body into the direction of travel.
            for k in range(mpc.N):
                for leg in range(4):
                    if table[k, leg] and k > 0 and not table[k - 1, leg] \
                            and not landed[leg] and leg in targets:
                        cur[leg] = targets[leg]
                        landed[leg] = True
                    r_traj[k, leg] = cur[leg] - p_pred
                p_pred = p_pred + np.array([v_world[0], v_world[1], 0.0]) * mpc.dt

            x0 = np.concatenate((sim.rpy, sim.p, sim.w, sim.v, [-C.GRAVITY]))
            x_ref, yaw_traj = build_reference(sim.p, cmd, yaw,
                                              mpc.N, mpc.dt)
            x_ref[:, 5] = terrain_z + cmd.height
            forces, ok = mpc.solve(x0, x_ref, yaw_traj, r_traj, table)

            log["t"].append(t)
            log["phase"].append(int(gait.phase))
            log["margin"].append(margin)
            log["T"].append(info.get("T", 0.0))
            log["p"].append(sim.p.copy())
            log["v"].append(sim.v.copy())
            log["n_stance"].append(int(contact.sum()))
            log["tau_sat"].append(bool(info.get("saturated_high", False)))
            log["rpy"].append(sim.rpy.copy())
            log["u"].append(u.copy())

        # move swing feet along their trajectory
        phase_before, dur_before = gait.phase, gait.t_duration
        changed = gait.step(dt, want_stand)
        if changed and phase_before in (Phase.SWING_A, Phase.SWING_B):
            log["step_dur"].append(dur_before)
        if changed and gait.swing_legs:
            steps_taken += 1
            for leg in gait.swing_legs:
                swings[leg].start(sim.feet[leg], targets.get(leg, sim.feet[leg]))
        for leg in gait.swing_legs:
            if leg in targets:
                swings[leg].retarget(targets[leg])
            p_w, _ = swings[leg].sample(gait.swing_progress(), gait.t_duration)
            sim.feet[leg] = p_w

        f_applied = forces.copy()
        for leg in gait.swing_legs:
            f_applied[leg] = 0.0
        sim.step(f_applied, dt)

        if sim.p[2] < 0.12 or abs(sim.rpy[0]) > 0.8 or abs(sim.rpy[1]) > 0.8:
            if verbose:
                print(f"  FELL at t={t:.2f}s  z={sim.p[2]:.3f} rpy={sim.rpy}")
            return log, steps_taken, False

    return log, steps_taken, True


def _report(name, log, steps, alive):
    p = np.array(log["p"])
    v = np.array(log["v"])
    print(f"\n=== {name} ===")
    print(f"  survived      : {alive}")
    print(f"  steps taken   : {steps}")
    print(f"  final pos     : {np.round(p[-1], 3)}")
    print(f"  height min/max: {p[:, 2].min():.3f} / {p[:, 2].max():.3f}")
    print(f"  mean vx       : {v[:, 0].mean():.3f} m/s")
    print(f"  DCM margin min: {min(log['margin']):.4f} m")
    frac_stand = np.mean(np.array(log["phase"]) == int(Phase.STAND))
    print(f"  time standing : {100 * frac_stand:.1f}%")
    d = np.array(log["step_dur"])
    if d.size:
        print(f"  step duration : {d.min():.3f} / {np.median(d):.3f} / {d.max():.3f} s"
              f"  (min/median/max over {d.size} steps)")
        print(f"  timing spread : {100 * (d.max() - d.min()) / np.median(d):.0f}% "
              f"of nominal — how much authority the QP actually took")


def main():
    # 1. idle: the whole point -- must not shuffle
    log, steps, alive = run(4.0, lambda t, c: C.CommandInput())
    _report("idle (v_cmd = 0)", log, steps, alive)
    assert alive, "fell over while standing still"
    assert steps == 0, f"shuffled {steps} times while idle"

    # 2. forward walk
    def fwd(t, c):
        c.vx = 0.0 if t < 0.5 else 0.35
        return c
    log, steps, alive = run(6.0, fwd)
    _report("forward 0.35 m/s", log, steps, alive)

    # 3. walk then stop -- must settle into stand, not keep trotting
    def stop(t, c):
        c.vx = 0.35 if t < 3.0 else 0.0
        return c
    log, steps, alive = run(6.0, stop)
    _report("walk then stop", log, steps, alive)
    tail = np.array(log["phase"])[-30:]
    print(f"  last 0.6 s phases: {np.unique(tail)}  (0 = STAND)")

    # 4. shove while walking -- the case the timing QP exists for.  Foothold
    #    adjustment handles small disturbances alone; only once it saturates
    #    against leg reach does retiming carry any of the load, so this is the
    #    only test where the step duration should visibly move.
    def shove(t, c):
        c.vx = 0.0 if t < 0.5 else 0.30
        return c
    log, steps, alive = run(6.0, shove, push=(3.0, [0.0, 0.55]))
    _report("shove: +0.55 m/s lateral at t=3 s", log, steps, alive)

    # 5. shove while STANDING -- the report from the robot was that the leg only
    #    moved at the last moment.  What matters is not whether it survives but
    #    how far the DCM was allowed to travel before a foot left the ground.
    def standing(t, c):
        return C.CommandInput()
    for mag in (0.20, 0.35, 0.50):
        log, steps, alive = run(4.0, standing, verbose=False,
                                push=(1.5, [0.0, mag]))
        ph = np.array(log["phase"]); ts = np.array(log["t"])
        moved = np.flatnonzero((ph != int(Phase.STAND)) & (ts >= 1.5))
        react = f"{ts[moved[0]] - 1.5:.3f} s" if moved.size else "never stepped"
        v = np.array(log["v"]); p = np.array(log["p"])
        print(f"\n=== standing, shoved {mag:.2f} m/s sideways ===")
        print(f"  survived      : {alive}")
        print(f"  foot lifted   : {react}")
        print(f"  peak |v_y|    : {np.abs(v[:, 1]).max():.3f} m/s")
        print(f"  lateral travel: {abs(p[-1, 1] - p[0, 1]):.3f} m")

    print("\nAll checks completed.")


if __name__ == "__main__":
    main()
