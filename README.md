# go2-dcm-mpc

DCM step planner + convex SRBD MPC for the Unitree Go2, running on hardware
through [`unitree_control_interface`](https://github.com/inria-paris-robotics-lab/unitree_control_interface).

The controller decides **where** to put the next foot and **when** to put it
down by solving a 5-variable QP, then decides **how hard** each foot pushes by
solving a 48-variable convex MPC, then maps that onto joints at 500 Hz. Foothold
*and* step timing are optimised together; the contact *sequence* is not.

```
                 200 Hz                                   500 Hz
  ┌────────────────────────────────────────┐   ┌──────────────────────────┐
  │ gait state machine   fixed sequence    │   │ FK  → foot positions     │
  │        ↓             adaptive durations│   │ clock advance            │
  │ DCM QP     5 vars, 2 eq  → u, τ        │   │ stance: τ = −Jᵀ Rᵀ f     │
  │        ↓                               │──▶│ swing : IK on Bézier arc │
  │ contact table over 4 knots             │   │ gain blend, τ clamp      │
  │        ↓                               │   │ send_command()           │
  │ SRBD QP  48 vars, 112 ineq → GRFs      │   └──────────────────────────┘
  └────────────────────────────────────────┘
```

Both QPs are solved with **proxsuite**.

---

## 1. Why a DCM template at all

Under the linear inverted pendulum model — constant CoM height `h`, point
support at `u`, massless legs, zero angular momentum — the CoM obeys

```
ẍ = ω²(x − u),        ω = √(g/h) = 5.54 s⁻¹  at h = 0.32 m
```

This is a saddle: one stable eigenvalue, one unstable. Splitting it out, the
**divergent component of motion**

```
ξ = x + ẋ/ω          ⟹    ξ̇ = ω(ξ − u)
```

carries the entire instability in a *first-order* equation. Everything the
controller has to stabilise is in `ξ`; the remaining mode takes care of itself.
That reduction is what makes a 5-variable QP sufficient to place a foot.

Integrating over a step of duration `T` from support point `u₀`:

```
ξ(T) = (ξ₀ − u₀)·e^{ωT} + u₀
```

### The change of variable that keeps it convex

At the end of the step we want the DCM to sit a fixed offset `b` from the *next*
foothold `u`, i.e. `ξ(T) = u + b`. Written out:

```
u + b = (ξ₀ − u₀)·e^{ωT} + u₀
```

With `T` as a decision variable this is nonlinear — the unknown sits in an
exponent, multiplying another unknown. Khadiv et al.'s trick is to optimise over

```
τ = e^{ωT}
```

instead. Since `ξ₀` and `u₀` are *measured constants* at solve time, the
constraint becomes **linear** in `(u, b, τ)`:

```
u + b − (ξ₀ − u₀)·τ = u₀
```

Two equalities, five unknowns `z = [uₓ, u_y, bₓ, b_y, τ]`. Recovering the timing
afterwards is just `T = ln(τ)/ω`. Nothing was relaxed or linearised away — this
is an exact reformulation, and it is the whole reason foothold and timing can be
optimised *jointly* rather than in sequence.

### The rest of the QP

Cost is a weighted pull towards steady-state walking values:

```
min ‖u − u_nom‖²_{W_u} + ‖b − b_nom‖²_{W_b} + W_τ(τ − τ_nom)²
```

- `b_nom` comes from the steady-state condition `(e^{ωT} − 1)·b = v_cmd·T`, with
  `T` the step duration the gait is **actually running** (`gait.step_duration_ref()`
  + `T_DOUBLE`), not `T_STEP_NOM`. That identity is not a preference, and feeding
  it the preferred duration while the QP was retiming is a pure speed bias — see
  "bugs worth knowing about".
- `u_nom` is the swinging pair's hip midpoint advanced by the **commanded**
  velocity, **plus the steady-state foothold lead** `v/ω − b_nom` — the Raibert
  heuristic surviving as a *reference* rather than as the control law. Without
  the lead the reference says "land under the body centre", which is the
  foothold for standing still, and it fights the DCM equality at every step.
  The displacement is integrated along the **arc** the body will actually
  travel (`arc_displacement`), which matters the moment a yaw command is mixed in.
- `τ_nom = e^{ω·t_remaining}`.

Inequalities are a kinematic reach box on `u` (0.14 × 0.10 m from the hip) and
bounds `τ ∈ [τ_min, τ_max]`. **The box is expressed in the body frame** — the two
constraint rows carry `Rz(yaw)ᵀ` — because leg reach is a property of the leg,
not of the world. See "bugs worth knowing about" below.

Two details that were not cosmetic:

**`τ` is parameterised over the time *remaining* in the step, not the full
step.** Re-solving at every tick with a full-step `τ` asks each time for a
foothold `e^{ωT} ≈ 5.9×` the current DCM offset away — positive feedback. It
produced a steady curving drift (1.07 m lateral over 1.69 m forward). With
remaining time, `τ → 1` at touchdown and `u →` the instantaneous capture point.

**The reach box is anchored on *measured* velocity while `u_nom` uses
*commanded* velocity.** The two differ by `(v_cmd − v_meas)·t_left`. Anchoring
the box on `u_nom` let that gap pass straight into the foothold: commanding
0.8 m/s while travelling 0.3 planted the foot 0.15 m ahead of its own hip, whose
braking impulse slowed the robot further and widened the gap again. Separating
them makes the box a statement about the *leg* rather than about the
operator's intention.

### Why this also kills the shuffle

When the DCM sits comfortably inside the support polygon, the `τ` needed to
reach the nominal `b` blows up, so the solution saturates against `τ_max`.
"Do not step when there is nothing to do" becomes a constraint the solver
respects, not a hand-written special case. The gait machine backs this up
structurally: `Phase.STAND` has no clock to advance.

---

## 2. Convex MPC over single rigid body dynamics

Di Carlo et al. (IROS 2018), essentially as published.

**State (13):** `x = [rpy | p | ω | v | g]` — gravity is augmented into the state
so the dynamics are linear rather than affine, which is what lets the condensed
problem be a plain QP.

**Input (12):** `u = [f_FL | f_FR | f_RL | f_RR]`, world-frame ground reaction
forces.

```
d(rpy) = Rz(yaw)ᵀ ω          (yaw-only linearisation of the ω → Euler rate map)
d(p)   = v
d(ω)   = I_g⁻¹ Σᵢ [rᵢ]× fᵢ
d(v)   = (1/m) Σᵢ fᵢ + g
```

Each knot is discretised with a second-order ZOH, then the horizon is
**condensed** to `X = A_qp x₀ + B_qp U` so the only decision variables are the
forces. Cost is state tracking + force regularisation + a first-difference
penalty on the forces.

The contact schedule enters as **parameters, never as variables**: a swing
foot's force box collapses to zero. That is precisely what keeps the problem
convex, and precisely why the gait had to be decided upstream.

Two departures from the paper, both cheap:

- `A_k`, `B_k` are rebuilt at every knot from the **predicted** yaw and the
  **predicted** foot positions, instead of being frozen at the current state.
  With the DCM planner supplying future footholds we have those for free, and it
  removes the dominant modelling error at speed.
- A first-difference penalty on the forces, which buys a lot of smoothness at
  the joint level for one extra term in the Hessian.

Friction is the standard pyramid approximation, `|fₓ| ≤ μf_z`, `|f_y| ≤ μf_z`,
at μ = 0.5 — four linear rows per foot per knot.

---

## 3. What is decided where

| Question | Decided by | How |
|---|---|---|
| Which legs swing together | **hardcoded** | `config.SWING_PAIRS` |
| Whether to step at all | DCM margin + hysteresis | `Phase.STAND` has no clock |
| *Where* to step | DCM QP | foothold `u` |
| *When* to touch down | DCM QP | `τ = e^{ω·t_remaining}`: 0.29 s cruising, 0.20 s shoved |
| How hard each foot pushes | convex MPC | GRFs over 4 knots |
| Joint angles | per-leg branch | stance: none. swing: closed-form IK |

The honest framing for an advisor: the gait **sequence** is a heuristic. What
the planner buys is adaptive phase *durations* within that fixed sequence —
exactly the scope of switching-time optimisation. Phases stretch and squeeze;
they cannot be inserted, deleted, or reordered.

### What this changes relative to vanilla convex MPC

In Di Carlo's formulation the gait is a **clock**. A fixed-frequency periodic
contact schedule is generated open-loop from `phase = (t·f) mod 1` plus per-leg
offsets and a duty factor; footholds come from a Raibert heuristic; the MPC
takes that schedule as a *parameter* and returns forces. Contact timing is never
a decision variable, so the only closed-loop responses to a disturbance are
different GRFs and a different Raibert foothold.

The DCM QP replaces the clock with a feedback law. Its two outputs land in
different places:

| output | goes to | replaces |
|---|---|---|
| `u` (foothold) | `split_virtual_foot` → swing targets | the Raibert heuristic, which survives only as the QP's reference `u_nom` |
| `τ = e^{ωT}` → `T` | `gait.set_duration()` | nothing — vanilla has no equivalent |

Three concrete consequences:

1. **`gait.t_duration` is rewritten every planning tick.** In vanilla it is
   `1/(2f)` forever.
2. **The MPC's own contact table changes shape.** `gait.contact_table()` unrolls
   the *current adapted* duration, so the force solve is consistent with the
   retiming rather than with a nominal clock.
3. **`STAND` can exist at all.** A clock-driven gait trots in place forever;
   here the clock stops, which is a timing decision the vanilla formulation
   cannot express.

The coupling matters more than either output alone: foothold and timing are
decided by the *same* QP against the *same* equality constraint, so they trade
off against each other. When the foothold saturates against leg reach, timing
takes up the slack automatically. In vanilla they are not even in the same
computation.

---

## 4. The 500 Hz layer

Per leg, per tick:

- **Stance:** `τ = −Jᵀ Rᵀ f` — the Jacobian *transpose*, not the inverse. Pure
  torque, `kp = 0`, with `kd = 1.2` damping only to fight encoder noise.
- **Swing:** closed-form IK onto the trajectory, `kp = 28`, `kd = 0.9`.
  Horizontal motion is a quintic in normalised phase so velocity *and*
  acceleration vanish at both ends — a nonzero horizontal velocity at touchdown
  is what turns a clean footfall into a scuff. Vertical is a two-piece Bézier
  through an 8 cm apex, blending into a small constant descent rate near
  touchdown so contact is *made* rather than approached asymptotically.
- **Gain blending** over 35 ms across each contact transition. Stepping the
  gains instead of ramping them gives a visible kick at every footfall.
- Torques clamped to `TAU_MAX` before they leave.

The swing trajectory is re-evaluated against the *current* target every tick, so
a foothold that moves mid-swing is tracked smoothly instead of jumping. After
`COMMIT_FRACTION = 0.55` of the swing the duration is latched: Khadiv's
formulation re-solves every tick, but on hardware a `τ` that keeps moving late
in the swing rewrites the MPC's contact table mid-horizon, the solution jumps,
the warm start goes cold and the forces chatter. Latching costs a little
adaptivity and buys a lot of quiet.

---

## 5. Floating-base estimation

The interface reports joint angles, joint velocities and an IMU — no base state,
and without a CoM velocity there is no DCM, hence no planner at all.
`estimator.py` rebuilds it from IMU attitude plus stance-foot odometry:

```
height    z = foot_radius − mean_stance(p_foot_z)
velocity  v = −mean_stance(v_foot)        (a stance foot is fixed in world)
```

with every foot expressed relative to the base but in world axes. `x`/`y` is the
integral of that velocity and therefore **drifts** — but only *relative*
position is ever used, and the DCM is measured against the feet, which drift
with it.

Velocity is low-passed at 10 Hz. At 25 Hz, touchdown transients reached foot
placement and cost an earlier controller a fall at speed; 10 Hz filters them for
about 16 ms of extra lag.

Using this package's own closed-form kinematics rather than Pinocchio's is
deliberate: the same kinematics that place the feet also estimate the base, so
an error in them shows up as a fall in simulation instead of being masked by a
second model. In simulation `--set STATE_SOURCE=truth` swaps in the simulator's
`/odometry/filtered` to isolate estimation error.

---

## 6. Real-time architecture

Two rates, **one process, one thread**:

```
500 Hz  sensor callback           200 Hz  planning timer
------------------------------    ---------------------------------
send the previous tick's command  DCM QP   -> foothold u, timing τ
read q, dq, IMU -> base state     unroll   -> contact table over N
advance the gait clock            SRBD QP  -> ground reaction forces
per-leg torque / impedance map
```

The planning timer never touches the actuators and the sensor callback never
solves a QP; they meet at one mutex-protected struct. The command sent at the
*top* of each tick carries the *previous* tick's torques, because the watchdog
only cares that `/lowcmd` keeps arriving, and computing first would put this
tick's cost inside its gap budget.

**Handing the planner its own thread is the obvious design and it does not
work.** With two 500 Hz LowState subscriptions (the interface's and this node's)
plus a numpy-heavy QP, the GIL thrashes badly enough that the control callback
measured **1134 ms** between commands, against 7 ms single-threaded. The lock is
still needed — the planner mutates the shared struct — but the concurrency it
guards is cooperative, not parallel.

### Why it fits the hardware watchdog

The real robot's watchdog ships at `n_fail=2` at 100 Hz, i.e. a **20 ms**
tolerance on the gap between commands. In a single thread, a planning tick
blocks the command loop for as long as it takes, so the planner must be cheap
enough to hide inside that.

| | horizon | rate | QP size | planning tick |
|---|---|---|---|---|
| earlier config | 12 × 30 ms | 50 Hz | 144 var, 336 ineq | 25–90 ms — simulation only |
| **current** | 4 × 50 ms | 200 Hz | 48 var, 112 ineq | **< 1 ms** |

Measured on this machine, 600 solves at 0.35 m/s:

| | median | p95 | max |
|---|---|---|---|
| SRBD MPC | 0.30 ms | 0.35 ms | 0.99 ms |
| DCM QP | 0.08 ms | 0.09 ms | 0.19 ms |

Shortening the horizon and raising the rate is what moved this from "needs its
own process" to "runs untethered in one thread". The 200 ms lookahead still
straddles a step boundary, which is what the MPC actually needs it for. **If you
lengthen the horizon again, watch `gap` in the status line before trusting it on
the robot.**

---

## 7. Bring-up

```bash
# simulation, one terminal each
./scripts/go2.sh sim
./scripts/go2.sh watchdog
./scripts/go2.sh zmp --sim                # joystick / keyboard teleop
./scripts/go2.sh go                       # or the pad's unlock button

# repeatable headless run, no operator
./scripts/go2.sh zmp --sim --input none --const-x-vel 0.35
```

Real robot, after setting the NIC to a static 192.168.123.222/24:

```bash
SIM=0 ./scripts/go2.sh sportsmode-off
SIM=0 ./scripts/go2.sh watchdog
SIM=0 ./scripts/go2.sh zmp
```

The robot moves itself to `Q_STAND`, settles, then blends into the controller.
`/cmd_vel` works for scripted commands and lands on the same slew-limited
setpoints. The height stick drives `cmd.height`; the d-pad leans the body
through `cmd.roll_ref` / `cmd.pitch_ref`.

Anything in `config.py` can be overridden from the command line, checked against
that module so a typo is an error rather than a silent no-op:

```bash
./scripts/go2.sh zmp --sim --set T_STEP_NOM=0.26 --set W_DCM_OFFSET=8
./scripts/go2.sh zmp --dump-config
```

### Validate before touching hardware

```bash
./scripts/go2.sh zmp-check          # python -m zmp_planner.sim_check
```

Closed-loop against the same SRBD the MPC assumes, with perfect swing tracking.
Optimistic about the low level, honest about the layer being tested: if it is
unstable here, gain tuning at 500 Hz will not save it. Current results:

| case | outcome |
|---|---|
| idle, `v_cmd = 0` | **0 steps**, 100 % standing, height held to ±2 mm — no shuffle |
| forward 0.35 m/s | step 0.471–0.475 s (the slow gait it prefers), DCM margin −0.045 |
| walk then stop | settles into `STAND` and stays there, 32 % standing |
| **+0.55 m/s lateral shove** | survives; DCM margin −0.104 (was −0.180 before the foothold work) |
| standing, shoved 0.20–0.50 m/s | foot lifts within one planning tick |

Note the shove case retimes by only ~5 % now, against ~40 % before. That is not
the timing weight going stiff — it is the reach box no longer binding, so the
**foothold** absorbs the disturbance instead of the clock, and the DCM margin
says that is the better of the two responses (−0.104 against −0.180). Timing
adaptation is still there; it is just no longer the first thing reached for.

And on the simulated robot (pybullet, leg odometry — the only place base
attitude, ride height and foot-to-foot gaps are real), swept across the envelope
at the current tuning, nothing fell anywhere in it:

| command | achieved | swing | roll p-p | z p-p | reach saturated |
|---|---|---|---|---|---|
| idle | — | — | 0.1° | 6 mm | 100 % standing, 0 steps |
| vx 0.30 | 0.20 | 0.498 s | 3.1° | 10 mm | 8 % |
| vx 0.70 | 0.43 | 0.472 s | 5.5° | 18 mm | 6 % |
| vx 1.10 | 0.63 | 0.360 s | 3.7° | 32 mm | 14 % |
| vy 0.40 | 0.05 | 0.467 s | 3.4° (9.5° **lean**) | 10 mm | 9 % |
| wz 2.0 | 1.48 | 0.270 s | 1.4° | 15 mm | 0 % |
| wz 3.0 | 2.01 | 0.154 s | 1.1° | 16 mm | 0 % |
| vx 0.7 → stop | settles | — | — | — | returns to `STAND`, 21 mm drift |

Read the swing column against the reach column: the gait holds the slow ~0.47 s
swing it prefers up to about 0.7 m/s and shortens only when the leg's sweep
demands it, with the box out of the way. Read the `vy` row for the honest
weakness — laterally the robot **leans 9.5° and translates 0.05 m/s**, which is
a lean, not a step.

The last case is the one the timing QP exists for. Foothold adjustment absorbs
small disturbances on its own; only when it saturates against leg reach does
retiming carry any of the load. A run where the shove case shows a *small*
spread means the timing weight has gone stiff again.

Shove *phase* matters as much as shove magnitude — a disturbance landing late in
a swing is a different problem from one landing at liftoff. When tuning, sweep
the push time across a full gait cycle rather than fixing it; a single push time
will happily report a number that is an artefact of where the clock happened to
be.

### Watching a run

```bash
./scripts/go2.sh rviz                 # robot_state_publisher + bridge + rviz2
ros2 topic echo /zmp_planner/debug    # margin, τ, T, phase, progress, reach-sat, f_z
```

---

## 8. Bugs worth knowing about

Every one of these looked fine on paper.

1. **`τ` over the full step instead of the remaining time** — section 1.
2. **Nominal footholds built from `HIP_OFFSET` alone**, dropping the abduction
   link `L1 = 0.0955`. Stance width 9 cm instead of 28 cm. The robot was
   laterally unstable *standing still* — `v_y` grew at roughly `e^{ωt}` — and no
   weight tuning fixed it, because the support polygon genuinely was that
   narrow. Use `config.FOOT_NOMINAL`.
3. **The reach box was applied to `u`'s world components.** Leg reach is a
   body-frame quantity; bounding it in world axes lets a yawed robot trade
   longitudinal reach for lateral reach. At yaw 45° a purely forward command
   leaked ~6 cm sideways, and the worst case (yaw 117°, old limits 0.20 × 0.10)
   allowed **0.224 m** of body-lateral travel — past the 0.142 m half-track, so
   the swing foot crossed the centreline and hit its neighbour. The two
   constraint rows now carry `Rz(yaw)ᵀ`, and `u` is re-clipped to the box after
   the solve rather than trusting the iterate.
4. **`BODY_HEIGHT` outside `[HEIGHT_MIN, HEIGHT_MAX]`.** The teleop height
   setpoint is *initialised* at `BODY_HEIGHT` but *clamped* into the window, so
   at 0.40 against a 0.34 ceiling the setpoint snapped down the first time the
   height axis moved and the body sank 6 cm at `HEIGHT_SLEW` — a slow collapse
   while standing, which then "recovered" because it was simply the new height.
   0.40 was untenable anyway: the knee clamp caps the base at 0.411 m, and at
   that extension the leg's horizontal workspace collapses to **9.2 cm**, against
   a reach box asking for 20.

5. **The stand→walk trigger judged the DCM *now*, against the wrong polygon.**
   `should_step` fired on `margin < -DCM_MARGIN_WALK` (0.075) — but that
   threshold is sized for the *two-foot diagonal line* of a swing phase, where
   the margin naturally runs −0.12 to −0.17, while the STAND decision is made
   against the *four-foot* polygon where the margin runs up to +0.142. Requiring
   it to go 0.075 m **negative** there meant a standing robot did not lift a
   foot until its CoM was moving sideways at **1.20 m/s**. Worse, judging the
   current DCM ignores that a step decision only pays off `T_STEP_NOM` later,
   over which the DCM grows `e^{ωT} = 4.7×`. Both are fixed by deciding on
   `margin_ahead()` — the DCM predicted one swing ahead, support held fixed —
   against a threshold of 0. Measured on a 0.20 m/s standing push: reaction time
   2.196 s → under one planning tick, peak `v_y` 0.591 → 0.247 m/s, lateral
   travel 0.281 → 0.068 m. The old trigger's signature was a peak `v_y` of
   ~0.6 m/s *regardless of push size* — it always waited for the divergence to
   reach the threshold, which on hardware reads as "the leg moved at the last
   moment".

6. **The reach box was anchored on the wrong prediction.** The box bounds `u`
   against `u_reach`, "where the hip will be at touchdown" — but that was
   computed as `p_com + v·(T_STEP_NOM − t_elapsed)`, i.e. the CoM at the
   *nominal* remaining time. Once the timing QP was given real authority it
   routinely lands well before that, so the box was enforced around a point the
   robot never reaches and the foot overshot by `v·(t_nominal − T)`. With a 2 cm
   box at 0.9 m/s, touchdowns landed **7.3 cm** from the hip. Fixed by passing
   the gait's actual `time_to_touchdown()` into the solve — and by dropping a
   10 ms floor on it, which near touchdown predicted the hip further down the
   track than it would be and biased the whole box forward. Touchdowns now sit
   inside the box to within 1–2 mm at 0.9 m/s, the irreducible CoM prediction
   error over one planning tick.

   Note this bug was *created* by fixing the timing authority: the two times
   were the same quantity while `τ` never moved. Worth remembering that
   `t_left_nom` (the duration we want, the reference for `τ`) and
   `time_to_touchdown()` (the duration we will get, the horizon for predicting
   the hip) are different quantities that happened to coincide.

7. **Yaw could not reach the step-timing decision at all.** The DCM recursion
   is purely translational. Forward motion pushes the DCM out, the reach box
   binds, and `τ` shrinks — the documented mechanism, and it works. But under
   pure yaw the CoM barely moves, so `(ξ₀ − u₀)·τ ≈ 0` whatever `τ` does: no
   pressure on timing, while the legs sweep through an arc the QP cannot see.
   Spinning at 3 rad/s, the minimum gap between two feet was **12 mm**.

   `STEP_REACH` does not catch this either, because it bounds where a foot
   *lands*; the excursion is set at *liftoff*, by how far the body drove during
   stance. Fixed by bounding `τ_max` with the leg itself:
   `config.max_stance_for_reach()` inverts `foot_excursion()` for the longest
   stance whose sweep still fits the leg, and the QP is told so. Yaw now
   shortens the step the same way translation always did.

   | | min foot-to-foot gap | steps |
   |---|---|---|
   | forward 0.35 m/s | 0.246 → 0.246 m | 29 → 29 |
   | vx 0.30 + yaw 3.0 | 0.092 → 0.108 m | 17 → 22 |
   | spin 3.0 rad/s | **0.012 → 0.111 m** | 13 → 21 |

   Slow where it can be, quick only where the legs demand it.

8. **The MPC lookahead did not cover a half-cycle.** At `4 × 0.05 = 0.20 s`
   against a 0.47 s half-cycle, the MPC never saw the next liftoff coming, so it
   could not load the diagonal pair before the other two left and the body
   dropped at every transition. Measured z swing **12.4 → 4.4 mm** at 6 knots,
   for 0.2 ms more solve time (0.39 → 0.59 ms median). Longer is *not* better:
   past the current phase the contact table extrapolates with **nominal**
   durations and the QP trusts it, so 8 and 10 knots were worse again (15 mm and
   28 mm at 0.7 m/s). Aim for 0.7–0.8 of a half-cycle; `validate()` warns
   outside that.

9. **Ground height was sampled from the current contact pair.** During a trot
   that is a *different pair every step*, so any per-foot height error entered
   the MPC's height reference as a square wave at the step frequency (~2.5 mm
   from a plausible ±5 mm spread) and the MPC tracked it faithfully. Terrain
   changes slowly, the contact schedule does not — `terrain_z` is now low-passed
   at `TERRAIN_FILTER_HZ`. Invisible in `sim_check`, where every foot is exactly
   on the plane; it only bites on hardware.

10. **The reach box was narrower than the foothold the planner was aiming at.**
    `STEP_REACH_X = 0.06` sounds conservative and behaves like a fault. A trot at
    `v` must land its foot roughly a lead ahead of the hip, so above ~0.25 m/s the
    box was *infeasible*, and the QP escaped through the only variable it had
    left: `τ`. The gait was therefore permanently "accelerated" — 0.216 s swing at
    0.7 m/s, pinned at `T_STEP_MIN` by 1.1 m/s — and had no timing range left when
    a disturbance actually needed it. Measured reach saturation was **98 %** of
    every run. At 0.14 it is 6 %, the swing sits at 0.47 s, and 0.18/0.205 measure
    identically, so 0.14 is where the box stops binding. The box is a statement
    about the *leg*; what bounds the leg over a whole stance is
    `max_stance_for_reach()`, and that is what should set the cadence.

11. **`b_nom` was built from the duration the gait *prefers*, not the one it is
    taking.** `(e^{ωT} − 1)·b = stride` is an identity, so feeding it `T_STEP_NOM`
    while the QP was running 0.36 s asked for a stride of `v·T_STEP_NOM` to be
    delivered inside a 0.36 s step. No gait can do that, so the equality delivered
    a shorter stride instead and the robot simply walked slower than commanded, by
    exactly `T_nom(e^{ωT_a} − 1) / (T_a(e^{ωT_nom} − 1))` — 0.76 at `T_a` 0.44,
    0.54 at 0.36. Predicted 0.78 and measured 0.78 in `sim_check`, 0.66 on the
    simulated robot. It reads as "poor speed tracking" and it is one line of
    algebra, and it gets worse the harder the QP retimes.

12. **`u_nom` had no lead, and the prediction ignored the turn.** The location
    reference was the CoM at touchdown — the foothold for *standing still* — so
    the location cost pulled the stride back to zero while the equality pushed it
    out, a second speed bias compounding the first. And the command was rotated
    into the world **once**, at the current yaw, then multiplied by time: correct
    only at `wz = 0`. At 1.5 rad/s the body turns 34° during a swing, so a
    "forward" command was integrated 34° off by touchdown, the foothold went to the
    side of the arc, and coupled forward+yaw did not advance at all (`vx` −0.05 m/s
    for a 0.5 m/s command). `arc_displacement()` is the exact closed form;
    `build_reference` in the MPC had been doing this correctly all along.

13. **The excursion model assumed a stance the gait does not walk.**
    `foot_excursion` returned `v·stance/2` — "lands half a stride ahead, leaves
    half a stride behind" — which is true only if the planner aims at the half
    stride. It aims at `foothold_lead()`, roughly half of that, so the foot lands
    near the hip and spends the whole stance walking backwards out of the leg. The
    liftoff end is the one that runs out. At 0.74 m/s over a 0.53 s stance the old
    model predicted 0.195 m, the honest one 0.289, and the robot showed 0.268.
    Believing the symmetric model let `max_stance_for_reach()` hold a 0.45 s step
    where the leg had room for 0.33: roll p-p **15°**, 40 mm of height swing, and
    the front and rear feet closing to **10 mm**. This one only appears once the
    reach box (bug 10) stops hiding it — the tight box was capping the excursion
    for the wrong reason.

14. **Longer MPC lookahead is worse, and the rule that said otherwise was
    measured at a different gait.** The "aim for 0.7–0.8 of a half-cycle"
    guidance came from `T_STEP_NOM = 0.28`. At 0.5 it inverts: 8 knots (0.74 of a
    half-cycle) gave roll p-p 18.7° against 5.5, z swing 41 mm against 18, and
    twice the planning tick; scaling `dt` to hold the ratio was equally bad
    (roll 10.4°, mean pitch −14°). `contact_table` extrapolates with **nominal**
    durations past the current phase and the QP trusts it completely, so the
    slower the nominal swing, the more confident nonsense a long horizon buys.
    `validate()` now only warns about the too-long side.

Bugs 3, 4, 5, 6, 7, 8, 10 and 13 are all *relations between two constants* — or between a
constant and the geometry it is applied to — that read fine individually.
`config.validate()` now checks them, and every other pair like them, at
start-up:

```bash
./scripts/go2.sh zmp --dump-config          # runs validate() first
```

Also, on the joint ordering: `unitree_control_interface` already applies
`_urdf_to_unitree_index_array` in both directions, so the callback hands over
URDF order (`FL, FR, RL, RR`) and `send_command` wants it back. **Do not
reintroduce a permutation** — an earlier revision applied it a second time,
which swaps left and right legs. Verify on hardware anyway: hold one leg,
command a small `tau_ff` on index 0, confirm FL is what moves.

`INERTIA` is a composite estimate, not trunk-only URDF values (the legs
contribute roughly 30 % of `Iyy`). Recompute with
`pin.ccrba(model, data, q_nom, 0)` on your own URDF.

---

## 9. Known limitations

- **LIPM assumptions.** Constant CoM height, point support, massless legs, zero
  angular momentum. Fine on flat ground; degrades on slopes unless you go to the
  variable-height / VRP extensions.
- **A trot's diagonal support is a line segment**, so lateral DCM margin is
  essentially zero. Roll authority comes entirely from GRF distribution across
  the pair — the MPC's job, not the template's. This is why `dcm_margin` returns
  a perpendicular distance for two contacts, and why the stand/walk decision is
  evaluated against the *all-stance* polygon instead. It is also why **sideways
  motion barely works**: 0.4 m/s commanded buys 0.05 m/s of travel and 9.5° of
  lean. Nothing in the foothold or timing layers changes that; it needs roll
  authority the geometry does not have.
- **A slow gait costs base stability, and the cadence has to be scheduled.** A
  longer swing at a given speed is a longer stance, which is more hip-relative
  excursion *and* more time balancing on the line: at 0.7 m/s, going from a
  0.36 s swing to 0.47 s cost roll p-p 2.2° → 6.4° and z swing 14 → 18 mm. The
  gait therefore cannot be uniformly slow — `REACH_BUDGET` sets the speed above
  which `max_stance_for_reach()` starts shortening it, and 0.58 is where the slow
  gait survives without the roll (see `config.py` for the measured table).
  `T_DOUBLE` is the other lever on step frequency and is *not* interchangeable
  with `T_STEP_NOM` — but do not reach for it to go slower, because it sets the
  minimum stance and so caps top speed.
- **One scalar `τ`** maps cleanly onto trot by symmetry and onto nothing else. A
  crawl or an aperiodic sequence needs a different planner.
- **Timing authority is a weight ratio, and the weights are not comparable at
  face value.** `τ = e^{ωT} ≈ 5.9` moves by O(1) while the foothold moves by
  O(0.05 m), so equal weights make the timing term ~400× the stiffer of the two.
  At `W_STEP_TIMING = 1.0` the step duration was measurably *constant* even under
  a 0.55 m/s shove. It is now 0.01, which gives ~7 % spread cruising and ~40 %
  when shoved. Push it lower and the gait retimes continuously even undisturbed,
  which chatters the MPC contact table. The `reach_saturated` flag in
  `/zmp_planner/debug` marks the moments when timing should be taking over.
- **Commanded torque ≠ realised torque.** The Go2 runs current control with a
  torque constant; friction, gearing and thermal drift mean the realised force
  differs from the MPC's, and nothing in this loop learns about that error.
- **No WBC.** Stance legs get pure torque and swing legs get IK+PD, with nothing
  enforcing joint limits, torque limits, or MPC/kinematics consistency jointly.
  A WBIC-style QP (Kim et al. 2019) between the MPC and the joints is the
  natural next increment — then `q` is owned by one layer for all four legs.

---

## 10. Where this sits relative to the thesis direction

This is the strong classical baseline, not the endpoint. Free-time phase
durations inside a whole-body OCP (aligator) get you the same timing adaptation
without the LIPM template mismatch, at the price of a harder solve. Neither
touches the contact *sequence* — only contact-implicit formulations or a search
over modes do.

---

## Layout

```
src/zmp_planner/
  config.py          every tunable constant; --set overrides any of them,
                     and validate() rejects combinations that disagree
  dcm_planner.py     the 5-variable foothold + timing QP
  convex_mpc.py      the SRBD MPC and its reference generator
  gait.py            contact state machine, horizon unrolling
  swing.py           swing foot trajectory
  kinematics.py      closed-form FK / IK / Jacobian for a Go2 leg
  estimator.py       IMU + stance-foot leg odometry
  controller_node.py the ROS 2 node: two rates, one thread
  sim_check.py       ROS-free closed-loop check against the same SRBD
  teleop.py          joystick / keyboard input layer
  rviz_bridge.py     /lowstate -> /joint_states, out of process
scripts/
  go2.sh             bring-up helper for sim and hardware
  go2_rviz.launch.py robot_state_publisher + bridge + rviz2
  plot_lowstate.py   plot a recorded rosbag
```

## References

- Di Carlo, Wensing, Katz, Bledt, Kim, *Dynamic Locomotion in the MIT Cheetah 3 through Convex Model-Predictive Control*, IROS 2018
- Khadiv, Herzog, Moftah, Righetti, *Walking Control Based on Step Timing Adaptation*, T-RO 2020
- Englsberger, Ott, Albu-Schäffer, *Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion*, T-RO 2015
- Kim, Di Carlo, Katz, Bledt, Kim, *Highly Dynamic Quadruped Locomotion via Whole-Body Impulse Control*, IROS 2019

## License

See [LICENSE](LICENSE).
