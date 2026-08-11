# MPC Locomotion Control of the Unitree Go2 Quadruped Robot in MuJoCo
This repository implements a **Convex Model Predictive Controller (MPC)** for the Unitree Go2 quadruped robot, including contact-force optimization, centroidal linearized dynamics, Raibert-style foot planning, swing-leg path generation and MuJoCo simulation.

Developed as part of the **UC Berkeley Master of Engineering (MEng)** capstone project in Mechanical Engineering.

## Introduction

The controller is designed following the methodology described in the following publication:

> **"Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control"**  
> https://dspace.mit.edu/bitstream/handle/1721.1/138000/convex_mpc_2fix.pdf

The objective of this project is to reproduce the main ideas presented in the paper — particularly the **contact-force MPC formulation**, convex optimization structure, and robust locomotion behavior—while integrating them into a modern, modular robotics control pipeline.

## Locomotion Capabilities

The controller achieves the following performance in MuJoCo simulation:

### Linear Motion
- **Forward speed:** up to **0.8 m/s**
- **Backward speed:** up to **0.8 m/s**
- **Lateral (sideways) speed:** up to **0.4 m/s**
<p align="center">
  <img src="media/forward_walking.gif" width="300">
  <img src="media/side_walking.gif" width="300"><br/>
  <sub><b>examples/ex02</b>: Forward walking &nbsp;&nbsp; <b>examples/ex03</b>: Side walking</sub>
</p>

### Rotational Motion
- **Yaw rotational speed:** up to **4.0 rad/s**

<p align="center">
  <img src="media/yaw_rotation.gif" width="600"><br/>
  <sub><b>examples/ex04</b>: Trot rotation</sub>
</p>


### Supported Gaits
- Trot gait (tested at 3.0 Hz with 0.6 duty cycle)

## Controller Overview

Our motion control stack includes:

- **Centroidal MPC (~30-50 Hz)**  
Contact-force–based MPC implemented via **CasADi** using OSQP, solving a convex QP each cycle. The prediction horizon spans one full gait cycle, divided into 16 time steps.

- **Reference Trajectory Generator (~30-50 Hz)**  
Generates centroidal trajectory for MPC based on user input.

- **Swing/Stance Leg Controller (200 Hz)**  
    - Swing-phase: impedance control with foot trajectory and force tracking
    - Stance-phase: joint torque computation to realize MPC contact forces

- **Gait Scheduler and Foot Trajectory Generator (200 Hz)**  
    - Determines stance/swing timing
    - Compute touchdown position for swing-foot using Raibert style foot placement method and - - Compute swing-leg trajectory using minimal jerk quintic polynomial with adjustable apex height

## Libraries Used

### Physics Simulation
- **MuJoCo** — https://github.com/google-deepmind/mujoco

### Kinematics and Dynamics
- **Pinocchio** — https://github.com/stack-of-tasks/pinocchio

## Installation and Dependencies
Linux is recommended, other OS not tested.
### 1. Clone the repository
```bash
git clone https://github.com/elijah-waichong-chan/go2-convex-mpc.git
cd go2-convex-mpc
```

### 2. Create a Conda environment
```bash
conda env create -f environment.yml
conda activate go2-convex-mpc
```

If you see import errors (e.g., ModuleNotFoundError: convex_mpc) rerun:
```bash
pip install -e .
```

### 3. Quick check
Recommended on Linux if you have pip --user packages installed:
```bash
export PYTHONNOUSERSITE=1
```
Run import check:

```bash
python - <<'PY'
import mujoco, pinocchio, casadi, convex_mpc
print("mujoco:", mujoco.__version__)
print("pinocchio:", pinocchio.__version__)
print("casadi:", casadi.__version__)
print("convex_mpc: OK")
PY
```

## Run Examples
Run any demo from the repo root:
```bash
python -m examples.ex00_demo
python -m examples.ex01_trot_in_place
python -m examples.ex02_trot_forward
python -m examples.ex03_trot_sideway
python -m examples.ex04_trot_rotation
```

### Interactive Teleoperation
Drive the robot yourself in a live MuJoCo viewer (no pre-scripted command schedule, no replay):
```bash
python -m examples.ex05_teleop                          # keyboard
python -m examples.ex05_teleop --input joystick         # gamepad (evdev, Linux)
python -m examples.ex05_teleop --list-joysticks         # show connected devices
python -m examples.ex05_teleop --gait-hz 2.5 --gait-duty 0.65 --realtime 0.5 --plot
```

Options:

| Flag | Meaning |
| --- | --- |
| `--input {keyboard,joystick,auto}` | which device drives the commands (`auto` tries the joystick, falls back to keyboard) |
| `--joystick-path` / `--joystick-name` | which evdev device to open (path wins; by default the first gamepad found) |
| `--list-joysticks`, `--joystick-monitor` | inspect devices / check the axis mapping live |
| `--axis-forward`, `--axis-lateral`, `--axis-yaw`, `--axis-heave`, `--axis-roll`, `--axis-pitch`, `--axis-height` | override the detected axis, e.g. `-ABS_Z` |
| `--gait-hz`, `--gait-duty` | gait scheduler settings; these also set the MPC horizon/rate |
| `--realtime` | target real-time factor (`0.5` = half speed) |
| `--plot` | plot GRF / torque / state and solve-time logs after the viewer closes |

#### Keyboard
With the viewer window focused:

| Key | Action |
| --- | --- |
| `W` / `S` | forward / backward velocity (±0.1 m/s per press, limit ±0.8) |
| `A` / `D` | left / right velocity (±0.1 m/s per press, limit ±0.4) |
| `Q` / `E` | yaw rate left / right (±0.4 rad/s per press, limit ±3.0) |
| `T` / `G` | vertical velocity up / down (±0.05 m/s per press, limit ±0.15) |
| `J` / `L` | roll rate left / right (±0.2 rad/s per press, limit ±1.0) |
| `I` / `K` | pitch rate nose up / down (±0.2 rad/s per press, limit ±1.0) |
| `R` / `F` | body height up / down (±0.01 m, range 0.20–0.34) |
| `H` | zero the roll/pitch rates and level the body out |
| `Space` | zero every rate command and level out (trot in place) |
| `P` | pause / resume physics |
| `Backspace` | reset the robot to its initial pose |
| `Esc` | quit |

#### Joystick
Requires `python-evdev` (`pip install evdev`) and read access to `/dev/input/event*` (typically the `input` group).

| Control | Action |
| --- | --- |
| Left stick Y / X | forward-backward / lateral velocity (full deflection = command limit) |
| Right stick X / Y | yaw rate / vertical velocity |
| D-pad X / Y | roll rate / pitch rate |
| Analog triggers (pads that have them) | absolute body height around 0.27 m |
| `BTN_SOUTH` (A) | reset the robot to its initial pose |
| `BTN_NORTH` (Y) | pause / resume physics |
| `BTN_EAST` (B) | zero every rate command and level out |

Axis ranges and axis roles are read from the device (`EVIOCGABS`) rather than assumed, because pads disagree on both. An XInput pad reports the right stick on `ABS_RX`/`ABS_RY` with analog triggers on `ABS_Z`/`ABS_RZ`; a DirectInput pad such as the Logitech Cordless RumblePad 2 reports the right stick on `ABS_Z`/`ABS_RZ` and has no analog triggers, and raw ranges run anywhere from `0..255` to `-32768..32767`. The per-axis hardware deadzone (`flat`) is honoured too.

Check what was detected, and drive the mapping without launching the sim:
```bash
python -m examples.ex05_teleop --list-joysticks    # devices, axis ranges, detected roles
python -m examples.ex05_teleop --joystick-monitor  # live commands as you move the sticks
```
Force a specific axis if the guess is wrong (a leading `-` inverts):
```bash
python -m examples.ex05_teleop --input joystick --axis-yaw -ABS_RZ --axis-height -ABS_HAT0Y
```

#### Attitude and vertical commands
Roll and pitch are commanded as **rates**, which `ComTraj.generate_traj` integrates into an attitude setpoint bounded by `ROLL_PITCH_REF_LIM` (0.30 rad). Releasing the stick therefore *holds* the current tilt; `H` / `Space` / `BTN_EAST` levels the body again. The bound exists because the centroidal dynamics are linearized about a level body and the Raibert foot planner assumes one — larger tilts leave the regime the model is valid in.

Vertical velocity integrates the body-height setpoint and is also passed to the MPC as a velocity feedforward, so the position and velocity references stay consistent. On a pad with analog triggers the absolute-height axis still works; it defers to the stick whenever a vertical velocity is commanded.

If attitude commands feel sluggish, the reason is in the cost matrix rather than the interface: `COST_MATRIX_Q` weights roll 10 / pitch 20 but all three angular rates only 1 ([centroidal_mpc.py:12](src/convex_mpc/centroidal_mpc.py#L12)). Raise the `ωx`/`ωy` entries to track commanded attitude rates more aggressively.

Whichever device is used, the input drives a setpoint that is slew limited before reaching the reference generator, so the MPC never sees a step command. If the machine cannot sustain real time, the sim runs as fast as it can instead of trying to catch up — use `--realtime` to deliberately slow it down.

### Plots
After running each example script, summary plots will be generated

The figures below are generated from running **`examples/ex00_demo.py`**:
#### MPC Runtime Performance
<p align="center"> <img src="media/mpc_timing_stats.png" width="700"><br/> <sub> <b>MPC iteration timing.</b> Average model update time ≈ 1.03 ms, average QP solve time ≈ 1.67 ms, total MPC cycle time ≈ 2.70 ms, running comfortably within a 48 Hz real-time budget (20.8 ms). </sub> </p>

#### MPC State, Force, and Torque Logs
<p align="center"> <img src="media/mpc_state_force_logs.png" width="900"><br/> <sub> <b>Centroidal MPC logs.</b> Optimized ground reaction forces for all four feet, joint torques, center-of-mass position and velocity, ZYX Euler angles, and body angular velocities during a command-scheduled locomotion sequence. </sub> </p>

## Updates
02/18/2026
- Implemented new method to discretize dynamics
- Iteration speed is 57.4% faster, or roughly 1.57x speedup
- Fixed quaternion order bug in go2_robot_data

12/24/2025
- Added URDF and MJCF model to the repo.
- Simplified installation steps — no longer need to download URDF models and the `unitree_mujoco` library.
- Restructured the repo into a proper Python package
- Added `pyproject.toml` so the project can be installed
- Added a Conda `environment.yml` to automate dependency setup
- Added `examples/` demos


12/21/2025
- Reduced the overall controller loop from 1000 Hz → 200 Hz in preparation for real-time deployment; no observed performance degradation.
- The MPC update rate remains ~30–50 Hz, depending on gait frequency.

11/28/2025:
- Significantly faster model update and solving time per MPC iteration. Better matrix construction, implemented warm start, reduced redundant matrix update.
- Updated solve time plot style
- Updated motion demo in testMPC.py

11/26/2025:
- The controller is capable of full 2D motion and yaw rotation.
- The QP solve time for each MPC iteration are currently not capable of real-time control yet. This will be address in future updates with restructuring of the QP and more efficient matrix update.
- To adjust the cost matrix, go to centroidal_mpc.py
- To adjust the gait frequency and duty cycle, go to test_MPC.py
- To adjust the friction coefficient, go to centroidal_mpc.py, remember to change MuJoCo setting too.
- To adjust swing leg trajectory height, go to gait.py
- To adjust gait(phase offset), go to gait.py
- To adjust the desired motion, go to Trajectory Reference Setting in test_MPC.py
- To run the simulation and see the plotted results, run test_MPC.py
