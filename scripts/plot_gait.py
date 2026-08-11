"""Plot the swing trajectory and contact schedule from the live gait config."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from convex_mpc.gait import Gait, PHASE_OFFSET
from go2_ros2 import config
from go2_ros2.robot import LEGS

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdcd8"
PAIR_A, PAIR_B = "#2a78d6", "#eb6834"      # the two diagonals of a trot

cfg = config.load()
g = Gait(cfg.gait.frequency_hz, cfg.gait.duty,
         step_lead=cfg.gait.step_lead, swing_height=cfg.gait.swing_height)
stride = cfg.gait.schedule.stride
T = g.swing_time

# One swing: liftoff behind the hip, touchdown a stride ahead.
traj = g.make_swing_trajectory([0.0, 0.0, 0.0], [stride, 0.0, 0.0], T, g.swing_height)
t = np.linspace(0.0, T, 400)
p, v, a = (np.array(x) for x in zip(*(traj(ti) for ti in t)))

fig, ax = plt.subplots(2, 2, figsize=(11, 7), facecolor=SURFACE)
fig.suptitle(
    f"Swing trajectory and contact schedule  —  {g.gait_hz:g} Hz, duty {g.gait_duty:g}, "
    f"stride {stride:g} m, apex {g.swing_height:g} m",
    color=INK, fontsize=12, y=0.97)

for a_ in ax.flat:
    a_.set_facecolor(SURFACE)
    a_.grid(True, color=GRID, lw=0.8)
    a_.set_axisbelow(True)
    for side in ("top", "right"):
        a_.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a_.spines[side].set_color(GRID)
    a_.tick_params(colors=MUTED, labelsize=9)

# --- foot path, sagittal view
s = ax[0, 0]
s.axhline(0.0, color=MUTED, lw=1.2, ls="--")
s.plot(p[:, 0], p[:, 2], color=PAIR_A, lw=2)
apex = int(np.argmax(p[:, 2]))
for i, label, dy in ((0, "liftoff", 8), (apex, "apex", 10), (-1, "touchdown", 8)):
    s.plot(p[i, 0], p[i, 2], "o", ms=8, color=PAIR_A,
           mec=SURFACE, mew=2, zorder=3)
    s.annotate(label, (p[i, 0], p[i, 2]), textcoords="offset points",
               xytext=(0, dy), ha="center", color=MUTED, fontsize=9)
s.set_title("foot path (side view)", color=INK, fontsize=10, loc="left")
s.set_xlabel("forward travel  [m]", color=MUTED, fontsize=9)
s.set_ylabel("height  [m]", color=MUTED, fontsize=9)
s.set_aspect("equal", adjustable="datalim")

# --- height and speed against swing time, one series each (no dual axis)
for a_, y, title, unit in ((ax[0, 1], p[:, 2], "height", "m"),
                           (ax[1, 0], np.linalg.norm(v, axis=1), "foot speed", "m/s")):
    a_.plot(t * 1e3, y, color=PAIR_A, lw=2)
    a_.set_title(f"{title} over the swing", color=INK, fontsize=10, loc="left")
    a_.set_xlabel(f"time since liftoff  [ms]   (swing = {T*1e3:.0f} ms)",
                  color=MUTED, fontsize=9)
    a_.set_ylabel(f"{title}  [{unit}]", color=MUTED, fontsize=9)
    a_.annotate(f"peak {y.max():.2f} {unit}", (t[np.argmax(y)] * 1e3, y.max()),
                textcoords="offset points", xytext=(6, -4), color=MUTED, fontsize=9)

# --- contact schedule over two cycles
c = ax[1, 1]
cycles, n = 2, 600
tt = np.linspace(0.0, cycles * g.gait_period, n)
table = np.array([g.compute_contact_table(ti, 0, 1).reshape(4) for ti in tt]).T
for row, leg in enumerate(LEGS):
    colour = PAIR_A if PHASE_OFFSET[row] == PHASE_OFFSET[0] else PAIR_B
    on = table[row] > 0
    c.fill_between(tt * 1e3, 3 - row - 0.34, 3 - row + 0.34, where=on,
                   color=colour, lw=0, step="mid")
c.set_yticks(range(4))
c.set_yticklabels(list(reversed(LEGS)), color=MUTED)
c.set_xlabel("time  [ms]", color=MUTED, fontsize=9)
c.set_title("contact schedule  (filled = stance)", color=INK, fontsize=10, loc="left")
c.set_ylim(-0.6, 3.6)
c.grid(axis="y", visible=False)

fig.tight_layout(rect=(0, 0, 1, 0.94))
out = str(Path(__file__).resolve().parents[1] / "gait.png")
fig.savefig(out, dpi=140, facecolor=SURFACE)
print(f"swing {T*1e3:.0f} ms, stance {g.stance_time*1e3:.0f} ms, period {g.gait_period*1e3:.0f} ms")
print(f"peak foot speed {np.linalg.norm(v, axis=1).max():.2f} m/s, "
      f"peak accel {np.linalg.norm(a, axis=1).max():.0f} m/s^2")
print(out)
