"""Plot commanded vs measured foot motion from a run's foot log.

    python scripts/plot_foot_tracking.py foot.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdcd8"
DESIRED, ACTUAL = "#2a78d6", "#eb6834"
LEGS = ("FL", "FR", "RL", "RR")

path = Path(sys.argv[1] if len(sys.argv) > 1 else "foot.csv")
d = np.genfromtxt(path, delimiter=",", names=True)
t = d["t"]
window = t >= t[-1] - 2.0                       # last 2 s of gait time

fig, axes = plt.subplots(2, 4, figsize=(16, 7), facecolor=SURFACE)
fig.suptitle(f"Foot tracking — commanded vs measured, body frame  ({path.name})",
             color=INK, fontsize=12, y=0.97)
for a in axes.flat:
    a.set_facecolor(SURFACE)
    a.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a.spines[side].set_color(GRID)
    a.tick_params(colors=MUTED, labelsize=9)

err_summary = []
for col, leg in enumerate(LEGS):
    dx, dz = d[f"{leg}_dx"][window], d[f"{leg}_dz"][window]
    ax_, az = d[f"{leg}_ax"][window], d[f"{leg}_az"][window]
    swing = d[f"{leg}_contact"][window] < 0.5

    # path in the sagittal plane
    p = axes[0, col]
    p.plot(dx, dz, ".", ms=2, color=DESIRED, label="commanded")
    p.plot(ax_, az, ".", ms=2, color=ACTUAL, label="measured")
    p.set_title(leg, color=INK, fontsize=10, loc="left")
    p.set_xlabel("fore-aft from base [m]", color=MUTED, fontsize=9)
    if col == 0:
        p.set_ylabel("height from base [m]", color=MUTED, fontsize=9)
        p.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=MUTED,
                 markerscale=4)
    p.set_aspect("equal", adjustable="datalim")

    # tracking error over time, swing shaded
    e = np.linalg.norm(np.column_stack([ax_ - dx, az - dz]), axis=1)
    q = axes[1, col]
    q.fill_between(t[window], 0, e.max() * 1.05, where=swing,
                   color=GRID, lw=0, step="mid")
    q.plot(t[window], e * 1e3, color=ACTUAL, lw=1.6)
    q.set_xlabel("gait time [s]   (shaded = swing)", color=MUTED, fontsize=9)
    if col == 0:
        q.set_ylabel("tracking error [mm]", color=MUTED, fontsize=9)
    sw = e[swing] if swing.any() else e
    q.set_title(f"swing err mean {sw.mean()*1e3:.0f} mm, max {sw.max()*1e3:.0f} mm",
                color=INK, fontsize=9, loc="left")
    err_summary.append((leg, sw.mean() * 1e3, sw.max() * 1e3))

fig.tight_layout(rect=(0, 0, 1, 0.94))
out = Path(__file__).resolve().parents[1] / "foot_tracking.png"
fig.savefig(out, dpi=130, facecolor=SURFACE)
for leg, m, x in err_summary:
    print(f"  {leg}: swing tracking error mean {m:5.1f} mm  max {x:5.1f} mm")
print(out)
