"""Record what each foot was told to do against what it actually did.

Body velocity only shows the aggregate result. To see whether a leg tracks its
swing trajectory you have to compare the commanded foot position with the
measured one, per leg, per tick -- which is exactly what LegController already
returns and the controller was throwing away.

Positions are stored in the body frame with yaw removed, so a foot's path is
directly comparable cycle to cycle regardless of where the robot has walked to.
"""
import numpy as np

from .robot import LEGS

COLUMNS = ["t"] + [f"{leg}_{f}" for leg in LEGS
                   for f in ("contact", "dx", "dy", "dz", "ax", "ay", "az")]


class FootLog:
    def __init__(self, path):
        self._fh = open(path, "w", buffering=1)
        self._fh.write(",".join(COLUMNS) + "\n")
        self._row = []

    def add(self, t, model, outputs, contact):
        """outputs: {leg: LegOutput}; contact: (4,) stance mask."""
        R = np.asarray(model.R_z)                       # world <- yaw
        base = np.asarray(model.current_config.base_pos).reshape(3)
        row = [t]
        for i, leg in enumerate(LEGS):
            out = outputs[leg]
            des = R.T @ (np.asarray(out.pos_des).reshape(3) - base)
            act = R.T @ (np.asarray(out.pos_now).reshape(3) - base)
            row += [float(contact[i]), *des, *act]
        self._row.append(row)

    def flush(self):
        if not self._row:
            return
        rows, self._row = self._row, []
        self._fh.write("".join(",".join(f"{v:.5g}" for v in r) + "\n" for r in rows))

    def close(self):
        self.flush()
        self._fh.close()
