"""Position vs time (x, y, z) for ground truth and the model's predicted trajectory.

Same paths as make_trajectory_maps.py: longest gap-free segment, start-anchored (both chained
from the same first camera pose, no alignment). Axes are those of the first camera in the
segment; the camera looks down, so z is roughly the depth direction (not confirmed, not
compared with pressure). Time is from the frame numbers (20 frames per second).
Outputs: figures/xyz_time_all.png (7 sequences), figures/xyz_time_test.png (seq03, seq06).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from evaluate import _chain  # noqa: E402

S3 = ROOT / "data" / "processed" / "harbor" / "stage3"
FIG = Path(__file__).parent / "figures"
T = ["tx", "ty", "tz", "rx", "ry", "rz"]
RUNS = [(1, "fold01_flow_s0"), (2, "fold02_flow_s0"), (4, "fold04_flow_s0"), (5, "fold05_flow_s0"),
        (7, "fold07_flow_s0"), (3, "final_flow_s0"), (6, "final_flow_s0")]
FPS = 20.0


def series(seq, run):
    df = pd.read_csv(S3 / "runs" / run / f"final_predictions_seq{seq:02d}.csv").sort_values("frame_a")
    seg = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
    d = df[seg == np.bincount(seg).argmax()]
    frames = np.append(d.frame_a.to_numpy(), d.frame_b.to_numpy()[-1])
    t = (frames - frames[0]) / FPS
    G = _chain(d[[f"gt_{k}" for k in T[:3]]].to_numpy(), d[[f"gt_{k}" for k in T[3:]]].to_numpy())
    P = _chain(d[[f"pred_{k}" for k in T[:3]]].to_numpy(), d[[f"pred_{k}" for k in T[3:]]].to_numpy())
    return t, G, P


def figure(runs, out, row_h):
    fig, axes = plt.subplots(len(runs), 3, figsize=(15, row_h * len(runs)), squeeze=False)
    for r, (seq, run) in enumerate(runs):
        t, G, P = series(seq, run)
        tag = "TEST" if run.startswith("final") else "dev"
        for c, name in enumerate("xyz"):
            ax = axes[r, c]
            ax.plot(t, G[:, c], color="#1b1f24", ls="--", lw=1.5, label="Ground truth")
            ax.plot(t, P[:, c], color="#2a6f97", lw=1.5, label="Model")
            err = abs(P[-1, c] - G[-1, c])
            ax.set_title(f"seq{seq:02d} ({tag}) - {name} vs time   (end error {err:.2f} m)", fontsize=10.5, loc="left",
                         color="#c1121f" if tag == "TEST" else "#12344d")
            ax.set_ylabel(f"{name} (m)")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if r == len(runs) - 1:
                ax.set_xlabel("time (s)")
        if r == 0:
            axes[r, 0].legend(fontsize=9, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=130)
    print("written", FIG / out)


if __name__ == "__main__":
    figure(RUNS, "xyz_time_all.png", 2.6)
    figure([r for r in RUNS if r[1].startswith("final")], "xyz_time_test.png", 3.2)
