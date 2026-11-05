"""Path graphs for the visual-inertial EKF on seq03 and seq06 (run after evaluate_ekf.py --test).

All paths start at the same point and heading (first keyframe camera), with no alignment.
Columns: (1) top view: COLMAP vs CNN-LSTM vs EKF (images + IMU + pressure); (2) distance from
the true position over time; (3) z against time.
Output: reports/figures/ekf_vio_paths_test.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EKF = ROOT / "data" / "processed" / "harbor" / "ekf"
FIG = ROOT / "reports" / "figures"
GT_C, CNN_C, VI_C = "#1b1f24", "#2a6f97", "#7b2cbf"


def main():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.6), gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
    for r, seq in enumerate((3, 6)):
        a = np.load(EKF / f"paths_seq{seq:02d}_vio_speed.npz")
        G, C, V, t = a["gt"], a["cnn"], a["ekf"], a["t"]
        end = lambda P: np.linalg.norm(P[-1] - G[-1])

        ax = axes[r, 0]
        ax.plot(G[:, 0], G[:, 1], color=GT_C, ls="--", lw=1.7, label="COLMAP (ground truth)")
        ax.plot(C[:, 0], C[:, 1], color=CNN_C, lw=1.4, label=f"CNN-LSTM (end error {end(C):.1f} m)")
        ax.plot(V[:, 0], V[:, 1], color=VI_C, lw=1.8, label=f"EKF, images + IMU + pressure (end {end(V):.1f} m)")
        ax.scatter(0, 0, color="#2d6a4f", s=40, zorder=5, label="Start (shared)")
        pts = np.vstack([G[:, :2], C[:, :2], V[:, :2]])
        span = np.ptp(pts, axis=0).max() * 0.6 + 0.5
        ctr = (pts.max(0) + pts.min(0)) / 2
        ax.set_xlim(ctr[0] - span, ctr[0] + span); ax.set_ylim(ctr[1] - span, ctr[1] + span)
        ax.set_aspect("equal")
        ax.set_title(f"seq{seq:02d} (TEST) - path, top view", loc="left", fontsize=11, color="#c1121f")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")

        ax = axes[r, 1]
        for P, c, lab in [(C, CNN_C, "CNN-LSTM"), (V, VI_C, "EKF, images + IMU + pressure")]:
            ax.plot(t, np.linalg.norm(P - G, axis=1), color=c, lw=1.6, label=lab)
        ax.set_title(f"seq{seq:02d} - distance from the true position over time", loc="left", fontsize=11)
        ax.set_xlabel("time (s)"); ax.set_ylabel("position error (m)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")

        ax = axes[r, 2]
        ax.plot(t, G[:, 2], color=GT_C, ls="--", lw=1.6, label="COLMAP")
        ax.plot(t, C[:, 2], color=CNN_C, lw=1.4, label="CNN-LSTM")
        ax.plot(t, V[:, 2], color=VI_C, lw=1.6, label="EKF, images + IMU + pressure")
        ax.set_title(f"seq{seq:02d} - z against time (roughly depth)", loc="left", fontsize=11)
        ax.set_xlabel("time (s)"); ax.set_ylabel("z (m)")
        ax.legend(fontsize=8, frameon=False, loc="best")
        for ax in axes[r]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "ekf_vio_paths_test.png", dpi=130)
    print("written", FIG / "ekf_vio_paths_test.png")


def xyz_time():
    """x, y and z against time: COLMAP vs CNN-LSTM vs EKF (images + IMU + pressure)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4))
    for r, seq in enumerate((3, 6)):
        a = np.load(EKF / f"paths_seq{seq:02d}_vio_speed.npz")
        G, C, V, t = a["gt"], a["cnn"], a["ekf"], a["t"]
        for c, name in enumerate("xyz"):
            ax = axes[r, c]
            ax.plot(t, G[:, c], color=GT_C, ls="--", lw=1.5, label="COLMAP (ground truth)")
            ax.plot(t, C[:, c], color=CNN_C, lw=1.3, label="CNN-LSTM")
            ax.plot(t, V[:, c], color=VI_C, lw=1.6, label="EKF, images + IMU + pressure")
            ev, ec = abs(V[-1, c] - G[-1, c]), abs(C[-1, c] - G[-1, c])
            ax.set_title(f"seq{seq:02d} (TEST) - {name} vs time   (end error: EKF {ev:.2f} m, CNN {ec:.2f} m)",
                         fontsize=10, loc="left", color="#c1121f")
            ax.set_ylabel(f"{name} (m)")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 1:
                ax.set_xlabel("time (s)")
        if r == 0:
            axes[r, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "ekf_xyz_time_test.png", dpi=130)
    print("written", FIG / "ekf_xyz_time_test.png")


if __name__ == "__main__":
    main()
    xyz_time()
