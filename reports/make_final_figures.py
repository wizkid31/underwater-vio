"""Figures for the final report: cross-validation per fold and the test trajectories."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from evaluate import _chain, _umeyama  # noqa: E402

S3 = ROOT / "data" / "processed" / "harbor" / "stage3"
FIG = Path(__file__).parent / "figures"
FOLDS = (1, 2, 4, 5, 7)
C_FLOW, C_CORR, C_REF, C_GT = "#2a6f97", "#9aa5b1", "#e09f3e", "#1b1f24"


def cv_figure():
    avg = json.load(open(S3 / "references" / "average_motion_metrics.json"))
    get = lambda name, f: json.load(open(S3 / "runs" / f"fold{f:02d}_{name}_s0" / "final_metrics.json"))[str(f)]["all"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    x = np.arange(len(FOLDS))
    for ax, key, sc, label in [(axes[0], "trans_err_mean_m", 100, "Translation error per step (cm)"),
                               (axes[1], "rot_err_mean_deg", 1, "Rotation error per step (deg)")]:
        for k, (vals, c, lab) in enumerate([([get("flow", f)[key] * sc for f in FOLDS], C_FLOW, "Displacement-field model"),
                                            ([get("baseline", f)[key] * sc for f in FOLDS], C_CORR, "Correlation model"),
                                            ([avg[str(f)]["all"][key] * sc for f in FOLDS], C_REF, "Average-motion reference")]):
            ax.bar(x + (k - 1) * 0.27, vals, 0.27, color=c, label=lab)
        ax.set_xticks(x, [f"seq{f:02d}" for f in FOLDS])
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "cv_final.png", dpi=180)


def trajectory_figure():
    targets = ["tx", "ty", "tz", "rx", "ry", "rz"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    dev_mean = None
    for ax, seq in zip(axes, (3, 6)):
        df = pd.read_csv(S3 / "runs" / "final_flow_s0" / f"final_predictions_seq{seq:02d}.csv").sort_values("frame_a")
        seg = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
        longest = np.bincount(seg).argmax()
        d = df[seg == longest]
        tp, rp = d[[f"pred_{k}" for k in targets[:3]]].to_numpy(), d[[f"pred_{k}" for k in targets[3:]]].to_numpy()
        tg, rg = d[[f"gt_{k}" for k in targets[:3]]].to_numpy(), d[[f"gt_{k}" for k in targets[3:]]].to_numpy()
        if dev_mean is None:
            ref = json.load(open(S3 / "runs" / "final_flow_s0" / "config.json"))
            # Average motion: the mean development step (destandardised target mean of the final run).
            dev_mean = np.array(ref["target_mean"])
        G = _chain(tg, rg)
        P = _chain(tp, rp)
        A = _chain(np.tile(dev_mean[:3], (len(d), 1)), np.tile(dev_mean[3:], (len(d), 1)))
        for traj, c, lab, ls in [(A, C_REF, "Average-motion reference", "-"), (P, C_FLOW, "Model (raw scale)", "-")]:
            _, R, t = _umeyama(traj, G, False)
            Q = traj @ R.T + t
            ax.plot(Q[:, 0], Q[:, 1], color=c, lw=1.4, ls=ls, label=lab)
        ax.plot(G[:, 0], G[:, 1], color=C_GT, lw=1.4, ls="--", label="Ground truth")
        ax.scatter(*G[0, :2], color=C_GT, s=20, zorder=5)
        ax.set_aspect("equal", "datalim")
        ax.set_title(f"seq{seq:02d}, longest segment ({len(d)} steps), top view", fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "test_trajectories.png", dpi=180)


if __name__ == "__main__":
    cv_figure()
    trajectory_figure()
    print("figures written")
