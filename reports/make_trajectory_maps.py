"""Trajectory maps: ground truth vs model vs average-motion reference, every sequence.

Development sequences use the fold model that never saw them; seq03/seq06 use the final model.
Top view (x-y) and side view (x-z, depth) of each sequence's longest gap-free segment.
Paths are rotated and shifted to best fit the ground truth (not scaled), the same alignment
as the raw trajectory error.
"""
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
T = ["tx", "ty", "tz", "rx", "ry", "rz"]
RUNS = [(1, "fold01_flow_s0"), (2, "fold02_flow_s0"), (4, "fold04_flow_s0"), (5, "fold05_flow_s0"),
        (7, "fold07_flow_s0"), (3, "final_flow_s0"), (6, "final_flow_s0")]


def paths(seq, run):
    df = pd.read_csv(S3 / "runs" / run / f"final_predictions_seq{seq:02d}.csv").sort_values("frame_a")
    seg = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
    d = df[seg == np.bincount(seg).argmax()]
    mean = np.array(json.load(open(S3 / "runs" / run / "config.json"))["target_mean"])
    G = _chain(d[[f"gt_{k}" for k in T[:3]]].to_numpy(), d[[f"gt_{k}" for k in T[3:]]].to_numpy())
    out = {"Ground truth": G}
    for name, tp, rp in [("Model", d[[f"pred_{k}" for k in T[:3]]].to_numpy(), d[[f"pred_{k}" for k in T[3:]]].to_numpy()),
                         ("Average-motion reference", np.tile(mean[:3], (len(d), 1)), np.tile(mean[3:], (len(d), 1)))]:
        P = _chain(tp, rp)
        _, R, t = _umeyama(P, G, False)
        out[name] = P @ R.T + t
    return out, len(d)


STYLE = {"Ground truth": ("#1b1f24", "--"), "Model": ("#2a6f97", "-"), "Average-motion reference": ("#e09f3e", "-")}


def main():
    fig, axes = plt.subplots(len(RUNS), 2, figsize=(10, 4.0 * len(RUNS)), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for row, (seq, run) in enumerate(RUNS):
        p, n = paths(seq, run)
        G = p["Ground truth"]
        rmse = np.sqrt(((p["Model"] - G) ** 2).sum(1).mean())
        rmse_ref = np.sqrt(((p["Average-motion reference"] - G) ** 2).sum(1).mean())
        kind = "TEST (final model)" if run.startswith("final") else "development (held-out fold)"
        for col, (i, j, lab) in enumerate([(0, 1, "y (m)"), (0, 2, "z (m)")]):
            ax = axes[row, col]
            for name, P in p.items():
                c, ls = STYLE[name]
                ax.plot(P[:, i], P[:, j], color=c, ls=ls, lw=1.4 if name != "Ground truth" else 1.6, label=name)
            ax.scatter(G[0, i], G[0, j], color="#2d6a4f", s=30, zorder=5, label="Start")
            span = np.ptp(G[:, [i, j]], axis=0).max() * 0.75 + 0.5
            ctr = G[:, [i, j]].mean(0)
            ax.set_xlim(ctr[0] - span, ctr[0] + span)
            ax.set_ylim(ctr[1] - span, ctr[1] + span)
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel(lab)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title((f"seq{seq:02d} - {kind}\n{n} steps, trajectory error: model {rmse:.2f} m, reference {rmse_ref:.2f} m"
                          if col == 0 else "side view (x-z)"), fontsize=9.5, loc="left")
        if row == 0:
            axes[row, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "trajectory_maps_all.png", dpi=130)
    print("written", FIG / "trajectory_maps_all.png")


if __name__ == "__main__":
    main()
