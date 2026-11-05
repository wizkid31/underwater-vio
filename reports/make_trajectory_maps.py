"""Trajectory maps: ground truth vs model vs average-motion reference, every sequence.

Development sequences use the fold model that never saw them; seq03/seq06 use the final model.
Top view (x-y) and side view (x-z, depth) of each sequence's longest gap-free segment.
Start-anchored: every path is chained from the same first camera pose (same start point and
heading), with no alignment afterwards, so the plot shows drift as it would build up during
navigation. Titles give the end-point error and the RMSE under this anchoring; the report
tables keep the standard ATE (whole-path rigid alignment).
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


def paths(seq, run):
    df = pd.read_csv(S3 / "runs" / run / f"final_predictions_seq{seq:02d}.csv").sort_values("frame_a")
    seg = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
    d = df[seg == np.bincount(seg).argmax()]
    G = _chain(d[[f"gt_{k}" for k in T[:3]]].to_numpy(), d[[f"gt_{k}" for k in T[3:]]].to_numpy())
    # Same start pose as the ground truth; no alignment.
    P = _chain(d[[f"pred_{k}" for k in T[:3]]].to_numpy(), d[[f"pred_{k}" for k in T[3:]]].to_numpy())
    return {"Ground truth": G, "Model": P}, len(d)


def errors(P, G):
    """End-point error and RMSE (m) of a start-anchored path."""
    return float(np.linalg.norm(P[-1] - G[-1])), float(np.sqrt(((P - G) ** 2).sum(1).mean()))


def limits(ax, p, cols):
    """Square view around ground truth and model."""
    pts = np.vstack([p["Ground truth"][:, cols], p["Model"][:, cols]])
    span = np.ptp(pts, axis=0).max() * 0.6 + 0.5
    ctr = (pts.max(0) + pts.min(0)) / 2
    ax.set_xlim(ctr[0] - span, ctr[0] + span)
    ax.set_ylim(ctr[1] - span, ctr[1] + span)
    ax.set_aspect("equal")


STYLE = {"Ground truth": ("#1b1f24", "--"), "Model": ("#2a6f97", "-")}


def main():
    fig, axes = plt.subplots(len(RUNS), 2, figsize=(10, 4.0 * len(RUNS)), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for row, (seq, run) in enumerate(RUNS):
        p, n = paths(seq, run)
        G = p["Ground truth"]
        end, rmse = errors(p["Model"], G)
        kind = "TEST (final model)" if run.startswith("final") else "development (held-out fold)"
        for col, (i, j, lab) in enumerate([(0, 1, "y (m)"), (0, 2, "z (m)")]):
            ax = axes[row, col]
            for name, P in p.items():
                c, ls = STYLE[name]
                ax.plot(P[:, i], P[:, j], color=c, ls=ls, lw=1.4 if name != "Ground truth" else 1.6, label=name)
            ax.scatter(G[0, i], G[0, j], color="#2d6a4f", s=30, zorder=5, label="Start (shared)")
            limits(ax, p, [i, j])
            ax.set_xlabel("x (m)")
            ax.set_ylabel(lab)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title((f"seq{seq:02d} - {kind}, {n} steps, same start\n"
                          f"model end-point error {end:.2f} m, RMSE {rmse:.2f} m"
                          if col == 0 else "side view (x-z)"), fontsize=9.5, loc="left")
        if row == 0:
            axes[row, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "trajectory_maps_all.png", dpi=130)
    print("written", FIG / "trajectory_maps_all.png")


def deck_grid():
    """Top views only, all 7 sequences on one wide 2x4 grid (for the slide deck)."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
    for ax, (seq, run) in zip(axes.flat, RUNS):
        p, _ = paths(seq, run)
        G = p["Ground truth"]
        end, _ = errors(p["Model"], G)
        for name, P in p.items():
            c, ls = STYLE[name]
            ax.plot(P[:, 0], P[:, 1], color=c, ls=ls, lw=1.6, label=name)
        ax.scatter(G[0, 0], G[0, 1], color="#2d6a4f", s=40, zorder=5, label="Start (shared)")
        limits(ax, p, [0, 1])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        tag = "TEST" if run.startswith("final") else "dev"
        ax.set_title(f"seq{seq:02d} ({tag}) - end-point error {end:.2f} m", fontsize=12, loc="left",
                     color="#c1121f" if tag == "TEST" else "#12344d")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].axis("off")
    axes.flat[7].legend(h, l, loc="center", fontsize=13, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "trajectory_grid_deck.png", dpi=130)
    print("written", FIG / "trajectory_grid_deck.png")


if __name__ == "__main__":
    main()
    deck_grid()
