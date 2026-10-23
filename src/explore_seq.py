"""
Explore one AQUALOC harbour sequence: load all files, check timing,
and plot the ground-truth path.

Run from the project root (with the venv active):
    python src/explore_seq.py --seq 01

Outputs are saved in results/explore/seq<NN>/
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Harbor_sites_sequences"


# ----------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------
def load_sequence(seq: str):
    raw = DATA / "extracted" / f"seq{seq}" / "raw_data"

    imu = pd.read_csv(raw / f"harbor_imu_sequence_{seq}.csv")
    imu.columns = ["t_ns", "wx", "wy", "wz", "ax", "ay", "az"]

    img = pd.read_csv(raw / f"harbor_img_sequence_{seq}.csv")
    img.columns = ["t_ns", "frame"]
    img["frame"] = img["frame"].astype(str).str.strip()

    dep = pd.read_csv(raw / f"harbor_depth_sequence_{seq}.csv")
    dep.columns = ["t_ns", "depth"]
    
    n_before = len(dep)
    dep = dep[(dep.depth > 0) & (dep.depth < 100)]               # drop impossible values
    med = dep.depth.rolling(9, center=True, min_periods=1).median()
    dep = dep[(dep.depth - med).abs() < 0.3].reset_index(drop=True)  # drop sudden spikes
    print(f"  depth: removed {n_before - len(dep)} bad readings out of {n_before}")

    gt = pd.read_csv(
        DATA / "harbor_groundtruth_files" / f"new_harbor_colmap_traj_sequence_{seq}.txt",
        sep=r"\s+", header=None,
        names=["idx", "tx", "ty", "tz", "qx", "qy", "qz", "qw"],
    )
    gt["idx"] = gt["idx"].round().astype(int)

    img_dir = raw / f"harbor_images_sequence_{seq}"
    return imu, img, dep, gt, img_dir


def rate_info(t_ns):
    dt = np.diff(t_ns) / 1e9
    return 1.0 / np.median(dt), dt.max()


# ----------------------------------------------------------------------
# 2. Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="01", help="sequence number, e.g. 01")
    seq = ap.parse_args().seq.zfill(2)

    out = ROOT / "results" / "explore" / f"seq{seq}"
    out.mkdir(parents=True, exist_ok=True)

    imu, img, dep, gt, img_dir = load_sequence(seq)
    t0 = img["t_ns"].iloc[0]

    print(f"\n========== SEQUENCE {seq} ==========")

    # --- Sizes and rates -------------------------------------------------
    print("\n[1] Sizes and sampling rates")
    for name, df in [("IMU", imu), ("Images", img), ("Depth", dep)]:
        hz, gap = rate_info(df["t_ns"].values)
        start = (df["t_ns"].iloc[0] - t0) / 1e9
        end = (df["t_ns"].iloc[-1] - t0) / 1e9
        print(f"  {name:7s}: {len(df):6d} rows | ~{hz:6.1f} Hz | largest gap {gap:.3f} s "
              f"| time {start:7.2f} s -> {end:7.2f} s (relative to first image)")
    n_png = len(list(img_dir.glob("*.png")))
    print(f"  PNG files on disk: {n_png} (image CSV lists {len(img)})")

    # --- Ground truth -----------------------------------------------------
    print("\n[2] Ground truth")
    print(f"  rows: {len(gt)} | frame index from {gt.idx.min()} to {gt.idx.max()}")
    steps = np.diff(gt["idx"].values)
    print(f"  frame index step: unique values {np.unique(steps)[:10]}")
    if gt.idx.max() >= len(img):
        print("  WARNING: ground-truth frame index goes beyond the image list!")
    gt = gt[gt.idx < len(img)].reset_index(drop=True)
    gt["t_ns"] = img["t_ns"].values[gt["idx"].values]
    gt_t = (gt["t_ns"].values - t0) / 1e9

    q = gt[["qx", "qy", "qz", "qw"]].values
    qn = np.linalg.norm(q, axis=1)
    print(f"  quaternion norm: min {qn.min():.4f}, max {qn.max():.4f} (should be ~1)")

    # Two possible meanings of (t, q):
    #   A: t is the camera POSITION in the world, q its orientation
    #   B: (q, t) maps world -> camera (COLMAP native); camera position = -R^T t
    tvec = gt[["tx", "ty", "tz"]].values
    rot = R.from_quat(q)  # scipy expects x, y, z, w
    pos_A = tvec
    pos_B = -rot.inv().apply(tvec)

    depth_at_gt = np.interp(gt["t_ns"].values, dep["t_ns"].values, dep["depth"].values)

    print("\n[3] Which pose meaning is right? Correlation of each axis with the depth sensor")
    best = {}
    for name, pos in [("A (t = position)", pos_A), ("B (position = -R^T t)", pos_B)]:
        corr = [np.corrcoef(pos[:, k], depth_at_gt)[0, 1] for k in range(3)]
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        print(f"  {name}: corr x={corr[0]:+.3f}, y={corr[1]:+.3f}, z={corr[2]:+.3f} | "
              f"path length {step.sum():.2f} | median step {np.median(step):.4f}")
        best[name] = (int(np.argmax(np.abs(corr))), corr)
    print("  -> The meaning with an axis near +1 or -1 is the right one.")

    # Rotation between consecutive ground-truth poses (both meanings give the same angle)
    rel = rot[:-1].inv() * rot[1:]
    ang = np.degrees(rel.magnitude())
    print(f"\n[4] Rotation between consecutive GT poses (0.25 s apart): "
          f"median {np.median(ang):.2f} deg, max {ang.max():.2f} deg")

    print("\n[5] Depth sensor: "
          f"min {dep.depth.min():.2f} m, max {dep.depth.max():.2f} m")
    print("[6] IMU accel magnitude (should be ~9.8 when still): "
          f"median {np.median(np.linalg.norm(imu[['ax','ay','az']].values, axis=1)):.2f} m/s^2")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    # Path, both meanings, three views
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, (name, pos) in enumerate([("A: t = position", pos_A),
                                       ("B: position = -R^T t", pos_B)]):
        for col, (i, j, lab) in enumerate([(0, 1, "x-y"), (0, 2, "x-z"), (1, 2, "y-z")]):
            ax = axes[row, col]
            sc = ax.scatter(pos[:, i], pos[:, j], c=gt_t, s=4, cmap="viridis")
            ax.plot(pos[0, i], pos[0, j], "go", label="start")
            ax.plot(pos[-1, i], pos[-1, j], "rs", label="end")
            ax.set_title(f"{name}  [{lab}]")
            ax.set_xlabel("xyz"[i]); ax.set_ylabel("xyz"[j])
            ax.axis("equal"); ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.colorbar(sc, ax=axes, label="time (s)", shrink=0.6)
    fig.savefig(out / "path_A_vs_B.png", dpi=120)
    plt.close(fig)

    # Depth check
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot((dep.t_ns - t0) / 1e9, dep.depth, "k")
    axes[0].set_ylabel("depth sensor (m)"); axes[0].invert_yaxis(); axes[0].grid(alpha=0.3)
    for ax, (name, pos) in zip(axes[1:], [("A (t = position)", pos_A),
                                          ("B (position = -R^T t)", pos_B)]):
        k, corr = best[name]
        ax.plot(gt_t, pos[:, k])
        ax.set_ylabel(f"{name}\naxis {'xyz'[k]}  (corr {corr[k]:+.2f})")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time (s)")
    fig.savefig(out / "depth_check.png", dpi=120)
    plt.close(fig)

    # IMU
    t_imu = (imu.t_ns - t0) / 1e9
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for c in ["wx", "wy", "wz"]:
        axes[0].plot(t_imu, imu[c], lw=0.5, label=c)
    axes[0].set_ylabel("gyro (rad/s)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    for c in ["ax", "ay", "az"]:
        axes[1].plot(t_imu, imu[c], lw=0.5, label=c)
    axes[1].set_ylabel("accel (m/s^2)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[1].set_xlabel("time (s)")
    fig.savefig(out / "imu.png", dpi=120)
    plt.close(fig)

    # Sample frames
    picks = [0, len(img) // 3, 2 * len(img) // 3, len(img) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, k in zip(axes, picks):
        im = cv2.imread(str(img_dir / img.frame.iloc[k]), cv2.IMREAD_GRAYSCALE)
        if im is None:
            ax.set_title(f"could not read {img.frame.iloc[k]}")
            continue
        ax.imshow(im, cmap="gray")
        ax.set_title(f"{img.frame.iloc[k]}  {im.shape[1]}x{im.shape[0]}")
        ax.axis("off")
    fig.savefig(out / "sample_frames.png", dpi=100)
    plt.close(fig)

    print(f"\nFigures saved in: {out}")
    for f in sorted(out.glob("*.png")):
        print("  ", f.name)


if __name__ == "__main__":
    main()