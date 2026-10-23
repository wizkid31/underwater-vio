"""
Preprocess AQUALOC harbour sequences into compact training files.

Run from the project root (venv active):
    python src/preprocess.py                 # all 7 harbour sequences
    python src/preprocess.py --seqs 01 02    # only some

For each sequence it writes:
    data/processed/seqNN_frames.npy   uint8 (N_images, 128, 160)  all frames, grayscale, resized
    data/processed/seqNN.npz          training pairs + labels + ground truth
    results/preprocess/seqNN_label_check.png

Ground-truth convention (confirmed with the depth sensor, corr +0.99):
    each GT row = camera POSITION (x, y, z) in the world + orientation quaternion (qx, qy, qz, qw);
    z points DOWN (bigger z = deeper), units are metres.
"""
import argparse
import tarfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Harbor_sites_sequences"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "results" / "preprocess"

IMG_W, IMG_H = 160, 128   # 640x512 shrunk by 4 (same 5:4 shape)
STRIDE = 5                # pair frame i with frame i+5  (0.25 s at 20 fps)
IMU_LEN = 50              # IMU samples per pair (0.25 s at 200 Hz)
# From harbor_imu_camera_calib.yaml (Kalibr convention: t_imu = t_cam + shift)
TIMESHIFT_S = -0.0403806549886


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def ensure_extracted(seq):
    base = RAW / "extracted" / f"seq{seq}"
    raw = base / "raw_data"
    if raw.exists():
        return raw
    tgz = RAW / f"harbor_sequence_{seq}_raw_data.tar.gz"
    print(f"  unpacking {tgz.name} (a few minutes)...")
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(base, filter="data")
    return raw


def load_sequence(seq):
    raw = ensure_extracted(seq)

    imu = pd.read_csv(raw / f"harbor_imu_sequence_{seq}.csv")
    imu.columns = ["t_ns", "wx", "wy", "wz", "ax", "ay", "az"]

    img = pd.read_csv(raw / f"harbor_img_sequence_{seq}.csv")
    img.columns = ["t_ns", "frame"]
    img["frame"] = img["frame"].astype(str).str.strip()

    dep = pd.read_csv(raw / f"harbor_depth_sequence_{seq}.csv")
    dep.columns = ["t_ns", "depth"]
    n0 = len(dep)
    dep = dep[(dep.depth > 0) & (dep.depth < 100)]
    med = dep.depth.rolling(9, center=True, min_periods=1).median()
    dep = dep[(dep.depth - med).abs() < 0.3].reset_index(drop=True)
    n_bad_depth = n0 - len(dep)

    gt = pd.read_csv(
        RAW / "harbor_groundtruth_files" / f"new_harbor_colmap_traj_sequence_{seq}.txt",
        sep=r"\s+", header=None,
        names=["idx", "tx", "ty", "tz", "qx", "qy", "qz", "qw"],
    )
    gt["idx"] = gt["idx"].round().astype(int)
    gt = gt[gt.idx < len(img)].sort_values("idx").reset_index(drop=True)

    img_dir = raw / f"harbor_images_sequence_{seq}"
    return imu, img, dep, gt, img_dir, n_bad_depth


def load_frames(img_dir, names):
    arr = np.empty((len(names), IMG_H, IMG_W), np.uint8)
    for k, name in enumerate(tqdm(names, desc="  frames", leave=False)):
        im = cv2.imread(str(img_dir / name), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(img_dir / name)
        arr[k] = cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return arr


# ----------------------------------------------------------------------
# Ground truth for every frame (interpolated between the every-5th-frame poses)
# ----------------------------------------------------------------------
def interpolate_poses(gt):
    key = gt.idx.values
    frames = np.arange(key[0], key[-1] + 1)
    pos = np.stack([np.interp(frames, key, gt[c].values) for c in ["tx", "ty", "tz"]], axis=1)
    rot = Slerp(key, R.from_quat(gt[["qx", "qy", "qz", "qw"]].values))(frames)
    return frames, pos, rot


# ----------------------------------------------------------------------
# One sequence
# ----------------------------------------------------------------------
def process(seq):
    print(f"\n=== Sequence {seq} ===")
    imu, img, dep, gt, img_dir, n_bad_depth = load_sequence(seq)

    # Times in seconds relative to the first image (keeps float precision)
    t0 = int(img.t_ns.iloc[0])
    t_img = (img.t_ns.values.astype(np.int64) - t0) / 1e9
    t_imu = (imu.t_ns.values.astype(np.int64) - t0) / 1e9 - TIMESHIFT_S  # IMU time -> camera time
    t_dep = (dep.t_ns.values.astype(np.int64) - t0) / 1e9
    imu_v = imu[["wx", "wy", "wz", "ax", "ay", "az"]].values.astype(np.float64)

    # Frames
    frames_arr = load_frames(img_dir, img.frame.tolist())

    # Ground truth for every frame in the GT range
    gframes, pos, rot = interpolate_poses(gt)
    f0 = gframes[0]
    key = gt.idx.values
    key_set = set(key.tolist())

    # ---- Find gaps in the ground truth (COLMAP sometimes loses track) ----
    # A frame is VALID only if it is a GT pose or lies between two GT poses at most
    # STRIDE frames apart. Frames inside a longer gap are NOT interpolated into labels.
    steps = np.diff(key)
    seg_of_key = np.r_[0, np.cumsum(steps > STRIDE)]          # segment id per GT pose
    j = np.searchsorted(key, gframes, side="right") - 1        # GT pose at or before frame
    on_key = key[j] == gframes
    nxt = np.minimum(j + 1, len(key) - 1)
    inside_small = (key[nxt] - key[j]) <= STRIDE
    valid_frame = on_key | inside_small
    seg_frame = seg_of_key[j]
    gaps = steps[steps > STRIDE]
    print(f"  GT steps seen: {np.unique(steps)[:8]} | gaps: {len(gaps)} "
          f"(largest {gaps.max() if len(gaps) else 0} frames) | "
          f"segments: {seg_of_key[-1] + 1} | frames dropped (inside gaps): {(~valid_frame).sum()}")

    # Pairs (i, i+STRIDE): both frames valid and in the SAME segment
    a = np.arange(len(gframes) - STRIDE)
    b = a + STRIDE
    ok = valid_frame[a] & valid_frame[b] & (seg_frame[a] == seg_frame[b])
    a, b = a[ok], b[ok]
    i0, i1 = gframes[a], gframes[b]
    seg = seg_frame[a]

    r0, r1 = rot[a], rot[b]
    p0, p1 = pos[a], pos[b]

    # Labels in the robot's own frame at time i
    d_pos = r0.inv().apply(p1 - p0)              # metres, camera frame
    d_rot = (r0.inv() * r1).as_rotvec()          # radians, axis-angle
    target = np.hstack([d_pos, d_rot]).astype(np.float32)

    # IMU window per pair: resample to IMU_LEN points between the two frame times
    imu_win = np.empty((len(i0), IMU_LEN, 6), np.float32)
    for k, (fa, fb) in enumerate(zip(i0, i1)):
        tq = np.linspace(t_img[fa], t_img[fb], IMU_LEN)
        imu_win[k] = np.stack([np.interp(tq, t_imu, imu_v[:, c]) for c in range(6)], axis=1)

    depth0 = np.interp(t_img[i0], t_dep, dep.depth.values).astype(np.float32)
    depth1 = np.interp(t_img[i1], t_dep, dep.depth.values).astype(np.float32)
    dt = (t_img[i1] - t_img[i0]).astype(np.float32)
    is_key = np.array([(fa in key_set) and (fb in key_set) for fa, fb in zip(i0, i1)])

    # ---- Label self-check: inside each segment, chain labels every STRIDE frames ----
    pair_at = {int(f): k for k, f in enumerate(i0)}
    label_err = 0.0
    rec_all, true_all = [], []
    for s_id in np.unique(seg):
        start = int(i0[seg == s_id].min())
        p = pos[start - f0].copy(); r = rot[start - f0]
        f = start
        rec, true = [p.copy()], [pos[f - f0]]
        while f in pair_at and seg[pair_at[f]] == s_id:
            k = pair_at[f]
            p = p + r.apply(d_pos[k]); r = r * R.from_rotvec(d_rot[k])
            f = int(i1[k])
            rec.append(p.copy()); true.append(pos[f - f0])
        rec, true = np.array(rec), np.array(true)
        label_err = max(label_err, float(np.linalg.norm(rec - true, axis=1).max()))
        rec_all.append(rec); true_all.append(true)

    # ---- Save ----
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"seq{seq}_frames.npy", frames_arr)
    np.savez_compressed(
        OUT / f"seq{seq}.npz",
        i0=i0, i1=i1, is_key=is_key, seg=seg,
        imu=imu_win, depth0=depth0, ddepth=(depth1 - depth0), dt=dt,
        target=target,
        gt_frames=gframes, gt_pos=pos, gt_quat=rot.as_quat(),
        t_img=t_img,
    )

    # ---- Plot ----
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, (rec, true) in enumerate(zip(rec_all, true_all)):
        ax[0].plot(true[:, 0], true[:, 1], "k-", lw=3, alpha=0.3, label="ground truth" if n == 0 else None)
        ax[0].plot(rec[:, 0], rec[:, 1], "r--", lw=1, label="rebuilt from labels" if n == 0 else None)
    ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)"); ax[0].axis("equal")
    ax[0].set_title(f"seq {seq}: top view, {len(rec_all)} segment(s)  (max error {label_err:.2e} m)"); ax[0].legend()
    ax[1].plot(t_img[i0], np.linalg.norm(d_pos, axis=1) * 100, lw=0.6, label="move per pair (cm)")
    ax[1].plot(t_img[i0], np.degrees(np.linalg.norm(d_rot, axis=1)), lw=0.6, label="turn per pair (deg)")
    ax[1].set_xlabel("time (s)"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"seq{seq}_label_check.png", dpi=110)
    plt.close(fig)

    move_cm = np.linalg.norm(d_pos, axis=1) * 100
    turn_deg = np.degrees(np.linalg.norm(d_rot, axis=1))
    print(f"  images {len(img)} | GT poses {len(gt)} | pairs {len(i0)} (real-GT pairs {is_key.sum()})")
    print(f"  bad depth readings removed: {n_bad_depth}")
    print(f"  move per pair: mean {move_cm.mean():.1f} cm, max {move_cm.max():.1f} cm | "
          f"turn per pair: mean {turn_deg.mean():.2f} deg, max {turn_deg.max():.2f} deg")
    print(f"  LABEL CHECK max error: {label_err:.2e} m  (should be ~0)")

    return dict(seq=seq, images=len(img), pairs=len(i0), key_pairs=int(is_key.sum()),
                segments=int(len(rec_all)), gaps=int(len(gaps)),
                duration_s=round(float(t_img[-1]), 1),
                path_m=round(float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()), 1),
                label_err=float(label_err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=[f"{k:02d}" for k in range(1, 8)])
    seqs = [s.zfill(2) for s in ap.parse_args().seqs]

    rows = [process(s) for s in seqs]
    table = pd.DataFrame(rows)
    print("\n================ SUMMARY ================")
    print(table.to_string(index=False))
    print(f"\nTotal pairs: {table.pairs.sum()} | total real-GT pairs: {table.key_pairs.sum()}")
    table.to_csv(OUT / "summary.csv", index=False)
    print(f"Saved files in {OUT}")


if __name__ == "__main__":
    main()