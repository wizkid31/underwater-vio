"""Read-only loaders and pose helpers for the AQUALOC Harbor sequences.

Nothing in this module writes to data/raw.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Harbor_sites_sequences"
OUT = ROOT / "data" / "processed" / "harbor" / "stage1"
SEQUENCES = range(1, 8)
KEYFRAME_STRIDE = 5
GT_COLUMNS = ["frame_idx", "tx", "ty", "tz", "qx", "qy", "qz", "qw"]


def gt_path(seq, old=False):
    prefix = "" if old else "new_"
    return RAW / "harbor_groundtruth_files" / f"{prefix}harbor_colmap_traj_sequence_{seq:02d}.txt"


def raw_dir(seq):
    return RAW / "extracted" / f"seq{seq:02d}" / "raw_data"


def img_csv_path(seq):
    return raw_dir(seq) / f"harbor_img_sequence_{seq:02d}.csv"


def img_dir(seq):
    return raw_dir(seq) / f"harbor_images_sequence_{seq:02d}"


def depth_csv_path(seq):
    return raw_dir(seq) / f"harbor_depth_sequence_{seq:02d}.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_gt_raw(seq, old=False):
    """Rules 1-2: load ground truth with the fixed schema, values untouched."""
    return pd.read_csv(gt_path(seq, old), sep=r"\s+", header=None, names=GT_COLUMNS,
                       dtype=float, comment=None)


def load_img_index(seq):
    """Rules 10-11: tidy column names, keep timestamps as int64 ns."""
    df = pd.read_csv(img_csv_path(seq), dtype={0: np.int64, 1: str})
    df.columns = ["timestamp_ns", "frame_id"]
    df["frame_id"] = df["frame_id"].str.strip()
    df["t_sec"] = (df["timestamp_ns"] - df["timestamp_ns"].iloc[0]).astype(np.float64) / 1e9
    return df


def load_depth(seq):
    df = pd.read_csv(depth_csv_path(seq), dtype={0: np.int64, 1: float})
    df.columns = ["timestamp_ns", "depth_m"]
    return df


def load_calib():
    d = RAW / "harbor_calibration_files"
    cam = yaml.safe_load(open(d / "harbor_camera_calib.yaml"))["cam0"]
    imu_cam = yaml.safe_load(open(d / "harbor_imu_camera_calib.yaml"))["cam0"]
    fx, fy, cx, cy = cam["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    D = np.array(cam["distortion_coeffs"], dtype=float)
    return dict(K=K, D=D, model=cam["distortion_model"], resolution=tuple(cam["resolution"]),
                T_cam_imu=np.array(imu_cam["T_cam_imu"], dtype=float),
                T_imu_cam=np.array(imu_cam["T_imu_cam"], dtype=float))


def frame_id_for(idx):
    return f"frame{int(idx):06d}.png"


def poses_to_matrices(gt, scalar_last=True):
    """Return Nx4x4 matrices built literally from each row (no inversion)."""
    q = gt[["qx", "qy", "qz", "qw"]].to_numpy()
    if not scalar_last:  # reinterpret the four columns as w, x, y, z
        q = q[:, [1, 2, 3, 0]]
    T = np.tile(np.eye(4), (len(gt), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(q).as_matrix()
    T[:, :3, 3] = gt[["tx", "ty", "tz"]].to_numpy()
    return T


def invert(T):
    Ti = np.tile(np.eye(4), T.shape[:-2] + (1, 1))
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -(Rt @ T[..., :3, 3:4])[..., 0]
    return Ti


def segments(frame_idx):
    """Rule 6: split wherever the index step is not exactly KEYFRAME_STRIDE.

    Returns a segment id per row.
    """
    seg = np.zeros(len(frame_idx), dtype=int)
    seg[1:] = np.cumsum(np.diff(frame_idx) != KEYFRAME_STRIDE)
    return seg
