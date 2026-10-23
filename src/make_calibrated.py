"""
Test-time sensor calibration for a new site - no ground truth, no retraining.

The IMU check showed two shifts between harbour and new site:
  * gyro bias      : ~1.5-3 deg/s constant offset on the new IMU (as big as the robot's real turning)
  * gravity / tilt : gravity seen ~30 deg differently (camera tilted differently)
A network trained only on harbour data has never seen either.

Fix tried here: shift each IMU channel's average over the sequence to the harbour training
average. This uses only the new sequence's own IMU readings (like the bias calibration a
real robot does at start-up), never its ground truth.

Writes, next to the originals (images are re-used, not copied):
    archNNgyro  - gyro offset removed only
    archNNacc   - accelerometer offset removed only
    archNNcal   - both
    harb04cal, harb07cal - same correction on the harbour test sequences (should change little)

    python src/make_calibrated.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TRAIN = ["01", "02", "03", "05", "06"]          # same training set as the final models


def link_frames(src_name, dst_name):
    dst = PROC / f"{dst_name}_frames.npy"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(f"{src_name}_frames.npy", dst)    # relative link in the same folder


def write(src_name, dst_name, imu):
    d = dict(np.load(PROC / f"{src_name}.npz"))
    d["imu"] = imu.astype(np.float32)
    np.savez(PROC / f"{dst_name}.npz", **d)
    link_frames(src_name, dst_name)


def main():
    ref = np.concatenate([np.load(PROC / f"seq{n}.npz")["imu"].reshape(-1, 6) for n in TRAIN]).mean(0)
    print("harbour training average  gyro (deg/s):", np.round(np.degrees(ref[:3]), 2),
          "| accel (m/s2):", np.round(ref[3:], 2))

    arch = list(pd.read_csv(PROC / "summary_arch.csv").seq)
    jobs = [(a, a) for a in arch] + [("seq04", "harb04"), ("seq07", "harb07")]
    for src, out in jobs:
        imu = np.load(PROC / f"{src}.npz")["imu"]
        off = imu.reshape(-1, 6).mean(0) - ref
        print(f"{src:>7s}: gyro offset {np.round(np.degrees(off[:3]), 2)} deg/s | "
              f"accel offset {np.round(off[3:], 2)} m/s2")
        variants = {"cal": off}
        if src.startswith("arch"):
            variants["gyro"] = np.r_[off[:3], 0, 0, 0]
            variants["acc"] = np.r_[0, 0, 0, off[3:]]
        for tag, o in variants.items():
            write(src, f"{out}{tag}", imu - o)
    print("\nWritten:", ", ".join(f"{a}gyro/{a}acc/{a}cal" for a in arch), "+ harb04cal, harb07cal")


if __name__ == "__main__":
    main()