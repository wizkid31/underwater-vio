"""
Why does the IMU-only network break on the new site?  Quick checks, no training.

    python src/check_imu_transfer.py

1. Units / gravity : accelerometer magnitude should be ~9.81 m/s^2 on both sites, and
                     the direction of gravity tells how the camera is tilted.
2. Gyro bias       : average gyro reading (should be close to 0 on both sites).
3. Gyro direction  : the gyro, integrated over one pair, should match the true rotation
                     of that pair. We find the 3-D rotation that best maps "integrated gyro"
                     to "true rotation" on each site. If our 178.6 deg IMU re-orientation is
                     correct, the two sites give the SAME rotation (difference ~0 deg).
                     Also prints, per axis, the correlation between gyro and truth on the
                     new site using the HARBOUR mapping: a negative number = that axis is flipped.
4. Depth change    : spread of the depth-change input on both sites.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
HARBOUR = ["01", "02", "03", "04", "05", "06", "07"]


def load(name):
    d = np.load(PROC / f"{name}.npz")
    return {k: d[k] for k in ("imu", "dt", "target", "ddepth")}


def gyro_int(s):
    """Integrated gyro over each pair (rad), in the (harbour) IMU frame."""
    return s["imu"][:, :, :3].mean(1) * s["dt"][:, None]


def describe(name, s, mapping=None):
    acc = s["imu"][:, :, 3:].reshape(-1, 3)
    gyr = s["imu"][:, :, :3].reshape(-1, 3)
    g = acc.mean(0)
    print(f"{name:>8s} | |acc| mean {np.linalg.norm(acc, axis=1).mean():6.2f} m/s2 | "
          f"gravity dir {np.round(g / np.linalg.norm(g), 2)} | "
          f"gyro bias {np.round(np.degrees(gyr.mean(0)), 2)} deg/s | "
          f"gyro std {np.round(np.degrees(gyr.std(0)), 1)} deg/s | "
          f"depth-change std {s['ddepth'].std() * 100:5.2f} cm")
    return g


def fit(s):
    G, Y = gyro_int(s), s["target"][:, 3:]
    rot, _ = R.align_vectors(Y, G)
    pred = rot.apply(G)
    r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    return rot, r2


def main():
    print("--- 1/2/4: sensor statistics ---")
    harb = {n: load(f"seq{n}") for n in HARBOUR if (PROC / f"seq{n}.npz").exists()}
    arch = {n: load(n) for n in ("arch03", "arch05", "arch06") if (PROC / f"{n}.npz").exists()}
    g_h = [describe(f"seq{n}", s) for n, s in harb.items()]
    g_a = [describe(n, s) for n, s in arch.items()]
    gh = np.mean(g_h, 0); ga = np.mean(g_a, 0)
    ang = np.degrees(np.arccos(np.clip(gh @ ga / np.linalg.norm(gh) / np.linalg.norm(ga), -1, 1)))
    print(f"\nGravity direction differs between sites by {ang:.1f} deg "
          f"(in the camera-aligned IMU frame; ~0 = camera tilted the same way)")

    print("\n--- 3: does the gyro point the right way on the new site? ---")
    pool = lambda d: {k: np.concatenate([s[k] for s in d.values()]) for k in ("imu", "dt", "target", "ddepth")}
    H, A = pool(harb), pool(arch)
    rot_h, r2_h = fit(H)
    rot_a, r2_a = fit(A)
    diff = np.degrees((rot_h.inv() * rot_a).magnitude())
    print(f"harbour : best gyro->truth rotation {np.round(rot_h.as_euler('xyz', degrees=True), 1)} deg, "
          f"fit R2 {r2_h:.2f}")
    print(f"new site: best gyro->truth rotation {np.round(rot_a.as_euler('xyz', degrees=True), 1)} deg, "
          f"fit R2 {r2_a:.2f}")
    print(f"DIFFERENCE between the two: {diff:.1f} deg   (~0-5 = IMU re-orientation is right)")

    for name, s in list(arch.items()):
        G = rot_h.apply(gyro_int(s)); Y = s["target"][:, 3:]
        corr = [np.corrcoef(G[:, i], Y[:, i])[0, 1] for i in range(3)]
        scale = [np.linalg.lstsq(G[:, i:i + 1], Y[:, i], rcond=None)[0][0] for i in range(3)]
        print(f"  {name}: per-axis correlation (x,y,z) {np.round(corr, 2)} | scale {np.round(scale, 2)} "
              f"(should be ~+1)")
    Ya = A["target"][:, 3:]
    r2_cross = 1 - ((Ya - rot_h.apply(gyro_int(A))) ** 2).sum() / ((Ya - Ya.mean(0)) ** 2).sum()
    print(f"  new site with HARBOUR mapping: R2 {r2_cross:.2f}  (close to {r2_a:.2f} = fine)")


if __name__ == "__main__":
    main()