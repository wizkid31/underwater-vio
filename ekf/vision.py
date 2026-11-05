"""Classical two-view geometry between keyframes (every 5th image), for the visual-inertial EKF.

Uses the raw 640x512 fisheye images and the camera calibration file only (no COLMAP, no CNN).
For each pair (f, f+5): CLAHE, SIFT, ratio test, fisheye undistortion of the matched points,
essential matrix with RANSAC, recoverPose. Output per pair: relative rotation (camera a -> b),
unit direction of the camera's displacement in frame a, inlier count, median image motion.
One camera gives the direction of travel but not its length.

    python ekf/vision.py 1 2 3 4 5 6 7
Output: data/processed/harbor/ekf/vision_seqXX.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Harbor_sites_sequences"
OUT = ROOT / "data" / "processed" / "harbor" / "ekf"
CAM = yaml.safe_load(open(RAW / "harbor_calibration_files" / "harbor_imu_camera_calib.yaml"))["cam0"]
fx, fy, cx, cy = CAM["intrinsics"]
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
D = np.array(CAM["distortion_coeffs"]).reshape(4, 1)
MIN_INLIERS = 30
THRESH = 1.0 / fx        # RANSAC threshold: about 1 pixel, in normalised coordinates


def image(seq, f):
    p = RAW / "extracted" / f"seq{seq:02d}" / "raw_data" / f"harbor_images_sequence_{seq:02d}" / f"frame{f:06d}.png"
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None if im is None else cv2.createCLAHE(2.0, (8, 8)).apply(im)


def pair(args):
    seq, f = args
    row = dict(frame_a=f, frame_b=f + 5, ok=False, inliers=0)
    a, b = image(seq, f), image(seq, f + 5)
    if a is None or b is None:
        return row
    sift = cv2.SIFT_create(nfeatures=3000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return row
    m = [x for x, y in (p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < MIN_INLIERS:
        return row
    pa = np.float64([ka[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
    pb = np.float64([kb[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    na = cv2.fisheye.undistortPoints(pa, K, D).reshape(-1, 2)
    nb = cv2.fisheye.undistortPoints(pb, K, D).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(na, nb, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=THRESH)
    if E is None or E.shape != (3, 3):
        return row
    n, R, t, mask = cv2.recoverPose(E, na, nb, np.eye(3), mask=mask)
    inl = mask.ravel() > 0
    if n < MIN_INLIERS:
        return row
    flow = np.median(np.linalg.norm((nb - na)[inl], axis=1)) * fx
    # OpenCV: x_b = R x_a + t. Camera b's orientation in frame a is R^T; its position in a is -R^T t.
    d = (-R.T @ t).ravel()
    rv = Rot.from_matrix(R.T).as_rotvec()
    row.update(ok=True, inliers=int(n), flow_px=float(flow), rx=rv[0], ry=rv[1], rz=rv[2],
               dx=d[0] / np.linalg.norm(d), dy=d[1] / np.linalg.norm(d), dz=d[2] / np.linalg.norm(d))
    return row


def main(seqs):
    OUT.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        imgs = pd.read_csv(RAW / "extracted" / f"seq{seq:02d}" / "raw_data" / f"harbor_img_sequence_{seq:02d}.csv")
        frames = imgs.iloc[:, 1].str.extract(r"(\d+)")[0].astype(int).to_numpy()
        have = set(frames)
        jobs = [(seq, f) for f in frames if f % 5 == 0 and f + 5 in have]
        with Pool(8) as p:
            rows = p.map(pair, jobs, chunksize=8)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"vision_seq{seq:02d}.csv", index=False)
        print(f"seq{seq:02d}: {len(df)} pairs, estimated {df.ok.mean():.0%}, median inliers {df.inliers[df.ok].median():.0f}", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]])
