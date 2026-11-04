"""Rule 3: verify the ground-truth pose convention against the images.

For well-textured keyframe pairs (a, a+20 frames, inside one segment) we estimate
the relative camera motion from the images alone (SIFT matches -> essential
matrix on fisheye-undistorted points) and compare it with the motion predicted by
each candidate reading of the pose files. The essential matrix fixes rotation and
the direction of travel, not scale.

OpenCV's recoverPose returns (R, t) with x_b = R x_a + t, i.e. T_{b<-a}.

Writes convention.json and convention_pairs.csv to the stage-1 output folder. It
never changes or inverts poses; it only reports which reading fits.
"""
import json

import cv2
import numpy as np
import pandas as pd

import harbor_io as io

PAIR_GAP = 20          # frames between the two images of a test pair
PAIRS_PER_SEQ = 40
MIN_INLIERS = 60
MIN_SHARPNESS = 30.0   # Laplacian variance, same threshold as the frame flags
# Acceptance: the winner must fit well and every other reading must fit clearly worse.
MAX_ROT_ERR_DEG = 1.5
MAX_DIR_ERR_DEG = 20.0
MIN_MARGIN = 2.0


def hypotheses(gt, calib):
    """Each returns T_{b<-a} for rows a, b of the literal per-row matrices."""
    T_ic = calib["T_imu_cam"]
    T_ci = calib["T_cam_imu"]

    def cam_to_world(T):
        return lambda a, b: io.invert(T[b]) @ T[a]

    def world_to_cam(T):
        return lambda a, b: T[b] @ io.invert(T[a])

    def imu_to_world(T):  # rows are T_w_imu; camera pose = T_w_imu @ T_imu_cam
        return lambda a, b: io.invert(T[b] @ T_ic) @ (T[a] @ T_ic)

    def world_to_imu(T):  # rows are T_imu_w; camera = T_cam_imu @ T_imu_w
        return lambda a, b: (T_ci @ T[b]) @ io.invert(T_ci @ T[a])

    last = io.poses_to_matrices(gt, scalar_last=True)
    first = io.poses_to_matrices(gt, scalar_last=False)
    return {
        "H1 camera-to-world, q=(x,y,z,w)": cam_to_world(last),
        "H2 world-to-camera, q=(x,y,z,w)": world_to_cam(last),
        "H3 camera-to-world, q=(w,x,y,z)": cam_to_world(first),
        "H4 world-to-camera, q=(w,x,y,z)": world_to_cam(first),
        "H5 IMU-to-world, q=(x,y,z,w)": imu_to_world(last),
        "H6 world-to-IMU, q=(x,y,z,w)": world_to_imu(last),
    }


def rot_err_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def dir_err_deg(t1, t2):
    c = t1 @ t2 / (np.linalg.norm(t1) * np.linalg.norm(t2) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def estimate_motion(img_a, img_b, calib, sift, clahe):
    ka, da = sift.detectAndCompute(clahe.apply(img_a), None)
    kb, db = sift.detectAndCompute(clahe.apply(img_b), None)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    pa = np.float64([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pb = np.float64([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    na = cv2.fisheye.undistortPoints(pa, calib["K"], calib["D"]).reshape(-1, 2)
    nb = cv2.fisheye.undistortPoints(pb, calib["K"], calib["D"]).reshape(-1, 2)
    thr = 1.0 / calib["K"][0, 0]  # about one pixel in normalised coordinates
    E, mask = cv2.findEssentialMat(na, nb, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC,
                                   prob=0.999, threshold=thr)
    if E is None or E.shape != (3, 3):
        return None
    n_in, R, t, _ = cv2.recoverPose(E, na, nb, focal=1.0, pp=(0.0, 0.0), mask=mask)
    if n_in < MIN_INLIERS:
        return None
    return R, t.ravel(), int(n_in)


def main():
    io.OUT.mkdir(parents=True, exist_ok=True)
    calib = io.load_calib()
    sift = cv2.SIFT_create(nfeatures=3000)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # for matching only
    rows = []
    for seq in io.SEQUENCES:
        gt = io.load_gt_raw(seq)
        idx = gt["frame_idx"].to_numpy().astype(int)
        seg = io.segments(idx)
        pos = {f: i for i, f in enumerate(idx)}
        starts = [i for i, f in enumerate(idx)
                  if f + PAIR_GAP in pos and seg[pos[f + PAIR_GAP]] == seg[i]]
        hyps = hypotheses(gt, calib)
        used = 0
        for i in np.linspace(0, len(starts) - 1, PAIRS_PER_SEQ * 3).astype(int):
            if used >= PAIRS_PER_SEQ:
                break
            a = starts[i]
            b = pos[idx[a] + PAIR_GAP]
            img_a = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(idx[a])), cv2.IMREAD_GRAYSCALE)
            img_b = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(idx[b])), cv2.IMREAD_GRAYSCALE)
            if min(cv2.Laplacian(img_a, cv2.CV_64F).var(), cv2.Laplacian(img_b, cv2.CV_64F).var()) < MIN_SHARPNESS:
                continue
            est = estimate_motion(img_a, img_b, calib, sift, clahe)
            if est is None:
                continue
            R_img, t_img, n_in = est
            row = dict(seq=seq, frame_a=int(idx[a]), frame_b=int(idx[b]), inliers=n_in,
                       img_rot_deg=rot_err_deg(np.eye(3), R_img))
            for name, f in hyps.items():
                T = f(a, b)
                key = name.split()[0]
                row[f"{key}_rot_err"] = rot_err_deg(R_img, T[:3, :3])
                row[f"{key}_dir_err"] = dir_err_deg(t_img, T[:3, 3])
                row[f"{key}_gt_trans"] = float(np.linalg.norm(T[:3, 3]))
            rows.append(row)
            used += 1
        print(f"seq{seq:02d}: {used} pairs", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(io.OUT / "convention_pairs.csv", index=False)
    names = list(hypotheses(io.load_gt_raw(1), calib))
    summary = {}
    for name in names:
        k = name.split()[0]
        summary[name] = dict(
            median_rot_err_deg=float(df[f"{k}_rot_err"].median()),
            median_dir_err_deg=float(df[f"{k}_dir_err"].median()),
            per_seq_median_rot_err_deg={int(s): float(g[f"{k}_rot_err"].median()) for s, g in df.groupby("seq")},
            per_seq_median_dir_err_deg={int(s): float(g[f"{k}_dir_err"].median()) for s, g in df.groupby("seq")},
        )
    score = {n: s["median_rot_err_deg"] / MAX_ROT_ERR_DEG + s["median_dir_err_deg"] / MAX_DIR_ERR_DEG
             for n, s in summary.items()}
    ranked = sorted(score, key=score.get)
    best, runner = ranked[0], ranked[1]
    b = summary[best]
    worst_seq_rot = max(b["per_seq_median_rot_err_deg"].values())
    worst_seq_dir = max(b["per_seq_median_dir_err_deg"].values())
    checks = {
        "best fits overall": b["median_rot_err_deg"] <= MAX_ROT_ERR_DEG and b["median_dir_err_deg"] <= MAX_DIR_ERR_DEG,
        "best fits in every sequence": worst_seq_rot <= MAX_ROT_ERR_DEG and worst_seq_dir <= MAX_DIR_ERR_DEG,
        f"runner-up at least {MIN_MARGIN}x worse": score[runner] >= MIN_MARGIN * score[best],
        "enough pairs in every sequence": bool((df.groupby("seq").size() >= 20).all()) and df.seq.nunique() == 7,
    }
    verified = all(checks.values())
    result = dict(verified=verified, adopted=best if verified else None, best=best, runner_up=runner,
                  checks=checks, thresholds=dict(max_rot_err_deg=MAX_ROT_ERR_DEG, max_dir_err_deg=MAX_DIR_ERR_DEG,
                                                 min_margin=MIN_MARGIN, pair_gap_frames=PAIR_GAP),
                  n_pairs=len(df), median_image_rotation_deg=float(df.img_rot_deg.median()),
                  hypotheses=summary)
    json.dump(result, open(io.OUT / "convention.json", "w"), indent=2)
    print(json.dumps({k: result[k] for k in ("verified", "best", "runner_up", "checks")}, indent=2))
    for n in ranked:
        print(f"{n:38s} rot {summary[n]['median_rot_err_deg']:7.2f} deg   dir {summary[n]['median_dir_err_deg']:7.2f} deg")


if __name__ == "__main__":
    main()
