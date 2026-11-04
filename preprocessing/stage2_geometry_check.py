"""Stage 2: check the lens correction on development sequences only.

1. Straightness: the calibration board's edges are straight in the world. For each
   detection, fit a line to each side and measure the RMS distance of the edge
   points from it, in the raw image and in the corrected full-resolution image.
2. Intrinsics round trip: board corners detected in the raw image, mapped through the
   calibration into the stored 320x256 image using K_out, must land on the corners
   detected directly in the stored image.
3. Two-view geometry on the stored images: relative rotation and direction of travel
   estimated from corrected 320x256 image pairs, treated as a plain pinhole camera with
   K_out, must agree with the ground truth as well as the raw-image fisheye test does.
4. A before/after picture sheet for visual inspection.

Check 1 is weak here: the board spans about 80 px near the image centre, where the
distortion is small. Checks 2 and 3 carry the validation.
"""
import json

import cv2
import numpy as np
import pandas as pd

import harbor_io as io
import stage2_config as cfg
import stage2_geometry as geom
from stage1_scale import find_board, order_like
from stage2_frame_metrics import OUT


def edge_rms(img):
    """RMS distance of board-edge points from straight lines (px), or None."""
    _, bw = cv2.threshold(img, 170, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    corners = find_board_img(img)
    if corners is None:
        return None, None
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=lambda c: cv2.pointPolygonTest(c, tuple(map(float, corners.mean(0))), False) >= 0 and cv2.contourArea(c))
    pts = c[:, 0, :].astype(float)
    res = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        along = (pts - a) @ d
        dist = (pts - a) @ n
        side = pts[(along > 0.15 * np.linalg.norm(b - a)) & (along < 0.85 * np.linalg.norm(b - a)) & (np.abs(dist) < 4)]
        if len(side) < 10:
            return None, None
        vx, vy, x0, y0 = cv2.fitLine(side.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx])
        res.append(((side - [x0, y0]) @ nn) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(res)))), corners


def find_board_img(img):
    tmp = OUT / "_tmp_board.png"
    cv2.imwrite(str(tmp), img)
    c = find_board(str(tmp))
    tmp.unlink()
    return c


def two_view(geo, pairs_per_seq=20):
    """Compare image-based relative motion on stored images (pinhole K_out) and raw images (fisheye)."""
    from stage1_convention import dir_err_deg, estimate_motion, rot_err_deg
    sift = cv2.SIFT_create(nfeatures=3000)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    pinhole = dict(K=geo["K_out"], D=np.zeros(4))
    conv = pd.read_csv(io.OUT / "convention_pairs.csv")
    rows = []
    for seq in cfg.DEV_SEQUENCES:
        gt = io.load_gt_raw(seq)
        row = {f: i for i, f in enumerate(gt["frame_idx"].round().astype(int))}
        T = io.poses_to_matrices(gt)
        for p in conv[conv.seq == seq].head(pairs_per_seq).itertuples():
            raw_a = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(p.frame_a)), cv2.IMREAD_GRAYSCALE)
            raw_b = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(p.frame_b)), cv2.IMREAD_GRAYSCALE)
            T_ba = io.invert(T[row[p.frame_b]]) @ T[row[p.frame_a]]
            und = [cv2.remap(x, geo["map1"], geo["map2"], cv2.INTER_LINEAR) for x in (raw_a, raw_b)]
            for name, a, b, cal in (("raw_fisheye", raw_a, raw_b, dict(K=geo["K"], D=geo["D"])),
                                    ("corrected_full_res_pinhole", und[0], und[1], dict(K=geo["K_new"], D=np.zeros(4))),
                                    ("stored_pinhole", geom.apply(raw_a, geo), geom.apply(raw_b, geo), pinhole)):
                est = estimate_motion(a, b, cal, sift, clahe) if name == "raw_fisheye" else estimate_pinhole(a, b, cal, sift, clahe)
                if est is not None:
                    rows.append(dict(seq=seq, frame_a=p.frame_a, images=name, inliers=est[2],
                                     rot_err_deg=rot_err_deg(est[0], T_ba[:3, :3]), dir_err_deg=dir_err_deg(est[1], T_ba[:3, 3])))
    return pd.DataFrame(rows)


def estimate_pinhole(img_a, img_b, cal, sift, clahe):
    ka, da = sift.detectAndCompute(clahe.apply(img_a), None)
    kb, db = sift.detectAndCompute(clahe.apply(img_b), None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 30:
        return None
    pa = np.float64([ka[m.queryIdx].pt for m in good])
    pb = np.float64([kb[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(pa, pb, cal["K"], method=cv2.RANSAC, prob=0.999, threshold=0.5)
    if E is None or E.shape != (3, 3):
        return None
    n_in, R, t, _ = cv2.recoverPose(E, pa, pb, cal["K"], mask=mask)
    return (R, t.ravel(), int(n_in)) if n_in >= 30 else None


def main():
    geo = geom.build()
    tv = two_view(geo)
    tv.to_csv(OUT / "geometry_two_view.csv", index=False)
    tv_summary = tv.groupby("images").agg(n=("rot_err_deg", "size"), median_rot_err_deg=("rot_err_deg", "median"),
                                          median_dir_err_deg=("dir_err_deg", "median"), median_inliers=("inliers", "median"))
    print(tv_summary.round(2).to_string())
    det = pd.read_csv(io.OUT / "scale_board_runs.csv")
    det = det[(det["gt"] == "new") & det.seq.isin(cfg.DEV_SEQUENCES)]
    rows, sheet = [], []
    for r in det.itertuples():
        for f in range(r.first_frame, r.last_frame + 1, io.KEYFRAME_STRIDE):
            raw = cv2.imread(str(io.img_dir(r.seq) / io.frame_id_for(f)), cv2.IMREAD_GRAYSCALE)
            und = cv2.remap(raw, geo["map1"], geo["map2"], cv2.INTER_LINEAR)
            out = geom.apply(raw, geo)
            rms_raw, c_raw = edge_rms(raw)
            rms_und, _ = edge_rms(und)
            c_out = find_board_img(cv2.resize(out, (640, 512), interpolation=cv2.INTER_CUBIC))
            round_trip = None
            if c_raw is not None and c_out is not None:
                pred = cv2.fisheye.undistortPoints(c_raw.reshape(-1, 1, 2), geo["K"], geo["D"], P=geo["K_out"]).reshape(4, 2)
                meas = c_out * 0.5 - 0.25  # back from the 2x upsampled detection to 320x256 pixel centres
                meas = order_like(pred, meas)
                round_trip = float(np.linalg.norm(pred - meas, axis=1).mean())
            rows.append(dict(seq=r.seq, frame=f, edge_rms_raw_px=rms_raw, edge_rms_corrected_px=rms_und,
                             round_trip_err_px_320=round_trip))
            if len(sheet) < 6 and f == r.first_frame:
                a = cv2.cvtColor(cv2.resize(raw, (320, 256)), cv2.COLOR_GRAY2BGR)
                b = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
                cv2.putText(a, f"raw s{r.seq} f{f}", (4, 14), 0, 0.45, (0, 255, 255), 1)
                cv2.putText(b, "corrected 320x256", (4, 14), 0, 0.45, (0, 255, 255), 1)
                sheet.append(np.hstack([a, b]))
    df = pd.DataFrame(rows).dropna(subset=["edge_rms_raw_px", "edge_rms_corrected_px"])
    df.to_csv(OUT / "geometry_check.csv", index=False)
    cv2.imwrite(str(OUT / "geometry_before_after.png"),
                np.vstack([np.hstack(sheet[i:i + 2]) for i in range(0, len(sheet) - len(sheet) % 2, 2)]))
    summary = dict(n_detections=len(df),
                   edge_rms_raw_px_median=float(df.edge_rms_raw_px.median()),
                   edge_rms_corrected_px_median=float(df.edge_rms_corrected_px.median()),
                   share_straighter_after=float((df.edge_rms_corrected_px < df.edge_rms_raw_px).mean()),
                   round_trip_err_px_320_median=float(df.round_trip_err_px_320.median()),
                   round_trip_err_px_320_p95=float(df.round_trip_err_px_320.quantile(0.95)),
                   invalid_pixel_fraction=geom.invalid_fraction(geo),
                   two_view=tv_summary.reset_index().to_dict("records"))
    json.dump(summary, open(OUT / "geometry_check.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
