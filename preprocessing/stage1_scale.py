"""Stage 1, rule 29: investigate the scale of the ground-truth trajectories.

Three independent lines of evidence, each run on the new and the old files:
  (b) speed statistics per sequence;
  (c) the calibration board, the same physical object in every sequence, triangulated
      from the ground-truth poses: its size in each sequence's units shows whether the
      sequences share one scale (its true printed size is unknown);
  (d) pressure depth vs ground-truth position, validation only: depth = a + g . p,
      where |g| is metres of depth per ground-truth unit (about 1 if metric);
  (e) anisotropy: the direction of travel measured from the images is compared with
      the ground truth after scaling its camera-z component by k. k about 1 means the
      vertical (pressure-checked) and horizontal scales agree.

Pressure is used only here, never as a model input. Read-only on data/raw.
Requires convention.json (rule 3) to have verified the camera-to-world reading.
"""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import harbor_io as io
from stage1_convention import dir_err_deg, estimate_motion

# Pressure cleaning and alignment
DEPTH_VALID_RANGE_M = (0.0, 20.0)
SPIKE_TOL_M = 0.3
LAGS_S = np.arange(-2.0, 2.0001, 0.05)
MAX_INTERP_GAP_S = 0.5
BOOT_BLOCK = 40   # keyframes (10 s) per bootstrap block
N_BOOT = 500
# Board triangulation quality gates
MIN_RUN_FRAMES = 4
MAX_REPROJ_PX = 2.0
MIN_RAY_ANGLE_DEG = 3.0
# Anisotropy search
ANISO_K = np.linspace(0.5, 2.0, 151)
N_BOOT_ANISO = 200


# ---------- (e) anisotropy ----------

def anisotropy(seq, pairs, calib):
    """Best factor k on the camera-z part of the ground-truth translation (pairs from convention_pairs.csv)."""
    sift = cv2.SIFT_create(nfeatures=3000)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gt = io.load_gt_raw(seq)
    row = {f: i for i, f in enumerate(gt["frame_idx"].round().astype(int))}
    T = io.poses_to_matrices(gt)
    t_img, t_gt = [], []
    for fa, fb in zip(pairs.frame_a, pairs.frame_b):
        a = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(fa)), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(io.img_dir(seq) / io.frame_id_for(fb)), cv2.IMREAD_GRAYSCALE)
        est = estimate_motion(a, b, calib, sift, clahe)
        if est is None:
            continue
        t_img.append(est[1])
        t_gt.append((io.invert(T[row[fb]]) @ T[row[fa]])[:3, 3])
    t_img, t_gt = np.array(t_img), np.array(t_gt)

    def best_k(sel, ks):
        errs = [np.median([dir_err_deg(x, y * np.array([1, 1, k])) for x, y in zip(t_img[sel], t_gt[sel])]) for k in ks]
        return ks[int(np.argmin(errs))], errs

    k, errs = best_k(np.arange(len(t_img)), ANISO_K)
    rng = np.random.default_rng(0)
    boots = [best_k(rng.integers(0, len(t_img), len(t_img)), ANISO_K[::5])[0] for _ in range(N_BOOT_ANISO)]
    return dict(seq=seq, n=len(t_img), k_best=float(k), k_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                dir_err_at_k1_deg=float(errs[int(np.argmin(np.abs(ANISO_K - 1)))]), dir_err_at_best_deg=float(min(errs)),
                median_vertical_fraction=float(np.median(np.abs(t_gt[:, 2]) / np.linalg.norm(t_gt, axis=1))))


# ---------- (c) calibration board ----------

def _line_fit_corners(contour, approx):
    """Refine the 4 polygon corners by fitting a line to each side and intersecting."""
    pts = contour[:, 0, :].astype(float)
    idx = [int(np.argmin(np.linalg.norm(pts - c, axis=1))) for c in approx]
    lines = []
    for k in range(4):
        i0, i1 = idx[k], idx[(k + 1) % 4]
        chain = pts[i0:i1 + 1] if i0 < i1 else np.vstack([pts[i0:], pts[:i1 + 1]])
        n = len(chain)
        chain = chain[int(0.15 * n): max(int(0.85 * n), int(0.15 * n) + 2)]
        if len(chain) < 2:
            return None
        vx, vy, x0, y0 = cv2.fitLine(chain.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    corners = []
    for k in range(4):
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        s = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + s[0] * d1)
    return np.array(corners)


def find_board(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    _, bw = cv2.threshold(img, 170, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    h, w = img.shape
    for c in contours:
        area = cv2.contourArea(c)
        if not 1500 < area < 60000:
            continue
        q = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        if area / cv2.contourArea(cv2.convexHull(c)) < 0.9:
            continue
        if q[:, 0, 0].min() < 3 or q[:, 0, 1].min() < 3 or q[:, 0, 0].max() > w - 4 or q[:, 0, 1].max() > h - 4:
            continue
        mask = np.zeros_like(img)
        cv2.drawContours(mask, [c], -1, 255, -1)
        inner = img[mask > 0]
        dark = (inner < 0.75 * np.median(inner)).mean()   # the board carries dark tags
        if not 0.05 < dark < 0.6:
            continue
        corners = _line_fit_corners(c, q[:, 0, :].astype(float))
        if corners is not None and (best is None or area > best[0]):
            best = (area, corners)
    return None if best is None else best[1]


def order_like(prev, cur):
    """Match the 4 corners of cur to prev (cyclic shifts, both directions)."""
    cands = [np.roll(cur, s, axis=0) for s in range(4)] + [np.roll(cur[::-1], s, axis=0) for s in range(4)]
    return min(cands, key=lambda c: np.linalg.norm(c - prev, axis=1).sum())


def triangulate(norm_pts, T_cw):
    """Linear (DLT) triangulation of one point from normalised image coordinates."""
    A = []
    for (u, v), T in zip(norm_pts, T_cw):
        P = T[:3, :]
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def board_runs(detections, idx_to_row):
    """Group detected keyframes into runs of consecutive keyframes."""
    runs, cur = [], []
    for f in sorted(detections):
        if cur and f - cur[-1] == io.KEYFRAME_STRIDE and idx_to_row[f] - idx_to_row[cur[-1]] == 1:
            cur.append(f)
        else:
            if cur:
                runs.append(cur)
            cur = [f]
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) >= MIN_RUN_FRAMES]


def measure_board(seq, detections, calib, old):
    gt = io.load_gt_raw(seq, old=old)
    idx = gt["frame_idx"].round().astype(int).to_numpy()
    T_wc = io.poses_to_matrices(gt, scalar_last=True)
    T_cw = io.invert(T_wc)
    row = {f: i for i, f in enumerate(idx)}
    out = []
    for run in board_runs([f for f in detections if f in row], row):
        corners = [detections[run[0]]]
        for f in run[1:]:
            corners.append(order_like(corners[-1], detections[f]))
        corners = np.array(corners)  # frames x 4 x 2 (pixels)
        norm = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2), calib["K"], calib["D"]).reshape(len(run), 4, 2)
        Ts = T_cw[[row[f] for f in run]]
        X = np.array([triangulate(norm[:, k], Ts) for k in range(4)])
        # Quality: reprojection error (pixels, via fx) and the widest angle between rays.
        errs, angles = [], []
        for k in range(4):
            Xc = (Ts[:, :3, :3] @ X[k] + Ts[:, :3, 3])
            errs.append(np.linalg.norm(Xc[:, :2] / Xc[:, 2:3] - norm[:, k], axis=1) * calib["K"][0, 0])
            rays = X[k] - io.invert(Ts)[:, :3, 3]
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            angles.append(np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1))).max())
        sides = np.linalg.norm(X - np.roll(X, -1, axis=0), axis=1)
        long_side = float(np.mean(np.sort(sides)[2:]))
        short_side = float(np.mean(np.sort(sides)[:2]))
        out.append(dict(seq=seq, gt="old" if old else "new", first_frame=run[0], last_frame=run[-1],
                        n_frames=len(run), long_side=long_side, short_side=short_side,
                        aspect=short_side / long_side, reproj_rms_px=float(np.sqrt(np.mean(np.square(errs)))),
                        min_ray_angle_deg=float(min(angles)),
                        planarity=float(abs(np.dot(np.cross(X[1] - X[0], X[3] - X[0]) /
                                                   np.linalg.norm(np.cross(X[1] - X[0], X[3] - X[0])), X[2] - X[0])))))
    return out


# ---------- (d) pressure ----------

def clean_depth(seq):
    d = io.load_depth(seq)
    lo, hi = DEPTH_VALID_RANGE_M
    in_range = d["depth_m"].between(lo, hi)
    med = d["depth_m"].where(in_range).rolling(9, center=True, min_periods=3).median()
    spike = in_range & ((d["depth_m"] - med).abs() > SPIKE_TOL_M)
    keep = in_range & ~spike
    return d[keep].reset_index(drop=True), int((~in_range).sum()), int(spike.sum()), d


def interp_depth(depth, t_ns):
    t = depth["timestamp_ns"].to_numpy()
    j = np.searchsorted(t, t_ns)
    ok = (j > 0) & (j < len(t))
    jj = np.clip(j, 1, len(t) - 1)
    gap = (t[jj] - t[jj - 1]) / 1e9
    ok &= gap <= MAX_INTERP_GAP_S
    val = np.interp(t_ns.astype(np.float64), t.astype(np.float64), depth["depth_m"].to_numpy())
    return val, ok


def fit_depth(p, d):
    A = np.column_stack([np.ones(len(p)), p])
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    res = d - A @ coef
    r2 = 1 - res.var() / d.var()
    return coef, res, r2


def pressure_fit(seq, old, keyframes, depth):
    gt = io.load_gt_raw(seq, old=old)
    gt["frame_id"] = gt["frame_idx"].round().astype(int).map(io.frame_id_for)
    gt = gt.merge(keyframes, on="frame_id", validate="one_to_one")
    p = gt[["tx", "ty", "tz"]].to_numpy()
    t_ns = gt["timestamp_ns"].to_numpy()
    best = None
    for lag in LAGS_S:
        d, ok = interp_depth(depth, t_ns + int(lag * 1e9))
        coef, _, r2 = fit_depth(p[ok], d[ok])
        if best is None or r2 > best[1]:
            best = (lag, r2)
    lag = best[0]
    d, ok = interp_depth(depth, t_ns + int(lag * 1e9))
    p, d = p[ok], d[ok]
    coef, res, r2 = fit_depth(p, d)
    g = coef[1:]
    rng = np.random.default_rng(0)
    nblk = int(np.ceil(len(p) / BOOT_BLOCK))
    boots = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, max(1, len(p) - BOOT_BLOCK), nblk)
        sel = np.concatenate([np.arange(s, min(s + BOOT_BLOCK, len(p))) for s in starts])
        boots.append(np.linalg.norm(fit_depth(p[sel], d[sel])[0][1:]))
    # Sign check: depth is positive-down, the camera looks down, so g should lie
    # roughly along the mean camera optical axis (+z of the camera, in world).
    R_wc = io.poses_to_matrices(gt[ok.astype(bool)], scalar_last=True)[:, :3, :3]
    optical_axis = R_wc[:, :, 2].mean(0)
    cosang = g @ optical_axis / (np.linalg.norm(g) * np.linalg.norm(optical_axis))
    return dict(seq=seq, gt="old" if old else "new", n=len(p), lag_s=float(lag), r2=float(r2),
                g_norm=float(np.linalg.norm(g)), g_norm_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                residual_rms_m=float(res.std()), depth_p5_p95_m=[float(np.percentile(d, 5)), float(np.percentile(d, 95))],
                angle_g_to_optical_axis_deg=float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
                lag_at_search_edge=bool(abs(lag) >= LAGS_S.max() - 1e-9))


def depth_sanity(seq, keyframes, raw, n_out, n_spike):
    t = raw["timestamp_ns"].to_numpy()
    kt = keyframes["timestamp_ns"].to_numpy()
    dt = np.diff(t) / 1e9
    return dict(seq=seq, header_unit_is_metres="[m]" in open(io.depth_csv_path(seq)).readline(),
                n_samples=len(raw), rate_hz_median=float(1 / np.median(dt)),
                timestamps_increasing=bool(np.all(dt > 0)),
                start_offset_vs_images_s=float((t[0] - kt[0]) / 1e9),
                end_offset_vs_images_s=float((t[-1] - kt[-1]) / 1e9),
                keyframes_within_depth_span=float(np.mean((kt >= t[0]) & (kt <= t[-1]))),
                n_out_of_range=n_out, n_spikes=n_spike,
                clean_min_m=float(raw["depth_m"][raw["depth_m"].between(*DEPTH_VALID_RANGE_M)].min()),
                clean_max_m=float(raw["depth_m"][raw["depth_m"].between(*DEPTH_VALID_RANGE_M)].max()))


def main():
    conv = json.load(open(io.OUT / "convention.json"))
    if not (conv.get("verified") and conv.get("adopted", "").startswith("H1")):
        print("Pose convention not verified; stopping.")
        sys.exit(1)
    calib = io.load_calib()
    result = {"speed": [], "board_runs": [], "pressure_sanity": [], "pressure_fit": [], "anisotropy": []}
    conv_pairs = pd.read_csv(io.OUT / "convention_pairs.csv")

    for seq in io.SEQUENCES:
        img = io.load_img_index(seq)
        keyframes = img[["frame_id", "timestamp_ns"]]

        # (b) speed
        for old in (False, True):
            gt = io.load_gt_raw(seq, old=old)
            gt["frame_id"] = gt["frame_idx"].round().astype(int).map(io.frame_id_for)
            gt = gt.merge(keyframes, on="frame_id")
            seg = io.segments(gt["frame_idx"].round().astype(int).to_numpy())
            p, t = gt[["tx", "ty", "tz"]].to_numpy(), gt["timestamp_ns"].to_numpy() / 1e9
            same = seg[1:] == seg[:-1]
            v = (np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t))[same]
            result["speed"].append(dict(seq=seq, gt="old" if old else "new", median_m_s=float(np.median(v)),
                                        p95_m_s=float(np.percentile(v, 95)),
                                        path_length=float(np.linalg.norm(np.diff(p, axis=0), axis=1)[same].sum())))

        # (c) board
        kf = io.load_gt_raw(seq)["frame_idx"].round().astype(int).tolist()
        with Pool(8) as pool:
            found = pool.map(find_board, [str(io.img_dir(seq) / io.frame_id_for(f)) for f in kf], chunksize=32)
        detections = {f: c for f, c in zip(kf, found) if c is not None}
        for old in (False, True):
            result["board_runs"] += measure_board(seq, detections, calib, old)

        # (d) pressure
        depth, n_out, n_spike, raw = clean_depth(seq)
        result["pressure_sanity"].append(depth_sanity(seq, keyframes, raw, n_out, n_spike))
        for old in (False, True):
            result["pressure_fit"].append(pressure_fit(seq, old, keyframes, depth))

        # (e) anisotropy
        result["anisotropy"].append(anisotropy(seq, conv_pairs[conv_pairs.seq == seq], calib))
        print(f"seq{seq:02d}: board detections {len(detections)}", flush=True)

    runs = pd.DataFrame(result["board_runs"])
    runs["passes_quality"] = (runs.reproj_rms_px <= MAX_REPROJ_PX) & (runs.min_ray_angle_deg >= MIN_RAY_ANGLE_DEG)
    runs.to_csv(io.OUT / "scale_board_runs.csv", index=False)
    pd.DataFrame(result["speed"]).to_csv(io.OUT / "scale_speed.csv", index=False)
    pd.DataFrame(result["pressure_sanity"]).to_csv(io.OUT / "scale_pressure_sanity.csv", index=False)
    pf = pd.DataFrame(result["pressure_fit"])
    pf.to_csv(io.OUT / "scale_pressure_fit.csv", index=False)
    aniso = pd.DataFrame(result["anisotropy"])
    aniso.to_csv(io.OUT / "scale_anisotropy.csv", index=False)

    good = runs[runs.passes_quality]
    board = good.groupby(["gt", "seq"]).agg(n_runs=("long_side", "size"), long_side=("long_side", "median"),
                                            short_side=("short_side", "median"), aspect=("aspect", "median")).reset_index()
    board.to_csv(io.OUT / "scale_board_summary.csv", index=False)
    summary = dict(
        thresholds=dict(max_reproj_px=MAX_REPROJ_PX, min_ray_angle_deg=MIN_RAY_ANGLE_DEG, min_run_frames=MIN_RUN_FRAMES,
                        spike_tol_m=SPIKE_TOL_M, lag_search_s=[float(LAGS_S.min()), float(LAGS_S.max())]),
        board=board.to_dict("records"),
        board_long_side_spread={gt: float(g.long_side.max() / g.long_side.min()) for gt, g in board.groupby("gt")},
        pressure=pf.to_dict("records"),
        anisotropy=aniso.to_dict("records"),
    )
    json.dump(summary, open(io.OUT / "scale.json", "w"), indent=2, default=float)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(result["speed"]).round(3).to_string(index=False))
    print(pd.DataFrame(result["pressure_sanity"]).round(3).to_string(index=False))
    print(pf.drop(columns=["g_norm_ci95", "depth_p5_p95_m"]).round(3).to_string(index=False))
    print(pf[["seq", "gt", "g_norm_ci95", "depth_p5_p95_m"]].to_string(index=False))
    print(runs.round(3).to_string(index=False))
    print(board.round(3).to_string(index=False))
    print(aniso.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
