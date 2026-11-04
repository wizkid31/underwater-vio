"""Design check (no training): can pretrained ResNet-18 features at 1/4 and 1/8
resolution see the small image motions in this data? Development sequences only.

1. Real motion: SIFT matches between consecutive stored keyframes (320x256), filtered by
   RANSAC on the essential matrix, give the actual per-point image displacements.
2. Synthetic test: stored keyframes are warped by known small shifts and rotations.
   Features of the original and warped image are compared by local correlation; the best
   match per cell is refined to sub-cell precision with a parabola fit (no tuned
   parameters). A similarity transform fitted to the cell matches is compared with the
   true warp. This measures what the features contain before any learning.
3. Real pairs: the same correlation estimate on real keyframe pairs, compared with a
   similarity transform fitted to SIFT matches.

Writes to data/processed/harbor/design_check/.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT))
import stage2_config as cfg  # noqa: E402
from model.cnn_lstm import load_imagenet_resnet18, to_network_input  # noqa: E402

STAGE2 = ROOT / "data" / "processed" / "harbor" / "stage2"
OUT = ROOT / "data" / "processed" / "harbor" / "design_check"
SEARCH_PX = 40          # same search range in pixels at both resolutions
BORDER_PX = 40          # ignore cells this close to the edge
N_SYNTH = 150
N_REAL = 200
rng = np.random.default_rng(0)


def stored(seq, frame):
    return cv2.imread(str(STAGE2 / "images" / f"seq{seq:02d}" / f"frame{frame:06d}.png"), cv2.IMREAD_GRAYSCALE)


def dev_pairs():
    w = pd.read_csv(STAGE2 / "windows.csv")
    pairs = set()
    for r in w[w.seq.isin(cfg.DEV_SEQUENCES)].itertuples():
        f = list(map(int, r.frames.split()))
        pairs |= {(r.seq, a, b) for a, b in zip(f[:-1], f[1:])}
    return sorted(pairs)


# ---------- 1. real displacements ----------

def sift_matches(a, b, K):
    sift = cv2.SIFT_create(nfeatures=2000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    m = [x for x, y in (p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < 20:
        return None
    pa = np.float64([ka[x.queryIdx].pt for x in m])
    pb = np.float64([kb[x.trainIdx].pt for x in m])
    E, mask = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=0.999, threshold=0.75)
    if E is None or mask is None or mask.sum() < 15:
        return None
    keep = mask.ravel().astype(bool)
    return pa[keep], pb[keep]


def real_displacements(K):
    rows = []
    for seq, a, b in dev_pairs():
        mm = sift_matches(stored(seq, a), stored(seq, b), K)
        if mm is None:
            rows.append(dict(seq=seq, frame_a=a, matched=False))
            continue
        d = np.linalg.norm(mm[1] - mm[0], axis=1)
        rows.append(dict(seq=seq, frame_a=a, matched=True, n=len(d), median_px=float(np.median(d)),
                         p95_px=float(np.percentile(d, 95)), max_px=float(d.max())))
    return pd.DataFrame(rows)


# ---------- 2-3. correlation estimates ----------

@torch.no_grad()
def features(net, imgs):
    x = to_network_input(torch.from_numpy(np.stack(imgs)).float().unsqueeze(1) / 255.0)
    y = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
    f4 = F.normalize(y, dim=1)
    f8 = F.normalize(net.layer2(y), dim=1)
    return {4: f4, 8: f8}


def correlate(fa, fb, stride):
    """Per cell of fa: sub-cell displacement (px) of the best match in fb."""
    r = SEARCH_PX // stride
    C, H, W = fa.shape
    fbp = F.pad(fb, (r, r, r, r))
    vol = torch.stack([(fa * fbp[:, dy:dy + H, dx:dx + W]).sum(0)
                       for dy in range(2 * r + 1) for dx in range(2 * r + 1)]).reshape(2 * r + 1, 2 * r + 1, H, W)
    flat = vol.reshape(-1, H, W).argmax(0)
    iy, ix = (flat // (2 * r + 1)).numpy(), (flat % (2 * r + 1)).numpy()
    v = vol.numpy()
    disp = np.zeros((H, W, 2))
    for i in range(H):
        for j in range(W):
            y0, x0 = iy[i, j], ix[i, j]
            sub = []
            for axis, c in (("x", x0), ("y", y0)):
                if 0 < c < 2 * r:
                    lo = v[y0, c - 1, i, j] if axis == "x" else v[c - 1, x0, i, j]
                    mid = v[y0, c, i, j]
                    hi = v[y0, c + 1, i, j] if axis == "x" else v[c + 1, x0, i, j]
                    den = lo - 2 * mid + hi
                    sub.append(0.5 * (lo - hi) / den if den < 0 else 0.0)
                else:
                    sub.append(np.nan)
            disp[i, j] = [(x0 - r + sub[0]) * stride, (y0 - r + sub[1]) * stride]
    ys, xs = np.mgrid[0:H, 0:W]
    centres = np.stack([xs * stride + (stride - 1) / 2, ys * stride + (stride - 1) / 2], -1)
    h, w = H * stride, W * stride
    ok = ((centres[..., 0] >= BORDER_PX) & (centres[..., 0] < w - BORDER_PX) &
          (centres[..., 1] >= BORDER_PX) & (centres[..., 1] < h - BORDER_PX) & np.isfinite(disp).all(-1))
    return centres[ok], disp[ok]


def fit_similarity(p, q):
    M, inl = cv2.estimateAffinePartial2D(p.astype(np.float32), q.astype(np.float32), method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0, maxIters=5000, confidence=0.999, refineIters=10)
    return M


def centre_shift_and_angle(M, centre):
    return M[:, :2] @ centre + M[:, 2] - centre, np.degrees(np.arctan2(M[1, 0], M[0, 0]))


def synthetic(net, pairs):
    rows = []
    picks = rng.choice(len(pairs), N_SYNTH, replace=False)
    for k in picks:
        seq, a, _ = pairs[k]
        img = stored(seq, a)
        h, w = img.shape
        centre = np.array([(w - 1) / 2, (h - 1) / 2])
        shift = rng.uniform(0, 8) * np.array([np.cos(t := rng.uniform(0, 2 * np.pi)), np.sin(t)])
        angle = rng.uniform(-9, 9) if rng.random() < 0.5 else 0.0
        M = cv2.getRotationMatrix2D(tuple(centre), angle, 1.0)
        M[:, 2] += shift
        warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        feats = features(net, [img, warped])
        # Read the true motion from M with the same function used for the estimate,
        # so both use one sign convention (getRotationMatrix2D's angle has the opposite sign).
        true_shift, true_angle = centre_shift_and_angle(M, centre)
        for s in (4, 8):
            p, d = correlate(feats[s][0], feats[s][1], s)
            true_d = (p @ M[:, :2].T + M[:, 2]) - p
            Mh = fit_similarity(p, p + d)
            est_shift, est_angle = centre_shift_and_angle(Mh, centre) if Mh is not None else (np.full(2, np.nan), np.nan)
            rows.append(dict(seq=seq, frame=a, stride=s, true_shift_px=float(np.linalg.norm(true_shift)), true_angle_deg=true_angle,
                             cell_epe_median_px=float(np.median(np.linalg.norm(d - true_d, axis=1))),
                             global_shift_err_px=float(np.linalg.norm(est_shift - true_shift)),
                             global_angle_err_deg=float(abs(est_angle - true_angle))))
    return pd.DataFrame(rows)


def real_pairs(net, pairs, K):
    rows = []
    for k in rng.choice(len(pairs), N_REAL, replace=False):
        seq, a, b = pairs[k]
        ia, ib = stored(seq, a), stored(seq, b)
        mm = sift_matches(ia, ib, K)
        if mm is None:
            continue
        Mref = fit_similarity(*mm)
        if Mref is None:
            continue
        centre = np.array([(ia.shape[1] - 1) / 2, (ia.shape[0] - 1) / 2])
        ref_shift, ref_angle = centre_shift_and_angle(Mref, centre)
        feats = features(net, [ia, ib])
        for s in (4, 8):
            p, d = correlate(feats[s][0], feats[s][1], s)
            Mh = fit_similarity(p, p + d)
            if Mh is None:
                continue
            est_shift, est_angle = centre_shift_and_angle(Mh, centre)
            rows.append(dict(seq=seq, frame_a=a, stride=s, ref_shift_px=float(np.linalg.norm(ref_shift)),
                             shift_diff_px=float(np.linalg.norm(est_shift - ref_shift)),
                             angle_diff_deg=float(abs(est_angle - ref_angle))))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    K = np.array(json.load(open(STAGE2 / "intrinsics.json"))["stored_images"]["K"])
    net = load_imagenet_resnet18().eval()
    pairs = dev_pairs()

    disp = real_displacements(K)
    disp.to_csv(OUT / "real_displacements.csv", index=False)
    md = disp[disp.matched]
    syn = synthetic(net, pairs)
    syn.to_csv(OUT / "synthetic_shift_test.csv", index=False)
    real = real_pairs(net, pairs, K)
    real.to_csv(OUT / "real_pair_correlation.csv", index=False)

    syn["shift_bin"] = pd.cut(syn.true_shift_px, [0, 1, 2, 4, 8])
    summary = dict(
        n_dev_pairs=len(disp), share_matched=float(disp.matched.mean()),
        per_pair_median_displacement_px={q: float(md.median_px.quantile(q)) for q in (0.05, 0.5, 0.95)},
        per_pair_p95_displacement_px={q: float(md.p95_px.quantile(q)) for q in (0.5, 0.95, 0.99, 1.0)},
        largest_point_displacement_px=float(md.max_px.max()),
        pairs_with_any_point_beyond_search=int((md.max_px > SEARCH_PX).sum()),
        synthetic={int(s): dict(cell_epe_median_px=float(g.cell_epe_median_px.median()),
                                global_shift_err_px_median=float(g.global_shift_err_px.median()),
                                global_shift_err_px_p90=float(g.global_shift_err_px.quantile(0.9)),
                                global_angle_err_deg_median=float(g[g.true_angle_deg != 0].global_angle_err_deg.median()))
                   for s, g in syn.groupby("stride")},
        synthetic_by_shift={f"{int(s)}|{b}": float(g.global_shift_err_px.median())
                            for (s, b), g in syn.groupby(["stride", "shift_bin"], observed=True)},
        real={int(s): dict(n=len(g), shift_diff_px_median=float(g.shift_diff_px.median()),
                           shift_diff_px_p90=float(g.shift_diff_px.quantile(0.9)),
                           angle_diff_deg_median=float(g.angle_diff_deg.median()))
              for s, g in real.groupby("stride")},
        search_px=SEARCH_PX, border_px=BORDER_PX)
    json.dump(summary, open(OUT / "resolution_check.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
