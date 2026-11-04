"""Reference baselines on the development folds (no training).

average motion  predicts the training sequences' mean step for every held-out step;
                scored with exactly the same metrics as the model.
classical       SIFT matches + essential matrix on the stored images (pinhole K_out).
                It gives rotation and direction of travel only, not translation size,
                so only those are reported, with its coverage (share of steps it could
                estimate).
Outputs: data/processed/harbor/stage3/references/.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
from data import TARGETS  # noqa: E402
from evaluate import metrics  # noqa: E402

OUT = data.ROOT / "data" / "processed" / "harbor" / "stage3" / "references"
K = np.array(json.load(open(data.STAGE2 / "intrinsics.json"))["stored_images"]["K"])


def classical(args):
    seq, a, t = args
    load = lambda f: cv2.imread(str(data.STAGE2 / "images" / f"seq{seq:02d}" / f"frame{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(nfeatures=2000)
    ka, da = sift.detectAndCompute(load(a), None)
    kb, db = sift.detectAndCompute(load(a + 5), None)
    row = dict(seq=seq, frame_a=a, ok=False)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return row
    m = [x for x, y in (p for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < 20:
        return row
    pa = np.float64([ka[x.queryIdx].pt for x in m])
    pb = np.float64([kb[x.trainIdx].pt for x in m])
    E, mask = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=0.999, threshold=0.75)
    if E is None or E.shape != (3, 3):
        return row
    n, R, tv, _ = cv2.recoverPose(E, pa, pb, K, mask=mask)
    if n < 15:
        return row
    # Ground truth T_rel maps frame-b coordinates into frame a; OpenCV gives T_{b<-a} = T_rel^-1.
    R_rel = Rotation.from_rotvec(t[3:]).as_matrix()
    R_ba, t_ba = R_rel.T, -R_rel.T @ t[:3]
    rot_err = np.degrees(Rotation.from_matrix(R.T @ R_ba).magnitude())
    c = tv.ravel() @ t_ba / (np.linalg.norm(t_ba) + 1e-12)
    dir_err = np.degrees(np.arccos(np.clip(c, -1, 1))) if np.linalg.norm(t[:3]) > 0.01 else np.nan
    return dict(seq=seq, frame_a=a, ok=True, inliers=int(n), rot_err_deg=float(rot_err), dir_err_deg=float(dir_err))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = data.load_targets()
    dev = list(data.cfg.DEV_SEQUENCES)
    avg, rows = {}, []
    for held in dev:
        train = [s for s in dev if s != held]
        mean = np.stack([t for (s, _), t in targets.items() if s in train]).mean(0)
        steps = sorted(a for (s, a) in targets if s == held)
        pred = pd.DataFrame([dict(seq=held, frame_a=a, frame_b=a + 5, position=0,
                                  **{f"pred_{k}": v for k, v in zip(TARGETS, mean)},
                                  **{f"gt_{k}": v for k, v in zip(TARGETS, targets[(held, a)])}) for a in steps])
        avg[held], _ = metrics(pred)
        rows += [(held, a, targets[(held, a)]) for a in steps]
    json.dump(avg, open(OUT / "average_motion_metrics.json", "w"), indent=2, default=float)

    with Pool(8) as p:
        cl = pd.DataFrame(p.map(classical, rows, chunksize=16))
    cl.to_csv(OUT / "classical_steps.csv", index=False)
    summary = {int(s): dict(steps=len(g), coverage=float(g.ok.mean()),
                            rot_err_mean_deg=float(g.rot_err_deg.mean()), rot_err_median_deg=float(g.rot_err_deg.median()),
                            dir_err_median_deg=float(g.dir_err_deg.median()))
               for s, g in cl.groupby("seq")}
    json.dump(summary, open(OUT / "classical_metrics.json", "w"), indent=2)

    print("average motion:")
    for s, m in avg.items():
        print(f"  seq{s:02d}: trans {m['all']['trans_err_mean_m'] * 100:.2f} cm  rot {m['all']['rot_err_mean_deg']:.2f} deg  "
              f"ATE raw {m['trajectory']['ate_raw_rmse_m']:.2f} m  scale-aligned {m['trajectory']['ate_scale_aligned_rmse_m']:.2f} m")
    print("classical (rotation and direction only):")
    for s, m in summary.items():
        print(f"  seq{s:02d}: coverage {m['coverage']:.0%}  rot mean {m['rot_err_mean_deg']:.2f} / median {m['rot_err_median_deg']:.2f} deg  dir median {m['dir_err_median_deg']:.1f} deg")


if __name__ == "__main__":
    main()
