"""Score EKF trajectories against COLMAP (used here for scoring only) and the CNN-LSTM.

Both the EKF and the CNN-LSTM path are expressed in the frame of the first keyframe camera of
the sequence's longest gap-free segment, so all paths share the start point and heading, with
no alignment afterwards (same convention as reports/make_trajectory_maps.py).

    python ekf/evaluate_ekf.py --dev        # development sequences (debugging)
    python ekf/evaluate_ekf.py --test       # seq03 and seq06, run once
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import _chain, _umeyama  # noqa: E402
import ekf  # noqa: E402

S3 = ROOT / "data" / "processed" / "harbor" / "stage3"
OUT = ROOT / "data" / "processed" / "harbor" / "ekf"
T = ["tx", "ty", "tz", "rx", "ry", "rz"]
RUN = {1: "fold01_flow_s0", 2: "fold02_flow_s0", 4: "fold04_flow_s0", 5: "fold05_flow_s0",
       7: "fold07_flow_s0", 3: "final_flow_s0", 6: "final_flow_s0"}


def gt_poses(seq):
    g = np.loadtxt(ekf.RAW / "harbor_groundtruth_files" / f"new_harbor_colmap_traj_sequence_{seq:02d}.txt")
    return {int(r[0]): (Rot.from_quat(r[4:8]).as_matrix(), r[1:4]) for r in g}


def relative(Rs, ps):
    R0, p0 = Rs[0], ps[0]
    return np.einsum("ij,njk->nik", R0.T, Rs), (ps - p0) @ R0


def steps(Rs, ps):
    """5-frame relative motions (camera frame): translation and rotation vector."""
    Rrel = np.einsum("nji,njk->nik", Rs[:-1], Rs[1:])
    trel = np.einsum("nji,nj->ni", Rs[:-1], ps[1:] - ps[:-1])
    return trel, Rot.from_matrix(Rrel).as_rotvec()


def score(seq, variant):
    df = pd.read_csv(S3 / "runs" / RUN[seq] / f"final_predictions_seq{seq:02d}.csv").sort_values("frame_a")
    seg = np.concatenate([[0], np.cumsum(np.diff(df.frame_a.to_numpy()) != 5)])
    d = df[seg == np.bincount(seg).argmax()]
    frames = np.append(d.frame_a.to_numpy(), d.frame_b.to_numpy()[-1])
    gt = gt_poses(seq)
    Rg, pg = relative(np.array([gt[f][0] for f in frames]), np.array([gt[f][1] for f in frames]))
    res = ekf.run(seq, variant)
    Re, pe = relative(*ekf.camera_poses(res, frames))
    Pc = _chain(d[[f"pred_{k}" for k in T[:3]]].to_numpy(), d[[f"pred_{k}" for k in T[3:]]].to_numpy())
    Gc = _chain(d[[f"gt_{k}" for k in T[:3]]].to_numpy(), d[[f"gt_{k}" for k in T[3:]]].to_numpy())
    assert np.abs(Gc - pg).max() < 1e-6, "chained labels and COLMAP poses disagree"
    tg, rg = steps(Rg, pg)
    te, re_ = steps(Re, pe)
    rot_err = np.degrees((Rot.from_rotvec(re_).inv() * Rot.from_rotvec(rg)).magnitude())
    cnn_rot = np.degrees((Rot.from_rotvec(d[[f"pred_{k}" for k in T[3:]]].to_numpy()).inv()
                          * Rot.from_rotvec(d[[f"gt_{k}" for k in T[3:]]].to_numpy())).magnitude())
    end_head = np.degrees(Rot.from_matrix(Re[-1].T @ Rg[-1]).magnitude())
    L = np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()

    def traj(P):
        _, R_, t_ = _umeyama(P, pg, False)
        return dict(end_point_m=float(np.linalg.norm(P[-1] - pg[-1])),
                    rmse_same_start_m=float(np.sqrt(((P - pg) ** 2).sum(1).mean())),
                    ate_rigid_m=float(np.sqrt(((P @ R_.T + t_ - pg) ** 2).sum(1).mean())),
                    end_xyz_m=[float(x) for x in np.abs(P[-1] - pg[-1])],
                    rmse_xyz_m=[float(x) for x in np.sqrt(((P - pg) ** 2).mean(0))])
    m = dict(seq=seq, variant=variant, steps=len(frames) - 1, duration_s=float((frames[-1] - frames[0]) / 20),
             path_m=float(L),
             ekf=dict(**traj(pe), rot_err_step_mean_deg=float(rot_err.mean()),
                      trans_err_step_mean_cm=float(np.linalg.norm(te - tg, axis=1).mean() * 100),
                      heading_err_end_deg=float(end_head),
                      gyro_bias_rad_s=res["bg"].tolist(), acc_bias_m_s2=res["ba"].tolist(),
                      vision_updates=res["stats"]),
             cnn_lstm=dict(**traj(Pc), rot_err_step_mean_deg=float(cnn_rot.mean())))
    return m, dict(t=(frames - frames[0]) / 20, gt=pg, ekf=pe, cnn=Pc)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dev", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--variants", default="vio_speed,vio_free")
    ap.add_argument("--tag", default="", help="suffix for the metrics file")
    args = ap.parse_args()
    seqs = [3, 6] if args.test else [1, 2, 4, 5, 7]
    OUT.mkdir(parents=True, exist_ok=True)
    allm = {}
    for seq in seqs:
        for variant in args.variants.split(","):
            m, paths = score(seq, variant)
            allm[f"seq{seq:02d}_{variant}"] = m
            np.savez(OUT / f"paths_seq{seq:02d}_{variant}.npz", **paths)
            e, c = m["ekf"], m["cnn_lstm"]
            print(f"seq{seq:02d} {variant:11s} path {m['path_m']:5.1f} m | EKF end {e['end_point_m']:8.2f} m  ATE {e['ate_rigid_m']:7.2f}"
                  f"  z-rmse {e['rmse_xyz_m'][2]:5.2f}  rot/step {e['rot_err_step_mean_deg']:.2f} deg  heading@end {e['heading_err_end_deg']:5.1f}"
                  f" | CNN end {c['end_point_m']:5.2f}  ATE {c['ate_rigid_m']:5.2f}  z-rmse {c['rmse_xyz_m'][2]:5.2f}  rot/step {c['rot_err_step_mean_deg']:.2f}")
    name = ("test_metrics" if args.test else "dev_metrics") + args.tag + ".json"
    json.dump(allm, open(OUT / name, "w"), indent=2)


if __name__ == "__main__":
    main()
