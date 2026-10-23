"""
Evaluate a trained network on test sequences: predict the motion for each 0.25 s
step, chain the predictions into a path, and compare with the true path.

Example (run from the project root, venv active):
    python src/evaluate.py --run fused_v1                    # default test seqs 04 07
    python src/evaluate.py --run fused_v1 --seqs 04 07 arch03 arch03naive

Works for both sites:
  harbour   : ground truth every 5 frames (0.25 s)
  new site  : ground truth only every 20 frames (1 s) -> the path is still predicted
              in 0.25 s steps, but it is compared with the truth ONLY at real GT poses.

Metrics (per sequence):
    trans_cm / rot_deg     : error of one 0.25 s step   (harbour only - needs GT every 5 frames)
    trans1s_cm / rot1s_deg : error of the motion over 1 s (4 steps chained)  -> SAME on both sites,
                             use this one to compare harbour vs new site
    ATE_m                  : RMS distance between predicted and true path (at real GT poses)
    drift_pct              : final position error / distance travelled x 100
Also reports the "always predict average motion" baseline.
Saves runs/<name>/eval_seq<seq>.png and updates runs/<name>/metrics.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R
from torch.utils.data import DataLoader

from data import PairDataset, load_seq, load_stats
from models import VIONet, get_device

ROOT = Path(__file__).resolve().parents[1]
STRIDE = 5
ONE_SEC = 20            # frames


def predict(model, ds, device, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0):
            out.append(model(b["img"].to(device), b["imu"].to(device), b["dd"].to(device)).cpu().numpy())
    return ds.denorm(np.concatenate(out))


def gt_keys(s):
    """Frames that have a REAL ground-truth pose (not interpolated)."""
    if "gt_keys" in s:
        return np.asarray(s["gt_keys"])
    k = s["is_key"]
    return np.unique(np.r_[s["i0"][k], s["i1"][k]])


def chain(s, pair_ids, motions):
    """Chain consecutive pairs (i1 of one = i0 of next) into paths, one per segment.
    Each path starts at the true pose of its first frame.
    Returns a list of dicts: frames, pred_pos, pred_rot, true_pos."""
    f0 = s["gt_frames"][0]
    order = np.argsort(s["i0"][pair_ids])
    pair_ids, motions = pair_ids[order], motions[order]
    paths, start = [], 0
    while start < len(pair_ids):
        end = start
        while end + 1 < len(pair_ids) and s["i0"][pair_ids[end + 1]] == s["i1"][pair_ids[end]]:
            end += 1
        k0 = pair_ids[start]
        fr = [int(s["i0"][k0])]
        p = s["gt_pos"][fr[0] - f0].copy()
        r = R.from_quat(s["gt_quat"][fr[0] - f0])
        pp, rr = [p.copy()], [r]
        for j in range(start, end + 1):
            p = p + r.apply(motions[j, :3])
            r = r * R.from_rotvec(motions[j, 3:])
            fr.append(int(s["i1"][pair_ids[j]]))
            pp.append(p.copy()); rr.append(r)
        fr = np.array(fr)
        paths.append(dict(frames=fr, pred_pos=np.array(pp), pred_rot=rr,
                          true_pos=s["gt_pos"][fr - f0]))
        start = end + 1
    return paths


def path_metrics(s, paths, keys):
    """ATE, drift and 1-second errors, using only frames with real ground truth."""
    f0 = s["gt_frames"][0]
    key_set = set(keys.tolist())
    errs, dist, final = [], 0.0, 0.0
    e1_t, e1_r = [], []
    for P in paths:
        on_key = np.array([f in key_set for f in P["frames"]])
        if on_key.sum() < 2:
            continue
        pk, tk = P["pred_pos"][on_key], P["true_pos"][on_key]
        errs.append(np.linalg.norm(pk - tk, axis=1))
        dist += np.linalg.norm(np.diff(tk, axis=0), axis=1).sum()
        final += np.linalg.norm(pk[-1] - tk[-1])
        idx = {f: n for n, f in enumerate(P["frames"])}
        for f in P["frames"]:
            g = f + ONE_SEC
            if f in key_set and g in key_set and g in idx:
                a, b = idx[f], idx[g]
                Rt_a = R.from_quat(s["gt_quat"][f - f0]); Rt_b = R.from_quat(s["gt_quat"][g - f0])
                t_true = Rt_a.inv().apply(s["gt_pos"][g - f0] - s["gt_pos"][f - f0])
                r_true = Rt_a.inv() * Rt_b
                Rp_a, Rp_b = P["pred_rot"][a], P["pred_rot"][b]
                t_pred = Rp_a.inv().apply(P["pred_pos"][b] - P["pred_pos"][a])
                r_pred = Rp_a.inv() * Rp_b
                e1_t.append(np.linalg.norm(t_pred - t_true) * 100)
                e1_r.append(np.degrees((r_pred.inv() * r_true).magnitude()))
    if not errs:
        return dict(ATE_m=np.nan, drift_pct=np.nan, dist_m=0.0, trans1s_cm=np.nan, rot1s_deg=np.nan)
    e = np.concatenate(errs)
    return dict(ATE_m=float(np.sqrt((e ** 2).mean())), drift_pct=float(100 * final / max(dist, 1e-9)),
                dist_m=float(dist),
                trans1s_cm=float(np.mean(e1_t)) if e1_t else np.nan,
                rot1s_deg=float(np.mean(e1_r)) if e1_r else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (folder in runs/)")
    ap.add_argument("--seqs", nargs="+", default=["04", "07"])
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    stats = load_stats(run_dir / "stats.json")
    device = get_device()
    in_ch = ckpt.get("in_ch", 2)                 # v1 runs used 2 channels
    img_mode = ckpt.get("img_mode", "pair")
    model = VIONet(ckpt["mode"], pretrained=False, in_ch=in_ch)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    print(f"Run {args.run} | mode {ckpt['mode']} | device {device}")

    rows = []
    for seq in args.seqs:
        s = load_seq(seq)
        keys = gt_keys(s)
        # pairs aligned with the ground-truth grid (start at a GT pose, step 5 frames)
        ds = PairDataset([s], stats, key_only=False, img_mode=img_mode)
        aligned = (s["i0"][ds.items[:, 1]] - keys[0]) % STRIDE == 0
        ds.items = ds.items[aligned]
        pair_ids = ds.items[:, 1]
        pred = predict(model, ds, device)
        true = s["target"][pair_ids]
        base = np.tile(np.array(stats["tgt_mean"], np.float32), (len(true), 1))
        is_key = s["is_key"][pair_ids]

        res = {}
        for name, m in [("model", pred), ("baseline", base)]:
            if is_key.any():
                t_err = float(np.linalg.norm(m[is_key, :3] - true[is_key, :3], axis=1).mean() * 100)
                r_err = float(np.degrees(np.linalg.norm(m[is_key, 3:] - true[is_key, 3:], axis=1)).mean())
            else:
                t_err = r_err = np.nan
            paths = chain(s, pair_ids, m)
            pm = path_metrics(s, paths, keys)
            res[name] = (pm, paths)
            rows.append(dict(run=args.run, mode=ckpt["mode"], seq=seq, method=name, pairs=len(true),
                             trans_cm=round(t_err, 3), rot_deg=round(r_err, 4),
                             trans1s_cm=round(pm["trans1s_cm"], 3), rot1s_deg=round(pm["rot1s_deg"], 4),
                             ATE_m=round(pm["ATE_m"], 3), drift_pct=round(pm["drift_pct"], 2),
                             dist_m=round(pm["dist_m"], 1)))
            step = f"{t_err:5.2f} cm, {r_err:.3f} deg" if not np.isnan(t_err) else "  n/a (GT every 1 s)"
            print(f"  seq {seq:>11s} {name:8s}: 0.25s step {step} | 1s step {pm['trans1s_cm']:5.2f} cm, "
                  f"{pm['rot1s_deg']:.2f} deg | ATE {pm['ATE_m']:6.2f} m | drift {pm['drift_pct']:6.1f} % "
                  f"of {pm['dist_m']:.1f} m")

        # Plot: top view, every segment
        fig, ax = plt.subplots(figsize=(7, 7))
        for n, P in enumerate(res["model"][1]):
            t = P["true_pos"]; p = P["pred_pos"]
            ax.plot(t[:, 0], t[:, 1], "k-", lw=3, alpha=0.35, label="ground truth" if n == 0 else None)
            ax.plot(p[:, 0], p[:, 1], "r-", lw=1.2, label=f"{ckpt['mode']} prediction" if n == 0 else None)
            ax.plot(t[0, 0], t[0, 1], "go", ms=6, label="start" if n == 0 else None)
        for n, P in enumerate(res["baseline"][1]):
            p = P["pred_pos"]
            ax.plot(p[:, 0], p[:, 1], "b:", lw=1, alpha=0.6, label="baseline (average motion)" if n == 0 else None)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.axis("equal"); ax.grid(alpha=0.3); ax.legend()
        pm = res["model"][0]
        ax.set_title(f"seq {seq} | {args.run}: ATE {pm['ATE_m']:.2f} m, drift {pm['drift_pct']:.1f}%")
        fig.tight_layout()
        fig.savefig(run_dir / f"eval_seq{seq}.png", dpi=110)
        plt.close(fig)

    out = run_dir / "metrics.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        new = pd.concat([pd.read_csv(out, dtype={"seq": str}), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nSaved plots and metrics in {run_dir}")


if __name__ == "__main__":
    main()