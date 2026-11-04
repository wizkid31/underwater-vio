"""Stage 1, rules 1-13: validate ground truth, match it to images, build segments
and relative-pose pairs. Read-only on data/raw.

All checks run on all sequences before deciding. If any check fails, diagnostics
are still written but pairs.csv is not, and the script exits with status 1.
Requires convention.json from stage1_convention.py (rule 3).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import harbor_io as io

QUAT_NORM_TOL = 1e-6
MAX_STEP_TRANS_M = 0.30   # rule 7 diagnostic thresholds, per valid 5-frame step
MAX_STEP_ROT_DEG = 15.0


def check_gt_file(seq, n_images):
    lines = io.gt_path(seq).read_text().splitlines()
    gt = io.load_gt_raw(seq)
    idx = gt["frame_idx"].to_numpy()
    norms = np.linalg.norm(gt[["qx", "qy", "qz", "qw"]].to_numpy(), axis=1)
    checks = {
        "every line has 8 numeric fields": all(len(l.split()) == 8 for l in lines) and len(lines) == len(gt),
        "no missing values": not gt.isna().any().any(),
        "frame_idx are whole numbers": bool(np.all(idx == np.round(idx))),
        "frame_idx strictly increasing": bool(np.all(np.diff(idx) > 0)),
        "frame_idx within image range": bool(idx.min() >= 0 and idx.max() < n_images),
        f"quaternion norms within {QUAT_NORM_TOL}": bool(np.all(np.abs(norms - 1) <= QUAT_NORM_TOL)),
    }
    stats = dict(n_poses=len(gt), first_idx=int(idx[0]), last_idx=int(idx[-1]),
                 max_quat_norm_dev=float(np.abs(norms - 1).max()))
    return gt.assign(frame_idx=gt["frame_idx"].round().astype(int)), checks, stats


def check_image_index(seq):
    img = io.load_img_index(seq)
    on_disk = {p.name for p in io.img_dir(seq).iterdir() if p.suffix == ".png"}
    checks = {
        "frame_id unique": not img["frame_id"].duplicated().any(),
        "timestamps strictly increasing": bool(np.all(np.diff(img["timestamp_ns"].to_numpy()) > 0)),
        "every CSV row has its PNG": set(img["frame_id"]) <= on_disk,
        "every PNG has a CSV row": on_disk <= set(img["frame_id"]),
    }
    return img, checks


def main():
    io.OUT.mkdir(parents=True, exist_ok=True)
    conv_path = io.OUT / "convention.json"
    conv = json.load(open(conv_path)) if conv_path.exists() else {"verified": False}
    convention_ok = conv.get("verified") and conv.get("adopted", "").startswith("H1")

    report = {"convention": {"verified": bool(convention_ok), "adopted": conv.get("adopted")},
              "thresholds": {"max_step_trans_m": MAX_STEP_TRANS_M, "max_step_rot_deg": MAX_STEP_ROT_DEG},
              "sequences": {}}
    manifest, seg_rows, gap_rows, pair_rows, status_rows = [], [], [], [], []
    all_ok = bool(convention_ok)

    for seq in io.SEQUENCES:
        for p in (io.gt_path(seq), io.img_csv_path(seq)):
            manifest.append(dict(file=str(p.relative_to(io.ROOT)), sha256=io.sha256(p)))
        img, img_checks = check_image_index(seq)
        gt, gt_checks, gt_stats = check_gt_file(seq, len(img))

        # Rule 12: every label -> exactly one image; unlabelled images are allowed.
        gt["frame_id"] = gt["frame_idx"].map(io.frame_id_for)
        hits = gt["frame_id"].map(img["frame_id"].value_counts()).fillna(0).astype(int)
        unmatched_labels = gt.loc[hits != 1, "frame_idx"].tolist()
        match_checks = {"every label matches exactly one image": len(unmatched_labels) == 0}
        gt = gt.merge(img, on="frame_id", how="left", validate="one_to_one")

        # Rule 6: segments and gaps.
        idx = gt["frame_idx"].to_numpy()
        gt["segment"] = io.segments(idx)
        for s, g in gt.groupby("segment"):
            seg_rows.append(dict(seq=seq, segment=int(s), first_frame=int(g.frame_idx.iloc[0]),
                                 last_frame=int(g.frame_idx.iloc[-1]), n_keyframes=len(g), n_pairs=len(g) - 1,
                                 duration_s=float(g.t_sec.iloc[-1] - g.t_sec.iloc[0])))
        for k in np.where(np.diff(idx) != io.KEYFRAME_STRIDE)[0]:
            gap_rows.append(dict(seq=seq, last_labelled_before=int(idx[k]), first_labelled_after=int(idx[k + 1]),
                                 frame_step=int(idx[k + 1] - idx[k]),
                                 missing_keyframes=int((idx[k + 1] - idx[k]) // io.KEYFRAME_STRIDE - 1)))

        # Rules 5 and 7: relative motion between consecutive keyframes of a segment,
        # T_rel = T_wa^-1 T_wb (camera-to-world, verified in convention.json).
        T = io.poses_to_matrices(gt, scalar_last=True)
        same = gt["segment"].to_numpy()[1:] == gt["segment"].to_numpy()[:-1]
        a = np.where(same)[0]
        T_rel = io.invert(T[a]) @ T[a + 1]
        rotvec = Rotation.from_matrix(T_rel[:, :3, :3]).as_rotvec()
        trans = T_rel[:, :3, 3]
        dt = (gt["timestamp_ns"].to_numpy()[a + 1] - gt["timestamp_ns"].to_numpy()[a]) / 1e9
        pairs = pd.DataFrame(dict(
            seq=seq, segment=gt["segment"].to_numpy()[a],
            frame_a=idx[a], frame_b=idx[a + 1],
            timestamp_a_ns=gt["timestamp_ns"].to_numpy()[a], timestamp_b_ns=gt["timestamp_ns"].to_numpy()[a + 1],
            dt_s=dt, tx=trans[:, 0], ty=trans[:, 1], tz=trans[:, 2],
            rx=rotvec[:, 0], ry=rotvec[:, 1], rz=rotvec[:, 2],
            trans_m=np.linalg.norm(trans, axis=1), rot_deg=np.degrees(np.linalg.norm(rotvec, axis=1))))
        pairs["exceeds_threshold"] = (pairs.trans_m > MAX_STEP_TRANS_M) | (pairs.rot_deg > MAX_STEP_ROT_DEG)
        pair_rows.append(pairs)
        exceed = pairs[pairs.exceeds_threshold]
        step_checks = {"no valid step exceeds the diagnostic thresholds": exceed.empty}

        # Rule 9 and image label status.
        labelled = set(gt["frame_id"])
        last = idx[-1]
        gap_spans = [(r["last_labelled_before"], r["first_labelled_after"]) for r in gap_rows if r["seq"] == seq]
        for f, ts in zip(img["frame_id"], img["timestamp_ns"]):
            n = int(f[5:11])
            if f in labelled:
                cat = "labelled keyframe"
            elif n > last:
                cat = "unlabelled: tail after last pose"
            elif any(lo < n < hi for lo, hi in gap_spans):
                cat = "unlabelled: inside ground-truth gap"
            else:
                cat = "unlabelled: between keyframes"
            status_rows.append(dict(seq=seq, frame_id=f, timestamp_ns=ts, status=cat))

        # Rule 3 diagnostic (not proof): mean step direction in the camera frame.
        mean_dir = trans.mean(0) / np.linalg.norm(trans.mean(0))

        checks = {**gt_checks, **img_checks, **match_checks, **step_checks}
        ok = all(checks.values())
        all_ok &= ok
        report["sequences"][seq] = dict(
            passed=ok, checks=checks, ground_truth=gt_stats, n_images=len(img),
            unmatched_labels=unmatched_labels, n_unlabelled_images=len(img) - len(labelled),
            n_tail_frames=int(len(img) - 1 - last), n_segments=int(gt["segment"].max() + 1),
            n_valid_pairs=len(pairs),
            keyframe_interval_ms=dict(median=float(np.median(dt) * 1e3), min=float(dt.min() * 1e3),
                                      max=float(dt.max() * 1e3), p1=float(np.percentile(dt, 1) * 1e3),
                                      p99=float(np.percentile(dt, 99) * 1e3)),
            step_trans_m=dict(median=float(pairs.trans_m.median()), max=float(pairs.trans_m.max())),
            step_rot_deg=dict(median=float(pairs.rot_deg.median()), max=float(pairs.rot_deg.max())),
            exceeding_steps=exceed[["frame_a", "frame_b", "trans_m", "rot_deg"]].to_dict("records"),
            diagnostic_mean_step_direction_camera_frame=mean_dir.round(3).tolist(),
        )
        print(f"seq{seq:02d}: {'PASS' if ok else 'FAIL'}  pairs={len(pairs)}  segments={gt['segment'].max() + 1}  "
              f"dt median {np.median(dt) * 1e3:.1f} ms [{dt.min() * 1e3:.1f}, {dt.max() * 1e3:.1f}]  "
              f"exceeding={len(exceed)}  mean dir {mean_dir.round(2)}", flush=True)
        if not ok:
            print("   failed:", [k for k, v in checks.items() if not v])

    all_pairs = pd.concat(pair_rows, ignore_index=True)
    dt_all = all_pairs.dt_s.to_numpy() * 1e3
    report["all_keyframe_interval_ms"] = dict(median=float(np.median(dt_all)), min=float(dt_all.min()),
                                              max=float(dt_all.max()))
    report["n_valid_pairs"] = len(all_pairs)
    report["exceeding_steps_total"] = int(all_pairs.exceeds_threshold.sum())
    report["passed"] = bool(all_ok)

    pd.DataFrame(manifest).to_csv(io.OUT / "input_manifest.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(io.OUT / "segments.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(io.OUT / "gaps.csv", index=False)
    pd.DataFrame(status_rows).to_csv(io.OUT / "image_label_status.csv", index=False)
    all_pairs[all_pairs.exceeds_threshold].to_csv(io.OUT / "exceeding_steps.csv", index=False)
    json.dump(report, open(io.OUT / "checks.json", "w"), indent=2, default=int)
    if all_ok:
        all_pairs.drop(columns="exceeds_threshold").to_csv(io.OUT / "pairs.csv", index=False)
        print(f"ALL CHECKS PASSED: {len(all_pairs)} valid pairs written")
    else:
        (io.OUT / "pairs.csv").unlink(missing_ok=True)
        print("VALIDATION FAILED: pairs.csv not written" + ("" if convention_ok else " (pose convention not verified)"))
        sys.exit(1)


if __name__ == "__main__":
    main()
