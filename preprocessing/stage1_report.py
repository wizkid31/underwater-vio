"""Assemble STAGE1_REPORT.md from the stage-1 outputs.

Run order (from this folder):
    python stage1_convention.py   # rule 3, image-based pose-convention test
    python stage1_checks.py       # rules 1-13, writes pairs.csv only if all checks pass
    python stage1_scale.py        # rule 29, scale evidence (pressure used for validation only)
    python stage1_report.py
"""
import json

import pandas as pd

import harbor_io as io


def table(df, floatfmt=3):
    df = df.copy()
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].round(floatfmt)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    checks = json.load(open(io.OUT / "checks.json"))
    conv = json.load(open(io.OUT / "convention.json"))
    status = pd.read_csv(io.OUT / "image_label_status.csv")
    segs = pd.read_csv(io.OUT / "segments.csv")
    gaps = pd.read_csv(io.OUT / "gaps.csv")
    exceed = pd.read_csv(io.OUT / "exceeding_steps.csv")
    speed = pd.read_csv(io.OUT / "scale_speed.csv")
    psan = pd.read_csv(io.OUT / "scale_pressure_sanity.csv")
    pfit = pd.read_csv(io.OUT / "scale_pressure_fit.csv")
    board = pd.read_csv(io.OUT / "scale_board_summary.csv")
    runs = pd.read_csv(io.OUT / "scale_board_runs.csv")
    aniso = pd.read_csv(io.OUT / "scale_anisotropy.csv")

    out = ["# Stage 1 report: Harbor ground truth, matching and scale", "",
           f"**Rules 1-13 checks:** {'PASSED' if checks['passed'] else 'FAILED'}  ",
           f"**Pose convention (rule 3):** {'verified' if conv['verified'] else 'NOT verified'}: {conv['adopted']}  ",
           f"**Valid relative-pose pairs:** {checks['n_valid_pairs']} (in `pairs.csv`)  ",
           f"**Steps over diagnostic thresholds:** {checks['exceeding_steps_total']}  ",
           "**Scale:** see `SCALE_INVESTIGATION.md`", ""]

    out += ["## 1. Ground-truth validation (rules 1-4)", ""]
    rows = []
    for s, r in checks["sequences"].items():
        rows.append(dict(seq=s, passed=r["passed"], poses=r["ground_truth"]["n_poses"],
                         first_idx=r["ground_truth"]["first_idx"], last_idx=r["ground_truth"]["last_idx"],
                         max_quat_norm_dev=f"{r['ground_truth']['max_quat_norm_dev']:.1e}",
                         failed_checks=", ".join(k for k, v in r["checks"].items() if not v) or "none"))
    out += [table(pd.DataFrame(rows)), "", "Checks run per sequence: " +
            "; ".join(next(iter(checks["sequences"].values()))["checks"].keys()) + ".", ""]

    out += ["## 2. Pose convention (rule 3)", "",
            f"Tested on {conv['n_pairs']} image pairs (20 frames apart, inside one segment). The rotation and direction "
            "of travel estimated from the images alone were compared with each candidate reading of the pose files.", ""]
    hyp = pd.DataFrame([dict(reading=k, median_rot_err_deg=v["median_rot_err_deg"], median_dir_err_deg=v["median_dir_err_deg"])
                        for k, v in conv["hypotheses"].items()]).sort_values("median_rot_err_deg")
    out += [table(hyp, 2), "", "Acceptance checks: " + "; ".join(f"{k}: {v}" for k, v in conv["checks"].items()) + ".", ""]
    diag = pd.DataFrame([dict(seq=s, mean_step_direction_camera_frame=r["diagnostic_mean_step_direction_camera_frame"])
                         for s, r in checks["sequences"].items()])
    out += ["Diagnostic only (not proof): average step direction in the camera frame. It is mostly along -y, "
            "except seq04, where it is mostly along +z (the optical axis).", "", table(diag), ""]

    out += ["## 3. Image-to-pose matching (rules 10-12)", ""]
    m = status.groupby(["seq", "status"]).size().unstack(fill_value=0).reset_index()
    out += [table(m), "",
            "Unmatched labels (labels without exactly one image): " +
            ", ".join(f"seq{s}: {len(r['unmatched_labels'])}" for s, r in checks["sequences"].items()) +
            ". Unlabelled images are expected and allowed; per-frame status is in `image_label_status.csv`.", ""]

    out += ["## 4. Segments, gaps and valid pairs (rules 5-6, 9)", "", "Gaps:", "", table(gaps), "",
            "Segments:", "", table(segs), ""]

    out += ["## 5. Keyframe time intervals (rule 13)", ""]
    ki = pd.DataFrame([dict(seq=s, **{k: round(v, 1) for k, v in r["keyframe_interval_ms"].items()})
                       for s, r in checks["sequences"].items()])
    a = checks["all_keyframe_interval_ms"]
    out += [table(ki), "", f"All sequences: median {a['median']:.1f} ms, range {a['min']:.1f}-{a['max']:.1f} ms "
            f"(4.0 Hz). An 11-keyframe window spans about {10 * a['median'] / 1000:.2f} s.", ""]

    out += ["## 6. Steps over diagnostic thresholds (rule 7)", "",
            f"Thresholds ({checks['thresholds']['max_step_trans_m']} m, {checks['thresholds']['max_step_rot_deg']} deg) "
            "were applied to every valid 5-frame relative pose inside a segment. Gap-crossing steps are not pairs and are "
            "listed under gaps instead.", ""]
    st = pd.DataFrame([dict(seq=s, median_trans_m=r["step_trans_m"]["median"], max_trans_m=r["step_trans_m"]["max"],
                            median_rot_deg=r["step_rot_deg"]["median"], max_rot_deg=r["step_rot_deg"]["max"],
                            exceeding=len(r["exceeding_steps"])) for s, r in checks["sequences"].items()])
    out += [table(st), "", "Offending steps: " + ("none." if exceed.empty else "see `exceeding_steps.csv`."), ""]

    out += ["## 7. Scale evidence tables", "", "Speed (m/s per ground-truth unit):", "", table(speed), "",
            "Pressure sanity checks:", "", table(psan), "",
            "Pressure fit `depth = a + g . p` (|g| about 1 if the vertical is metric):", "",
            table(pfit.drop(columns=["lag_at_search_edge"])), "",
            "Board runs (triangulated from ground-truth poses):", "", table(runs), "",
            "Board summary (quality-passing runs, median per sequence):", "", table(board), "",
            "Anisotropy (best factor k on the camera-z part of the translation; 1 = isotropic):", "",
            table(aniso), ""]

    (io.OUT / "STAGE1_REPORT.md").write_text("\n".join(out))
    print("wrote", io.OUT / "STAGE1_REPORT.md")


if __name__ == "__main__":
    main()
