"""Assemble preprocessing_manifest.json and STAGE2_REPORT.md from the stage-2 outputs.

Run order (from this folder, after stage 1):
    python stage2_frame_metrics.py     # raw metrics per keyframe, no thresholds
    python stage2_threshold_review.py  # development sequences only
    python stage2_geometry_check.py    # development sequences only
    python stage2_build.py             # images, intrinsics, flags, windows, counts
    python stage2_report.py
"""
import json
from pathlib import Path

import pandas as pd

import harbor_io as io
import stage2_config as cfg
from stage1_report import table
from stage2_frame_metrics import OUT

CODE = ["harbor_io.py", "stage2_config.py", "stage2_frame_metrics.py", "stage2_threshold_review.py",
        "stage2_geometry.py", "stage2_geometry_check.py", "stage2_build.py", "stage2_report.py"]


def main():
    here = Path(__file__).parent
    config = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items() if k.isupper()}
    review = json.load(open(OUT / "threshold_review.json"))
    geo = json.load(open(OUT / "geometry_check.json"))
    intr = json.load(open(OUT / "intrinsics.json"))
    counts = pd.read_csv(OUT / "window_counts.csv")
    folds = pd.read_csv(OUT / "folds.csv")

    manifest = dict(
        stage="2",
        inputs=dict(stage1_checks_passed=json.load(open(io.OUT / "checks.json"))["passed"],
                    stage1_input_manifest="data/processed/harbor/stage1/input_manifest.csv (re-verified by stage2_build.py)",
                    ground_truth="new_harbor_colmap_traj_sequence_XX.txt, unmodified, not rescaled"),
        config=config,
        intrinsics_of_stored_images=intr["stored_images"],
        code_sha256={f: io.sha256(here / f) for f in CODE},
        outputs=dict(images=int(len(pd.read_csv(OUT / "outputs_sha256.csv"))), image_checksums="outputs_sha256.csv",
                     flags="flags.csv", windows="windows.csv", window_counts="window_counts.csv", folds="folds.csv"),
        not_stored=["CLAHE variant (computed from stored images when needed)", "augmentation",
                    "3-channel copy and ImageNet normalisation (fixed constants, applied in the data loader)"],
    )
    json.dump(manifest, open(OUT / "preprocessing_manifest.json", "w"), indent=2)

    tv = pd.DataFrame(geo["two_view"])
    out = [
        "# Stage 2 report: Harbor visual preprocessing", "",
        "**Status: complete. No model trained.** Original files unchanged; ground truth is the `new_` files, "
        "unmodified and not rescaled. The seq01 board discrepancy remains an unresolved scale concern "
        "(see `../stage1/SCALE_INVESTIGATION.md`); seq01 is kept with its original labels.", "",
        "## 1. Decisions", "",
        "| Item | Decision |", "|---|---|",
        "| Images stored | Labelled keyframes only (every 5th frame), all 7 sequences, one deterministic pipeline |",
        "| Geometry | Fisheye undistortion at 640x512 (balance 0, no invalid pixels), bilinear remap, area resize to 320x256, 8-bit grayscale PNG |",
        "| Not stored | CLAHE, augmentation, 3-channel copy, normalisation. These are applied later, never to already-processed images twice |",
        "| Normalisation | ImageNet fixed constants in the loader; any data-fitted statistic is fitted per fold on training data only |",
        "| Flags | Computed on raw images; exposure and near-duplicate flags against both the previous frame (k-1) and previous keyframe (k-5) |",
        "| Windows | 11 keyframes, 10 consecutive targets, stride 5 steps, inside one segment |",
        "| Test sequences | seq03, seq06: processed with the same code; not used for any threshold, geometry or setting choice |", "",
        "## 2. Threshold review (development sequences only)", "",
        f"Sequences {review['sequences_used']}, {review['n_keyframes']} keyframes. Thresholds were **kept unchanged**.", "",
        "| Flag | at threshold | thresholds 25% more lenient | thresholds 25% stricter |", "|---|---|---|---|",
    ]
    for k in review["flag_counts_at_threshold"]:
        out.append(f"| {k} | {review['flag_counts_at_threshold'][k]} | {review['flag_counts_lenient_x0.75'][k]} | "
                   f"{review['flag_counts_strict_x1.25'][k]} |")
    out += ["",
            "Findings from the near-threshold image sheets (`review_*.png`):",
            "- **Low texture (sharpness < 30 or contrast < 12; first named `featureless`, renamed after this review):** "
            "frames just below and just above the cut look alike: "
            "hazy or low-contrast seabed that still has visible texture. The cut sits in the middle of a continuum "
            "and is very sensitive: 3 / 220 / 711 flags for lenient / current / strict thresholds. Every labelled "
            "keyframe was registered by COLMAP, so truly empty open-water frames are already absent (they lie in "
            "the ground-truth gaps). In practice this flag marks *hazy* frames, mostly in seq01 (78 of 220).",
            "- **Glare (> 20% saturated):** frames on both sides show strong light hotspots; the cut is also arbitrary "
            "but rarely triggered (18 frames).",
            "- **Exposure jump:** only 1 frame-to-frame jump at labelled keyframes, but 25 keyframe-to-keyframe jumps "
            "(seq04, seq07, around glare). Both are stored.",
            "- **Near-duplicate:** none between consecutive keyframes; 103 against the immediately preceding frame "
            "(mostly seq01). At the model's 4 Hz rate there are no near-duplicate pairs.", "",
            "## 3. Lens-correction checks (development sequences only)", "",
            f"- Invalid (black) pixels after correction: {geo['invalid_pixel_fraction']:.0%}.",
            f"- Intrinsics round trip: board corners mapped from the raw image with the calibration land "
            f"{geo['round_trip_err_px_320_median']:.2f} px (median; 95th percentile "
            f"{geo['round_trip_err_px_320_p95']:.2f} px) from those detected in the stored image, over {geo['n_detections']} detections.",
            "- Two-view geometry against ground truth (100 pairs):", "", table(tv, 2), "",
            "  Corrected full-resolution images match the ground truth at least as well as the raw fisheye model, so "
            "the correction and intrinsics are right. The small loss at 320x256 comes from halving the resolution "
            "(fewer matched features).",
            f"- Edge straightness of the board: {geo['edge_rms_raw_px_median']:.2f} px raw vs "
            f"{geo['edge_rms_corrected_px_median']:.2f} px corrected. **Inconclusive:** the board spans about 80 px near "
            "the image centre, where distortion is small.",
            "- Visual before/after: `geometry_before_after.png`.", "",
            "Stored-image intrinsics (320x256, pinhole, zero distortion):", "",
            f"`fx={intr['stored_images']['K'][0][0]:.3f}, fy={intr['stored_images']['K'][1][1]:.3f}, "
            f"cx={intr['stored_images']['K'][0][2]:.3f}, cy={intr['stored_images']['K'][1][2]:.3f}` (full record in `intrinsics.json`).", "",
            "## 4. Window counts", "",
            "**Training uses every geometrically valid window** (`windows_training`). The two `kept_by_*` columns record, "
            "for traceability only, what the originally approved filter (at most 20% low-texture or glare keyframes) "
            "and a glare-only filter would have kept. Neither is applied.", "",
            table(counts), "",
            "Cross-validation folds (development sequences):", "", table(folds), "",
            f"No sequence or fold is below the {cfg.MIN_EVAL_WINDOWS_WARNING}-window warning. Pairs outside any window "
            "(segment tails shorter than a stride) stay available for per-step metrics.", "",
            "## 5. Decision on training-window filtering", "",
            "- **Decision:** train on all geometrically valid windows; keep the flags as information only.",
            "- **Why:** the low-texture flag marks hazy but textured frames, and its cut is arbitrary and very sensitive "
            "(section 2). The model must work in haze, so removing hazy windows would train it on clearer conditions "
            "than it is evaluated on. The filters also remove too little to be worth testing: across the 5 development "
            "sequences, glare-only removes "
            f"{int((counts.windows_geometric - counts.windows_kept_by_glare_only_filter)[counts.role == 'development'].sum())} of "
            f"{int(counts.windows_geometric[counts.role == 'development'].sum())} windows and the original filter "
            f"{int((counts.windows_geometric - counts.windows_kept_by_original_filter)[counts.role == 'development'].sum())}, "
            "below what 5 folds could resolve.",
            "- **Removed from the plan:** the filter comparison. The planned comparisons are baseline, CLAHE and time reversal.",
            "- **seq01:** its held-out evaluation is unfiltered either way. The decision only affects how much haze the "
            "model sees in training in the other folds.", "",
            "## 6. Per-flag error breakdown (planned, for cross-validation)", "",
            "Diagnostic only, on the 5 development folds; seq03 and seq06 stay untouched until the final evaluation.", "",
            "- **Unit:** each step (keyframe k to k+5), labelled by its two frames, not by whole windows.",
            "- **Groups that don't overlap:** *clean* (neither frame flagged), *low-texture only*, *glare only*, *both*. "
            "Every step is in exactly one group.",
            "- **Reported per held-out sequence and group:** number of steps, translation and rotation error, with 95% "
            "confidence intervals from a block bootstrap (blocks of consecutive steps, because neighbouring steps are "
            "correlated).",
            "- **Expected limit:** the development sequences have only 18 glare keyframes (seq04 and seq07), so the glare "
            "groups will likely be too small to support conclusions; this will be stated rather than over-read.", "",
            "## 7. For the next checkpoint", "",
            "1. Model design: CNN backbone, how frames are paired, LSTM size.",
            "2. Compute budget for 5 folds x (baseline, CLAHE, time reversal).",
            "3. Scale diagnostics for seq01 as agreed (best-fit scale s with s x prediction ~ ground truth; s > 1 "
            "means predictions too small; reported with confidence intervals, direction errors, clean-subset results "
            "and the other folds; not treated as proof of label error). Kept separate from the per-flag breakdown.", ""]
    (OUT / "STAGE2_REPORT.md").write_text("\n".join(out))
    print("wrote", OUT / "STAGE2_REPORT.md", "and preprocessing_manifest.json")


if __name__ == "__main__":
    main()
