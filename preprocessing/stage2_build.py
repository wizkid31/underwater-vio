"""Stage 2: write corrected keyframes, intrinsics, quality flags and windows.

Refuses to run unless stage 1 passed and its input files are unchanged. Applies one
deterministic geometric pipeline (stage2_geometry) to every labelled keyframe of all
seven sequences; the final test sequences go through exactly the same code and
settings, which were fixed without looking at them. Read-only on data/raw.

Outputs (data/processed/harbor/stage2/):
  images/seqXX/frameNNNNNN.png  corrected 320x256 grayscale keyframes
  intrinsics.json               camera model of the stored images
  flags.csv                     per-keyframe metrics and flags (frozen thresholds)
  windows.csv                   11-keyframe windows (10 consecutive targets each)
  window_counts.csv, folds.csv  counts per sequence and per cross-validation fold
  outputs_sha256.csv            checksums of every stored image
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd

import harbor_io as io
import stage2_config as cfg
import stage2_geometry as geom
from stage2_frame_metrics import OUT


def require_stage1():
    checks = json.load(open(io.OUT / "checks.json"))
    if not checks["passed"]:
        sys.exit("stage 1 did not pass; stopping")
    for r in pd.read_csv(io.OUT / "input_manifest.csv").itertuples():
        if io.sha256(io.ROOT / r.file) != r.sha256:
            sys.exit(f"input changed since stage 1: {r.file}; stopping")


def make_flags(m):
    f = m.copy()
    f["low_texture"] = (f.sharpness < cfg.LOW_TEXTURE_MAX_SHARPNESS) | (f.contrast < cfg.LOW_TEXTURE_MAX_CONTRAST)
    f["glare"] = f.sat_fraction > cfg.GLARE_MAX_FRACTION
    for tag in ("frame", "key"):
        has = f[f"dmean_prev_{tag}"].notna()
        f[f"exposure_jump_{tag}"] = (f[f"dmean_prev_{tag}"] > cfg.EXPOSURE_JUMP_MEAN).where(has)
        f[f"near_dup_{tag}"] = (f[f"diff_prev_{tag}"] < cfg.NEAR_DUP_MEAN_ABS_DIFF).where(has)
    f["low_texture_or_glare"] = f.low_texture | f.glare
    return f


def make_windows(segments, flags, pairs):
    bad = flags.set_index(["seq", "frame"])["low_texture_or_glare"]
    glare = flags.set_index(["seq", "frame"])["glare"]
    pair_set = set(zip(pairs.seq, pairs.frame_a, pairs.frame_b))
    rows = []
    for s in segments.itertuples():
        frames = list(range(s.first_frame, s.last_frame + 1, io.KEYFRAME_STRIDE))
        last_start = len(frames) - cfg.WINDOW_KEYFRAMES
        for start in range(0, last_start + 1, cfg.WINDOW_STRIDE_STEPS):
            w = frames[start:start + cfg.WINDOW_KEYFRAMES]
            # Every target must be a validated pair of consecutive keyframes in this segment.
            if not all((s.seq, a, b) in pair_set for a, b in zip(w[:-1], w[1:])):
                sys.exit(f"window seq{s.seq} start {w[0]} uses a pair missing from pairs.csv; stopping")
            n_bad = int(sum(bad[(s.seq, f)] for f in w))
            n_glare = int(sum(glare[(s.seq, f)] for f in w))
            rows.append(dict(seq=s.seq, segment=s.segment, first_frame=w[0], last_frame=w[-1],
                             frames=" ".join(map(str, w)), n_low_texture_or_glare=n_bad, n_glare=n_glare,
                             used_for_training=True,
                             # Traceability only: what the originally approved filters would have kept.
                             kept_by_original_filter=n_bad / len(w) <= cfg.ORIGINAL_FILTER_MAX_FRACTION,
                             kept_by_glare_only_filter=n_glare / len(w) <= cfg.ORIGINAL_FILTER_MAX_FRACTION))
    return pd.DataFrame(rows)


def coverage(windows, pairs):
    covered = set()
    for w in windows.itertuples():
        f = list(map(int, w.frames.split()))
        covered |= {(w.seq, a) for a in f[:-1]}
    return pairs.assign(in_window=[(s, a) in covered for s, a in zip(pairs.seq, pairs.frame_a)])


def main():
    require_stage1()
    geo = geom.build()
    if geom.invalid_fraction(geo) > 0:
        sys.exit("lens correction leaves invalid pixels; stopping")
    json.dump(geom.intrinsics_record(geo), open(OUT / "intrinsics.json", "w"), indent=2)

    metrics = pd.read_csv(OUT / "frame_metrics.csv")
    segments = pd.read_csv(io.OUT / "segments.csv")
    pairs = pd.read_csv(io.OUT / "pairs.csv")
    if len(metrics) != len(pairs) + len(segments):
        sys.exit("keyframe count does not match pairs + segments; stopping")

    # Corrected keyframes.
    sums = []
    for r in metrics.itertuples():
        d = OUT / "images" / f"seq{r.seq:02d}"
        d.mkdir(parents=True, exist_ok=True)
        raw = cv2.imread(str(io.img_dir(r.seq) / io.frame_id_for(r.frame)), cv2.IMREAD_GRAYSCALE)
        path = d / io.frame_id_for(r.frame)
        cv2.imwrite(str(path), geom.apply(raw, geo))
        sums.append(dict(file=str(path.relative_to(OUT)), sha256=io.sha256(path)))
    pd.DataFrame(sums).to_csv(OUT / "outputs_sha256.csv", index=False)

    flags = make_flags(metrics)
    flags.to_csv(OUT / "flags.csv", index=False)
    windows = make_windows(segments, flags, pairs)
    windows.to_csv(OUT / "windows.csv", index=False)
    cov = coverage(windows, pairs)

    counts = []
    for seq in io.SEQUENCES:
        w = windows[windows.seq == seq]
        c = cov[cov.seq == seq]
        counts.append(dict(seq=seq, role="test" if seq in cfg.TEST_SEQUENCES else "development",
                           keyframes=int((flags.seq == seq).sum()), valid_pairs=len(c), segments=int((segments.seq == seq).sum()),
                           windows_geometric=len(w), windows_training=int(w.used_for_training.sum()),
                           windows_kept_by_original_filter=int(w.kept_by_original_filter.sum()),
                           windows_kept_by_glare_only_filter=int(w.kept_by_glare_only_filter.sum()),
                           windows_evaluation=len(w), pairs_in_some_window=int(c.in_window.sum()),
                           pairs_outside_windows=int((~c.in_window).sum()),
                           flag_low_texture=int(flags[flags.seq == seq].low_texture.sum()),
                           flag_glare=int(flags[flags.seq == seq].glare.sum()),
                           flag_exposure_jump_key=int(flags[flags.seq == seq].exposure_jump_key.fillna(False).sum()),
                           flag_near_dup_key=int(flags[flags.seq == seq].near_dup_key.fillna(False).sum())))
    counts = pd.DataFrame(counts)
    counts.to_csv(OUT / "window_counts.csv", index=False)

    folds = []
    for held in cfg.DEV_SEQUENCES:
        train = [s for s in cfg.DEV_SEQUENCES if s != held]
        tw = windows[windows.seq.isin(train)]
        n_eval = int((windows.seq == held).sum())
        folds.append(dict(held_out=held, train_sequences=" ".join(map(str, train)),
                          train_windows=int(tw.used_for_training.sum()),
                          eval_windows=n_eval, eval_pairs=int((pairs.seq == held).sum()),
                          below_warning=n_eval < cfg.MIN_EVAL_WINDOWS_WARNING))
    folds = pd.DataFrame(folds)
    folds.to_csv(OUT / "folds.csv", index=False)

    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    print(folds.to_string(index=False))
    if folds.below_warning.any() or (counts.windows_evaluation < cfg.MIN_EVAL_WINDOWS_WARNING).any():
        print("WARNING: a sequence has fewer evaluation windows than", cfg.MIN_EVAL_WINDOWS_WARNING)


if __name__ == "__main__":
    main()
