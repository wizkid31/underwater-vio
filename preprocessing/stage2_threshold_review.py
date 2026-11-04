"""Stage 2: review the frame-quality thresholds on the development sequences only.

Reads frame_metrics.csv, keeps seq01, 02, 04, 05, 07 (the final test sequences are
dropped before anything is computed), and writes:
  threshold_review.json  distributions, flag counts, sensitivity to +/-25% thresholds
  review_<flag>.png      sample keyframes just below and just above each threshold
"""
import json

import cv2
import numpy as np
import pandas as pd

import harbor_io as io
import stage2_config as cfg
from stage2_frame_metrics import OUT

SAMPLES = 6


def flag_counts(dev, sharp, contrast, sat, dmean, diff):
    return {
        "low_texture": int(((dev.sharpness < sharp) | (dev.contrast < contrast)).sum()),
        "glare": int((dev.sat_fraction > sat).sum()),
        "exposure_jump_prev_frame": int((dev.dmean_prev_frame > dmean).sum()),
        "near_dup_prev_key": int((dev.diff_prev_key < diff).sum()),
    }


def sheet(dev, col, thr, name, rng):
    lo = dev[(dev[col] < thr) & (dev[col] >= thr * 0.75)]
    hi = dev[(dev[col] >= thr) & (dev[col] < thr * 1.25)]
    tiles = []
    for part, label in ((lo, "below"), (hi, "above")):
        pick = part.sample(min(SAMPLES, len(part)), random_state=rng) if len(part) else part
        for r in pick.itertuples():
            img = cv2.imread(str(io.img_dir(r.seq) / io.frame_id_for(r.frame)), cv2.IMREAD_GRAYSCALE)
            img = cv2.cvtColor(cv2.resize(img, (240, 192)), cv2.COLOR_GRAY2BGR)
            cv2.putText(img, f"{label} s{r.seq} f{r.frame} {getattr(r, col):.2f}", (3, 14), 0, 0.42, (0, 255, 255), 1)
            tiles.append(img)
        while len(tiles) % SAMPLES:
            tiles.append(np.zeros((192, 240, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + SAMPLES]) for i in range(0, len(tiles), SAMPLES)]
    cv2.imwrite(str(OUT / f"review_{name}.png"), np.vstack(rows))
    return dict(n_within_25pct_below=len(lo), n_within_25pct_above=len(hi))


def main():
    m = pd.read_csv(OUT / "frame_metrics.csv")
    dev = m[m.seq.isin(cfg.DEV_SEQUENCES)].reset_index(drop=True)
    assert not dev.seq.isin(cfg.TEST_SEQUENCES).any()
    base = (cfg.LOW_TEXTURE_MAX_SHARPNESS, cfg.LOW_TEXTURE_MAX_CONTRAST, cfg.GLARE_MAX_FRACTION,
            cfg.EXPOSURE_JUMP_MEAN, cfg.NEAR_DUP_MEAN_ABS_DIFF)
    cols = ["sharpness", "contrast", "sat_fraction", "dmean_prev_frame", "diff_prev_key"]
    review = {
        "sequences_used": list(cfg.DEV_SEQUENCES), "n_keyframes": len(dev),
        "quantiles": {c: {q: float(dev[c].quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)} for c in cols},
        "flag_counts_at_threshold": flag_counts(dev, *base),
        "flag_counts_lenient_x0.75": flag_counts(dev, base[0] * 0.75, base[1] * 0.75, base[2] * 1.25, base[3] * 1.25, base[4] * 0.75),
        "flag_counts_strict_x1.25": flag_counts(dev, base[0] * 1.25, base[1] * 1.25, base[2] * 0.75, base[3] * 0.75, base[4] * 1.25),
        "per_sequence_at_threshold": {int(s): flag_counts(g, *base) for s, g in dev.groupby("seq")},
    }
    rng = 0
    review["near_threshold"] = {
        "sharpness": sheet(dev, "sharpness", cfg.LOW_TEXTURE_MAX_SHARPNESS, "sharpness", rng),
        "contrast": sheet(dev, "contrast", cfg.LOW_TEXTURE_MAX_CONTRAST, "contrast", rng),
        "glare": sheet(dev, "sat_fraction", cfg.GLARE_MAX_FRACTION, "glare", rng),
        "exposure_jump": sheet(dev, "dmean_prev_frame", cfg.EXPOSURE_JUMP_MEAN, "exposure", rng),
    }
    json.dump(review, open(OUT / "threshold_review.json", "w"), indent=2)
    print(json.dumps({k: review[k] for k in ("n_keyframes", "flag_counts_at_threshold", "flag_counts_lenient_x0.75",
                                             "flag_counts_strict_x1.25", "per_sequence_at_threshold", "near_threshold")}, indent=1))
    for c in cols:
        print(c, {q: round(v, 3) for q, v in review["quantiles"][c].items()})


if __name__ == "__main__":
    main()
