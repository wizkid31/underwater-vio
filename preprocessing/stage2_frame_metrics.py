"""Stage 2: raw image-quality metrics for every labelled keyframe (no thresholds here).

For each keyframe k, measured on the raw image:
  sharpness (Laplacian variance), contrast (std), mean, saturated fraction;
  change to the previous frame (k-1) and to the previous keyframe (k-5):
  mean-brightness change and mean |difference| on a thumbnail.
The k-5 comparison is only defined when k-5 is a labelled keyframe in the same
segment; otherwise it is left empty and the reason recorded.

Writes frame_metrics.csv. Read-only on data/raw.
"""
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import harbor_io as io
import stage2_config as cfg

OUT = io.ROOT / "data" / "processed" / "harbor" / "stage2"


def _read(seq, n):
    return cv2.imread(str(io.img_dir(seq) / io.frame_id_for(n)), cv2.IMREAD_GRAYSCALE)


def _thumb(img):
    return cv2.resize(img, cfg.THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def metrics(args):
    seq, n, prev_key = args
    img = _read(seq, n)
    row = dict(seq=seq, frame=n, sharpness=float(cv2.Laplacian(img, cv2.CV_64F).var()),
               contrast=float(img.std()), mean=float(img.mean()),
               sat_fraction=float((img >= cfg.GLARE_SAT_LEVEL).mean()))
    th = _thumb(img)
    for tag, p in (("prev_frame", n - 1 if n > 0 else None), ("prev_key", prev_key)):
        if p is None:
            row[f"dmean_{tag}"] = np.nan
            row[f"diff_{tag}"] = np.nan
            continue
        q = _read(seq, p)
        row[f"dmean_{tag}"] = float(abs(img.mean() - q.mean()))
        row[f"diff_{tag}"] = float(np.abs(th - _thumb(q)).mean())
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(io.OUT / "segments.csv")
    jobs, notes = [], []
    for s in seg.itertuples():
        frames = list(range(s.first_frame, s.last_frame + 1, io.KEYFRAME_STRIDE))
        for i, n in enumerate(frames):
            prev_key = frames[i - 1] if i > 0 else None
            jobs.append((s.seq, n, prev_key))
            notes.append(dict(seq=s.seq, frame=n, segment=s.segment,
                              prev_frame_note="none (first image)" if n == 0 else "available",
                              prev_key_note="available" if i > 0 else
                              ("none (first keyframe of sequence)" if s.segment == 0 else
                               "none (previous keyframe is across a ground-truth gap)")))
    with Pool(8) as pool:
        rows = pool.map(metrics, jobs, chunksize=32)
    df = pd.DataFrame(notes).merge(pd.DataFrame(rows), on=["seq", "frame"], validate="one_to_one")
    df.to_csv(OUT / "frame_metrics.csv", index=False)
    print(f"{len(df)} keyframes; prev_key unavailable for {(df.prev_key_note != 'available').sum()}")


if __name__ == "__main__":
    main()
