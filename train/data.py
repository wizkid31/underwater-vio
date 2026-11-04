"""Window data for training and evaluation (stage 3). Read-only on all stage-1/2 outputs.

Images: stored 320x256 keyframes from stage 2, preloaded as uint8 (about 0.5 GB).
Targets: stage-1 relative motions [tx, ty, tz, rx, ry, rz] for keyframe k -> k+5.

Training: each epoch uses one of the two non-overlapping halves of every segment's
windows (even or odd window index, chosen at random per segment), so each step is seen
about once per epoch. Evaluation windows follow DESIGN_CHECK.md section 6.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
import stage2_config as cfg  # noqa: E402

STAGE1 = ROOT / "data" / "processed" / "harbor" / "stage1"
STAGE2 = ROOT / "data" / "processed" / "harbor" / "stage2"
TARGETS = ["tx", "ty", "tz", "rx", "ry", "rz"]


def load_images(seqs, clahe=False):
    """{(seq, frame): uint8 image}. CLAHE (variant only) is applied to the stored image, once."""
    flags = pd.read_csv(STAGE2 / "flags.csv")
    op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
    out = {}
    for r in flags[flags.seq.isin(seqs)].itertuples():
        img = cv2.imread(str(STAGE2 / "images" / f"seq{r.seq:02d}" / f"frame{r.frame:06d}.png"), cv2.IMREAD_GRAYSCALE)
        out[(r.seq, r.frame)] = op.apply(img) if op is not None else img
    return out


def load_targets():
    p = pd.read_csv(STAGE1 / "pairs.csv")
    return {(s, a): np.array(v, dtype=np.float64) for s, a, v in zip(p.seq, p.frame_a, p[TARGETS].to_numpy())}


def standardisation(targets, seqs):
    """Mean and std of the 6 targets over all valid pairs of the training sequences."""
    v = np.stack([t for (s, _), t in targets.items() if s in seqs])
    return v.mean(0), v.std(0)


def windows_for(seqs):
    w = pd.read_csv(STAGE2 / "windows.csv")
    w = w[w.seq.isin(seqs) & w.used_for_training].copy()
    w["frames"] = w.frames.map(lambda s: list(map(int, s.split())))
    return w


def epoch_windows(windows, rng):
    """Random half per segment: even- or odd-indexed windows (non-overlapping, stride 10 steps)."""
    keep = []
    for _, g in windows.groupby(["seq", "segment"]):
        parity = rng.integers(2)
        keep += [r for i, r in enumerate(g.itertuples()) if i % 2 == parity]
    order = rng.permutation(len(keep))
    return [keep[i] for i in order]


def reverse_target(t):
    """Target of the reversed step b -> a: inverse of (R, t) is (R^T, -R^T t); rotvec flips sign."""
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(t[3:]).as_matrix()
    return np.concatenate([-(R.T @ t[:3]), -t[3:]])


def make_batch(rows, images, targets, mean, std, device, reverse_mask=None):
    """Stack windows into (B, T, 1, H, W) in [0, 1] and standardised (B, T-1, 6) targets."""
    x, y = [], []
    for i, r in enumerate(rows):
        f = list(r.frames)
        t = [targets[(r.seq, a)] for a in f[:-1]]
        if reverse_mask is not None and reverse_mask[i]:
            f = f[::-1]
            t = [reverse_target(v) for v in t[::-1]]
        x.append(np.stack([images[(r.seq, k)] for k in f]))
        y.append((np.stack(t) - mean) / std)
    x = torch.from_numpy(np.stack(x)).to(device).float().unsqueeze(2) / 255.0
    return x, torch.from_numpy(np.stack(y)).float().to(device)


def photometric(x, gen):
    """Training augmentation (rule 26), independent per frame: gamma, contrast, brightness."""
    B, T = x.shape[:2]
    shape = (B, T, 1, 1, 1)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(shape, generator=gen, device="cpu").to(x.device)
    x = x.clamp(1e-6, 1) ** u(0.8, 1.2)
    m = x.mean(dim=(3, 4), keepdim=True)
    x = (x - m) * u(0.8, 1.2) + m
    return (x * u(0.8, 1.2)).clamp(0, 1)


def eval_windows(seq):
    """Evaluation windows for one held-out sequence (DESIGN_CHECK.md section 6).

    Regular windows from windows.csv, plus one window ending at each segment's last
    keyframe, plus one shorter window for each segment with 2-10 keyframes.
    """
    seg = pd.read_csv(STAGE1 / "segments.csv")
    w = pd.read_csv(STAGE2 / "windows.csv")
    out = []
    for s in seg[seg.seq == seq].itertuples():
        frames = list(range(s.first_frame, s.last_frame + 1, 5))
        if len(frames) < 2:
            continue
        if len(frames) < cfg.WINDOW_KEYFRAMES:
            out.append(frames)
            continue
        out += [list(map(int, f.split())) for f in w[(w.seq == seq) & (w.segment == s.segment)].frames]
        out.append(frames[-cfg.WINDOW_KEYFRAMES:])
    return out
