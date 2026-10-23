"""
Data loading for the underwater VIO project.

Reads the files made by preprocess.py:
    data/processed/seqNN.npz         pairs, IMU windows, depth change, labels, ground truth
    data/processed/seqNN_frames.npy  all frames (uint8, 128x160)

A training sample = (two frames, IMU window, depth change) -> 6 numbers
(3 translations in metres + 3 rotations in radians, in the robot's own frame).
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def load_seq(seq: str) -> dict:
    """'04' -> harbour file seq04.npz ; 'arch03' (new site) -> arch03.npz"""
    name = f"seq{seq.zfill(2)}" if seq.isdigit() else seq
    d = dict(np.load(PROC / f"{name}.npz"))
    d["frames"] = np.load(PROC / f"{name}_frames.npy")
    d["seq"] = seq
    return d


def compute_stats(seqs: list) -> dict:
    """Normalisation numbers, computed on TRAINING sequences only."""
    imu = np.concatenate([s["imu"].reshape(-1, 6) for s in seqs])
    tgt = np.concatenate([s["target"] for s in seqs])
    dd = np.concatenate([s["ddepth"] for s in seqs])
    return {
        "imu_mean": imu.mean(0).tolist(),
        "imu_std": (imu.std(0) + 1e-6).tolist(),
        "tgt_mean": tgt.mean(0).tolist(),
        "tgt_std": (tgt.std(0) + 1e-6).tolist(),
        "dd_std": float(dd.std() + 1e-6),
    }


def save_stats(stats: dict, path: Path):
    path.write_text(json.dumps(stats, indent=2))


def load_stats(path: Path) -> dict:
    return json.loads(Path(path).read_text())


class PairDataset(Dataset):
    """One item = one frame pair (i, i+5)."""

    def __init__(self, seqs, stats, key_only=False, augment=False, frac=1.0, seed=0,
                 img_mode="pair_diff"):
        """img_mode: "pair"      -> 2 channels (frame i, frame i+5)
                     "pair_diff" -> 3 channels (frame i, frame i+5, their difference)"""
        self.seqs = seqs
        self.augment = augment
        self.img_mode = img_mode
        self.imu_mean = np.array(stats["imu_mean"], np.float32)
        self.imu_std = np.array(stats["imu_std"], np.float32)
        self.tgt_mean = np.array(stats["tgt_mean"], np.float32)
        self.tgt_std = np.array(stats["tgt_std"], np.float32)
        self.dd_std = np.float32(stats["dd_std"])
        self.rng = np.random.default_rng(seed)

        items = []
        for si, s in enumerate(seqs):
            idx = np.where(s["is_key"])[0] if key_only else np.arange(len(s["i0"]))
            items.append(np.stack([np.full(len(idx), si), idx], axis=1))
        self.items = np.concatenate(items).astype(np.int64)
        if frac < 1.0:
            keep = self.rng.choice(len(self.items), int(len(self.items) * frac), replace=False)
            self.items = self.items[np.sort(keep)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, n):
        si, k = self.items[n]
        s = self.seqs[si]
        a, b = s["i0"][k], s["i1"][k]

        img = np.stack([s["frames"][a], s["frames"][b]]).astype(np.float32) / 255.0
        if self.augment:  # same brightness/contrast change on both frames + a little noise
            img = img * self.rng.uniform(0.7, 1.3) + self.rng.uniform(-0.1, 0.1)
            img = img + self.rng.normal(0, 0.01, img.shape).astype(np.float32)
            img = np.clip(img, 0, 1)
        diff = (img[1] - img[0]) / 0.1          # where the image changed = motion cue
        img = (img - 0.5) / 0.25
        if self.img_mode == "pair_diff":
            img = np.concatenate([img, diff[None]], axis=0)

        imu = ((s["imu"][k] - self.imu_mean) / self.imu_std).T          # (6, 50)
        dd = np.float32(s["ddepth"][k] / self.dd_std)
        y = (s["target"][k] - self.tgt_mean) / self.tgt_std

        return {
            "img": torch.from_numpy(img.astype(np.float32)),
            "imu": torch.from_numpy(imu.astype(np.float32)),
            "dd": torch.tensor(dd),
            "y": torch.from_numpy(y.astype(np.float32)),
            "idx": torch.tensor([si, k]),
        }

    def denorm(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.tgt_std + self.tgt_mean