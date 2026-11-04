"""Design check (no training): build each candidate model, verify trainable parameter
counts and that the frozen layers' batch-norm statistics do not change in training
mode, and time one training step on this machine (synthetic inputs, MPS).

Writes data/processed/harbor/design_check/model_check.json.
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.cnn_lstm import CNNLSTM  # noqa: E402

OUT = ROOT / "data" / "processed" / "harbor" / "design_check"
VARIANTS = {
    "A: 1/8, +-32 px": {8: 4},
    "B: 1/8, +-48 px": {8: 6},
    "C: 1/4, +-48 px": {4: 12},
    "D: 1/8 +-48 px + 1/4 +-12 px": {8: 6, 4: 3},
}
BATCH = 4          # windows per step
WINDOW = 11
TRAIN_WINDOWS_PER_EPOCH = 730   # largest fold (folds.csv: 556-779 windows)


def frozen_bn_unchanged(model, dev):
    bn = model.encoder.frozen[1]
    before = bn.running_mean.clone()
    model.train()
    with torch.no_grad():
        model(torch.rand(1, 3, 1, 256, 320, device=dev))
    return bool(torch.equal(before, bn.running_mean)) and not bn.training


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    results = {}
    for name, levels in VARIANTS.items():
        torch.manual_seed(0)
        m = CNNLSTM(levels=levels).to(dev)
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in m.parameters() if not p.requires_grad)
        bn_ok = frozen_bn_unchanged(m, dev)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 1e-4)
        x = torch.rand(BATCH, WINDOW, 1, 256, 320, device=dev)
        y = torch.randn(BATCH, WINDOW - 1, 6, device=dev)
        m.train()
        for i in range(5):
            if i == 2:
                torch.mps.synchronize() if dev == "mps" else None
                t = time.time()
            opt.zero_grad()
            F.mse_loss(m(x), y).backward()
            opt.step()
        torch.mps.synchronize() if dev == "mps" else None
        s = (time.time() - t) / 3
        epoch_min = TRAIN_WINDOWS_PER_EPOCH / (BATCH / s) / 60
        results[name] = dict(levels={str(k): v for k, v in levels.items()}, trainable_params=trainable,
                             frozen_params=frozen, frozen_bn_unchanged_in_train_mode=bn_ok,
                             s_per_step=round(s, 3), epoch_min=round(epoch_min, 2))
        print(name, results[name], flush=True)
        del m, opt, x, y
        torch.mps.empty_cache() if dev == "mps" else None
    json.dump(dict(device=dev, batch_windows=BATCH, train_windows_per_epoch=TRAIN_WINDOWS_PER_EPOCH,
                   note="synthetic inputs; excludes data loading and validation", variants=results),
              open(OUT / "model_check.json", "w"), indent=2)


if __name__ == "__main__":
    main()
