"""Learnability check (training data only): can each model version fit 32 fixed training
windows? No augmentation, no held-out data; only the training loss is compared, so the
outcome is not tuned to any evaluation sequence.

Run after the pilot showed underfitting (training loss 0.91 after 7 epochs).
Writes data/processed/harbor/design_check/learnability_check.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
import data  # noqa: E402
from model.cnn_lstm import CNNLSTM, FlowCNNLSTM  # noqa: E402

TRAIN_SEQS = [1, 2, 4, 5]   # the pilot fold's training sequences
N_WINDOWS, STEPS, BATCH = 32, 150, 4
VERSIONS = {
    "raw correlation (pilot)": dict(cosine_correlation=False, head_norm=False),
    "cosine correlation": dict(cosine_correlation=True, head_norm=False),
    "cosine correlation + GroupNorm head": dict(cosine_correlation=True, head_norm=True),
}
# Second round (run 1 showed slow fitting even with GroupNorm): learning rate.
LR_VERSIONS = {
    "cosine + GroupNorm, lr 3e-4": (dict(cosine_correlation=True, head_norm=True), 3e-4),
    "cosine + GroupNorm, lr 1e-3": (dict(cosine_correlation=True, head_norm=True), 1e-3),
}
# Third round: the learned head reads a measured displacement field instead of the raw volume.
FLOW_VERSIONS = {"displacement-field input (FlowCNNLSTM), lr 1e-4": 1e-4}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images = data.load_images(TRAIN_SEQS)
    targets = data.load_targets()
    mean, std = data.standardisation(targets, TRAIN_SEQS)
    w = data.windows_for(TRAIN_SEQS)
    rows = list(w.sample(N_WINDOWS, random_state=0).itertuples())
    out_path = ROOT / "data" / "processed" / "harbor" / "design_check" / "learnability_check.json"
    results = json.load(open(out_path))["results"] if out_path.exists() else {}
    todo = {**{k: (v, 1e-4) for k, v in VERSIONS.items()}, **LR_VERSIONS,
            **{k: ("flow", lr) for k, lr in FLOW_VERSIONS.items()}}
    for name, (kw, lr) in todo.items():
        if name in results:
            continue
        torch.manual_seed(0)
        m = (FlowCNNLSTM() if kw == "flow" else CNNLSTM(levels={4: 12}, **kw)).to(device).train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        curve, t0 = [], time.time()
        for step in range(STEPS):
            chunk = [rows[(step * BATCH + i) % N_WINDOWS] for i in range(BATCH)]
            x, y = data.make_batch(chunk, images, targets, mean, std, device)
            loss = F.mse_loss(m(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            curve.append(loss.item())
        with torch.no_grad():
            m.eval()
            full = np.mean([F.mse_loss(m(x), y).item() for x, y in
                            (data.make_batch(rows[i:i + BATCH], images, targets, mean, std, device) for i in range(0, N_WINDOWS, BATCH))])
        results[name] = dict(lr=lr, loss_first_10=float(np.mean(curve[:10])), loss_last_10=float(np.mean(curve[-10:])),
                             loss_on_the_32_windows_after=float(full), minutes=(time.time() - t0) / 60)
        print(name, results[name], flush=True)
        del m, opt
        torch.mps.empty_cache() if device == "mps" else None
        json.dump(dict(train_seqs=TRAIN_SEQS, windows=N_WINDOWS, steps=STEPS, results=results), open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
