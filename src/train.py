"""
Train one network.

Examples (run from the project root, venv active):
    python src/train.py --mode imu   --name imu_v1
    python src/train.py --mode cam   --name cam_v1
    python src/train.py --mode fused --name fused_v1

Quick smoke test (2 epochs on 10% of the data):
    python src/train.py --mode fused --name smoke --epochs 2 --frac 0.1

Default split (harbour):  train 01 02 03 06 | validation 05 | test 04 07 (used in evaluate.py)
(v1 used validation 06, which is much slower than the test sequences)
Everything for a run is saved in runs/<name>/
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PairDataset, compute_stats, load_seq, save_stats
from models import VIONet, get_device

ROOT = Path(__file__).resolve().parents[1]


def physical_errors(pred_n, y_n, ds):
    """Mean translation error (cm) and rotation error (deg) per pair."""
    p, y = ds.denorm(pred_n), ds.denorm(y_n)
    t_err = np.linalg.norm(p[:, :3] - y[:, :3], axis=1) * 100
    r_err = np.degrees(np.linalg.norm(p[:, 3:] - y[:, 3:], axis=1))
    return t_err.mean(), r_err.mean()


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    losses, preds, ys = [], [], []
    for batch in tqdm(loader, leave=False, desc="train" if train else "val"):
        img = batch["img"].to(device)
        imu = batch["imu"].to(device)
        dd = batch["dd"].to(device)
        y = batch["y"].to(device)
        with torch.set_grad_enabled(train):
            pred = model(img, imu, dd)
            loss = torch.nn.functional.mse_loss(pred, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
        losses.append(loss.item() * len(y))
        preds.append(pred.detach().cpu().numpy())
        ys.append(y.cpu().numpy())
    n = sum(len(a) for a in ys)
    return sum(losses) / n, np.concatenate(preds), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["imu", "cam", "fused"], required=True)
    ap.add_argument("--name", required=True, help="run name, e.g. fused_v1")
    ap.add_argument("--train", nargs="+", default=["01", "02", "03", "06"])
    ap.add_argument("--val", nargs="+", default=["05"])
    ap.add_argument("--img-mode", choices=["pair", "pair_diff"], default="pair_diff",
                    help="camera input: 2 frames, or 2 frames + their difference")
    ap.add_argument("--wd", type=float, default=1e-3, help="weight decay")
    ap.add_argument("--backbone-lr-scale", type=float, default=0.3,
                    help="camera backbone learns at lr x this")
    ap.add_argument("--modality-dropout", type=float, default=0.3,
                    help="fused only: fraction of samples with camera or IMU hidden")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training pairs to use")
    ap.add_argument("--patience", type=int, default=5, help="early stop after N epochs w/o improvement")
    ap.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | run folder: {run_dir}")

    # ---- Data ----
    use_val = [v.lower() for v in args.val] != ["none"]
    train_seqs = [load_seq(s) for s in args.train]
    val_seqs = [load_seq(s) for s in args.val] if use_val else []
    stats = compute_stats(train_seqs)
    save_stats(stats, run_dir / "stats.json")
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    train_ds = PairDataset(train_seqs, stats, augment=True, frac=args.frac, seed=args.seed,
                           img_mode=args.img_mode)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=0, drop_last=True)
    if use_val:
        val_ds = PairDataset(val_seqs, stats, key_only=True, img_mode=args.img_mode)
        val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)
        print(f"Train pairs: {len(train_ds)} (seqs {args.train}) | Val pairs: {len(val_ds)} (seqs {args.val})")
    else:
        print(f"Train pairs: {len(train_ds)} (seqs {args.train}) | no validation: "
              f"fixed {args.epochs} epochs, last epoch is saved")

    # ---- Model ----
    in_ch = 3 if args.img_mode == "pair_diff" else 2
    mdrop = args.modality_dropout if args.mode == "fused" else 0.0
    model = VIONet(args.mode, pretrained=not args.no_pretrained, in_ch=in_ch,
                   modality_dropout=mdrop).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {args.mode} | {n_params:.2f} M parameters | seed {args.seed}")
    opt = torch.optim.AdamW(model.param_groups(args.lr, args.backbone_lr_scale), weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def save():
        torch.save({"model": model.state_dict(), "mode": args.mode, "in_ch": in_ch,
                    "img_mode": args.img_mode, "args": vars(args)}, run_dir / "best.pt")

    base_t = base_r = None
    if use_val:  # Baseline: always predict the average training motion (= 0 after normalisation)
        y_val = np.concatenate([val_ds[i]["y"].numpy()[None] for i in range(len(val_ds))])
        base_t, base_r = physical_errors(np.zeros_like(y_val), y_val, val_ds)
        print(f"Baseline (always predict average motion) on val: {base_t:.2f} cm, {base_r:.3f} deg per pair")
    print()

    # ---- Training loop ----
    history, best, bad_epochs = [], float("inf"), 0
    nan = float("nan")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, _, _ = run_epoch(model, train_dl, device, opt)
        sched.step()
        if use_val:
            va_loss, va_pred, va_y = run_epoch(model, val_dl, device)
            t_err, r_err = physical_errors(va_pred, va_y, val_ds)
            improved = va_loss < best
            if improved:
                best, bad_epochs = va_loss, 0
                save()
            else:
                bad_epochs += 1
        else:
            va_loss = t_err = r_err = nan
            improved = False
            save()                                   # keep the latest epoch
        dt = time.time() - t0
        history.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss,
                            val_trans_cm=t_err, val_rot_deg=r_err, seconds=dt))
        if use_val:
            print(f"Epoch {ep:2d}/{args.epochs} | train {tr_loss:.4f} | val {va_loss:.4f} | "
                  f"val error {t_err:.2f} cm, {r_err:.3f} deg per pair | {dt:.0f}s"
                  + ("  <- best, saved" if improved else ""))
            if bad_epochs >= args.patience:
                print(f"No improvement for {args.patience} epochs: stopping early.")
                break
        else:
            print(f"Epoch {ep:2d}/{args.epochs} | train {tr_loss:.4f} | {dt:.0f}s  (saved)")

    # ---- Save history + curve ----
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    if use_val:
        ax[0].plot(ep, [h["val_loss"] for h in history], "o-", label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss (normalised MSE)"); ax[0].legend(); ax[0].grid(alpha=0.3)
    if use_val:
        ax[1].plot(ep, [h["val_trans_cm"] for h in history], "o-", label="translation (cm)")
        ax[1].plot(ep, [h["val_rot_deg"] for h in history], "o-", label="rotation (deg)")
        ax[1].axhline(base_t, ls="--", c="C0", alpha=0.5, label="baseline translation")
        ax[1].axhline(base_r, ls="--", c="C1", alpha=0.5, label="baseline rotation")
        ax[1].set_ylabel("validation error per pair"); ax[1].legend()
    else:
        ax[1].text(0.5, 0.5, "no validation set\n(fixed number of epochs)", ha="center", va="center",
                   transform=ax[1].transAxes)
    ax[1].set_xlabel("epoch"); ax[1].grid(alpha=0.3)
    fig.suptitle(f"{args.name} ({args.mode})")
    fig.tight_layout()
    fig.savefig(run_dir / "training_curve.png", dpi=110)
    msg = f"Best val loss {best:.4f}." if use_val else f"Saved model after epoch {ep[-1]}."
    print(f"\nDone. {msg} Saved: {run_dir}/best.pt, history.csv, training_curve.png")


if __name__ == "__main__":
    main()