"""Train one model (one fold, one seed, one variant) and evaluate it.

    python train/run.py --held-out 7 --seed 0 --variant baseline --epochs 20
    python train/run.py --final --seed 0 --variant baseline --epochs 20   # trains on all 5 dev sequences

Development folds: train on 4 of seq01/02/04/05/07, evaluate on the 5th. --final trains
on all 5 and evaluates seq03 and seq06; it refuses to run unless --i-am-doing-the-final-test
is also given, so the test sequences cannot be touched by accident.

Fixed settings: design C (stride-4 correlation, radius 12) with cosine correlation and
GroupNorm in the head (chosen by the training-only fit test after pilot 1), AdamW lr 1e-4,
weight decay 1e-4, constant learning rate, batch 4 windows, gradient clip 1.0, MSE on
standardised targets. Checkpoints after every epoch; a rerun resumes.
Outputs: data/processed/harbor/stage3/runs/<name>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
from evaluate import metrics, predict_sequence  # noqa: E402
from model.cnn_lstm import CNNLSTM, FlowCNNLSTM  # noqa: E402

DEV = data.cfg.DEV_SEQUENCES
TEST = data.cfg.TEST_SEQUENCES
RUNS = ROOT / "data" / "processed" / "harbor" / "stage3" / "runs"
LEVELS = {4: 12}
MODEL_OPTIONS = dict(cosine_correlation=True, head_norm=True)
BATCH = 4
LR = 1e-4


def evaluate_and_save(model, seqs, images, targets, mean, std, device, out, tag):
    results = {}
    for s in seqs:
        pred = predict_sequence(model, s, images, targets, mean, std, device)
        m, df = metrics(pred)
        df.to_csv(out / f"{tag}_predictions_seq{s:02d}.csv", index=False)
        results[s] = m
    json.dump(results, open(out / f"{tag}_metrics.json", "w"), indent=2, default=float)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held-out", type=int)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--i-am-doing-the-final-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=["baseline", "clahe", "reverse"], default="baseline")
    ap.add_argument("--model", choices=["corr", "flow"], default="corr",
                    help="corr: design C + GroupNorm; flow: displacement-field input (added after the corr gate failed)")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--eval-every-epoch", action="store_true", help="pilot only: score the held-out fold each epoch")
    ap.add_argument("--max-windows", type=int, help="smoke test only")
    ap.add_argument("--name")
    args = ap.parse_args()

    if args.final:
        if not args.i_am_doing_the_final_test:
            sys.exit("--final evaluates the test sequences; add --i-am-doing-the-final-test to confirm")
        train_seqs, eval_seqs = list(DEV), list(TEST)
    else:
        if args.held_out not in DEV:
            sys.exit(f"--held-out must be one of the development sequences {DEV}")
        train_seqs, eval_seqs = [s for s in DEV if s != args.held_out], [args.held_out]
    tag = args.variant if args.model == "corr" else "flow" if args.variant == "baseline" else f"flow_{args.variant}"
    name = args.name or (f"final_{tag}_s{args.seed}" if args.final else f"fold{args.held_out:02d}_{tag}_s{args.seed}")
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final_metrics.json").exists():
        print(f"{name}: already complete")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    images = data.load_images(train_seqs + eval_seqs, clahe=args.variant == "clahe")
    targets = data.load_targets()
    mean, std = data.standardisation(targets, train_seqs)
    windows = data.windows_for(train_seqs)
    model = (CNNLSTM(levels=LEVELS, **MODEL_OPTIONS) if args.model == "corr" else FlowCNNLSTM(radius=LEVELS[4])).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)

    config = dict(name=name, model=args.model, train_seqs=train_seqs, eval_seqs=eval_seqs, seed=args.seed, variant=args.variant,
                  epochs=args.epochs, levels=LEVELS, model_options=MODEL_OPTIONS, batch=BATCH, lr=LR, device=device,
                  target_mean=mean.tolist(), target_std=std.tolist(), n_train_windows=len(windows))
    json.dump(config, open(out / "config.json", "w"), indent=2)

    start_epoch, log = 0, []
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        gen.set_state(state["gen"])
        start_epoch, log = state["epoch"], state["log"]
        print(f"{name}: resuming at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        rows = data.epoch_windows(windows, rng)[:args.max_windows]
        losses = []
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            rev = rng.random(len(chunk)) < 0.5 if args.variant == "reverse" else None
            x, y = data.make_batch(chunk, images, targets, mean, std, device, rev)
            x = data.photometric(x, gen)
            loss = F.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        entry = dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), windows=len(rows), seconds=time.time() - t0)
        if args.eval_every_epoch:
            t1 = time.time()
            r = evaluate_and_save(model, eval_seqs, images, targets, mean, std, device, out, f"epoch{epoch + 1:02d}")
            entry.update(eval_seconds=time.time() - t1,
                         **{f"seq{s:02d}_trans_err_m": v["all"]["trans_err_mean_m"] for s, v in r.items()},
                         **{f"seq{s:02d}_rot_err_deg": v["all"]["rot_err_mean_deg"] for s, v in r.items()})
        log.append(entry)
        print(json.dumps(entry), flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                        gen=gen.get_state(), epoch=epoch + 1, log=log), ckpt)
        json.dump(log, open(out / "log.json", "w"), indent=2)

    evaluate_and_save(model, eval_seqs, images, targets, mean, std, device, out, "final")
    print(f"{name}: done")


if __name__ == "__main__":
    main()
