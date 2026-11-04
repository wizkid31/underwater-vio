"""Run the development-fold experiments in priority order, within a deadline.

    python train/run_queue.py --epochs N --deadline 2026-11-05T15:00 --epoch-minutes M

Order: 1) baseline seed 0, all 5 folds  2) baseline seed 1  3) CLAHE seed 0
4) time reversal seed 0. Steps 3-4 run only if the gate passes: the seed-0 baseline
beats the average-motion reference on both mean translation and mean rotation error
in at least 4 of 5 folds. A job is skipped if its estimated end would fall inside the
time reserved for the final model and report (--reserve-hours). Finished jobs are
skipped, so the queue can be restarted. The final test (seq03/06) is never run here.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
STAGE3 = ROOT / "data" / "processed" / "harbor" / "stage3"
FOLDS = (1, 2, 4, 5, 7)


def done(name):
    return (STAGE3 / "runs" / name / "final_metrics.json").exists()


def gate():
    ref = json.load(open(STAGE3 / "references" / "average_motion_metrics.json"))
    wins, detail = 0, {}
    for f in FOLDS:
        m = json.load(open(STAGE3 / "runs" / f"fold{f:02d}_baseline_s0" / "final_metrics.json"))[str(f)]["all"]
        r = ref[str(f)]["all"]
        ok = m["trans_err_mean_m"] < r["trans_err_mean_m"] and m["rot_err_mean_deg"] < r["rot_err_mean_deg"]
        wins += ok
        detail[f] = dict(beats_reference=ok, model_trans=m["trans_err_mean_m"], ref_trans=r["trans_err_mean_m"],
                         model_rot=m["rot_err_mean_deg"], ref_rot=r["rot_err_mean_deg"])
    result = dict(passed=wins >= 4, folds_beating_reference=wins, detail=detail)
    json.dump(result, open(STAGE3 / "gate.json", "w"), indent=2)
    return result["passed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--deadline", required=True, help="local time, e.g. 2026-11-05T15:00")
    ap.add_argument("--epoch-minutes", type=float, required=True, help="measured in the pilot, incl. overhead")
    ap.add_argument("--reserve-hours", type=float, default=6.0)
    args = ap.parse_args()
    cutoff = dt.datetime.fromisoformat(args.deadline) - dt.timedelta(hours=args.reserve_hours)
    run_hours = args.epochs * args.epoch_minutes / 60

    plan = [(f, "baseline", 0) for f in FOLDS] + [(f, "baseline", 1) for f in FOLDS]
    gated = [(f, "clahe", 0) for f in FOLDS] + [(f, "reverse", 0) for f in FOLDS]
    status = []
    gate_checked = False
    for f, variant, seed in plan + gated:
        name = f"fold{f:02d}_{variant}_s{seed}"
        if variant != "baseline" and not gate_checked:
            gate_checked = True
            if not gate():
                print("gate failed: variants not run", flush=True)
                status.append(dict(job="variants", state="not run: gate failed"))
                break
        if done(name):
            status.append(dict(job=name, state="done"))
            continue
        if dt.datetime.now() + dt.timedelta(hours=run_hours) > cutoff:
            status.append(dict(job=name, state="not run: would cross the reserved time"))
            print(f"{name}: skipped (would end after {cutoff:%Y-%m-%d %H:%M})", flush=True)
            continue
        print(f"{dt.datetime.now():%H:%M} starting {name}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / "run.py"), "--held-out", str(f), "--seed", str(seed),
                            "--variant", variant, "--epochs", str(args.epochs)])
        status.append(dict(job=name, state="done" if r.returncode == 0 and done(name) else f"failed ({r.returncode})"))
        json.dump(status, open(STAGE3 / "queue_status.json", "w"), indent=2)
    json.dump(status, open(STAGE3 / "queue_status.json", "w"), indent=2)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
