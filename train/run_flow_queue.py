"""Switch the overnight queue to the displacement-field model (decided 3 Nov, 21:40).

1. Wait until the last seed-0 baseline run (fold05_baseline_s0) has finished.
2. Stop the original queue so the second-seed baseline runs never start; remove any
   partial seed-1 run it may have begun in the meantime.
3. Train the displacement-field model ("flow") on the same 5 development folds with the
   same settings (seed 0, 30 epochs), within the same deadline guard.
4. Apply the same gate to it (gate_flow.json) and regenerate CV_REPORT.md.
seq03 and seq06 are never touched.
"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
S3 = HERE.parent / "data" / "processed" / "harbor" / "stage3"
FOLDS = (1, 2, 4, 5, 7)
EPOCHS = 30
EPOCH_MINUTES = 3.4
CUTOFF = dt.datetime(2026, 11, 5, 9, 0)  # deadline 15:00 minus the 6-hour reserve


def done(name):
    return (S3 / "runs" / name / "final_metrics.json").exists()


def log(msg):
    print(f"{dt.datetime.now():%H:%M} {msg}", flush=True)


def main():
    while not done("fold05_baseline_s0"):
        time.sleep(60)
    log("fold05_baseline_s0 finished; stopping the original queue")
    subprocess.run(["pkill", "-f", "train/run_queue.py"])
    time.sleep(2)
    subprocess.run(["pkill", "-f", "train/run.py --held-out [0-9] --seed 1"])
    time.sleep(5)
    for p in (S3 / "runs").glob("fold*_baseline_s1"):
        if not done(p.name):
            shutil.rmtree(p)
            log(f"removed partial run {p.name}")

    for f in FOLDS:
        name = f"fold{f:02d}_flow_s0"
        if done(name):
            continue
        if dt.datetime.now() + dt.timedelta(minutes=EPOCHS * EPOCH_MINUTES) > CUTOFF:
            log(f"{name}: skipped (would cross the reserved time)")
            continue
        log(f"starting {name}")
        r = subprocess.run([sys.executable, str(HERE / "run.py"), "--held-out", str(f), "--seed", "0",
                            "--model", "flow", "--epochs", str(EPOCHS)])
        log(f"{name}: {'done' if r.returncode == 0 and done(name) else f'failed ({r.returncode})'}")

    ref = json.load(open(S3 / "references" / "average_motion_metrics.json"))
    detail, wins = {}, 0
    for f in FOLDS:
        if not done(f"fold{f:02d}_flow_s0"):
            continue
        m = json.load(open(S3 / "runs" / f"fold{f:02d}_flow_s0" / "final_metrics.json"))[str(f)]["all"]
        r = ref[str(f)]["all"]
        ok = m["trans_err_mean_m"] < r["trans_err_mean_m"] and m["rot_err_mean_deg"] < r["rot_err_mean_deg"]
        wins += ok
        detail[f] = dict(beats_reference=ok, model_trans=m["trans_err_mean_m"], ref_trans=r["trans_err_mean_m"],
                         model_rot=m["rot_err_mean_deg"], ref_rot=r["rot_err_mean_deg"])
    json.dump(dict(passed=wins >= 4, folds_beating_reference=wins, folds_evaluated=len(detail), detail=detail),
              open(S3 / "gate_flow.json", "w"), indent=2)
    log(f"flow gate: {wins} of {len(detail)} folds beat the reference")
    subprocess.run([sys.executable, str(HERE / "summarize.py")])
    log("flow queue finished")


if __name__ == "__main__":
    main()
