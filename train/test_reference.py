"""Average-motion reference on the final test sequences (seq03, seq06).

Predicts the mean step of all five development sequences for every test step, scored with
exactly the same metrics as the final model. Run once, after the final model's test; it uses
no test information except the ground truth it is scored against.
Output: data/processed/harbor/stage3/references/test_average_motion_metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402
from data import TARGETS  # noqa: E402
from evaluate import metrics  # noqa: E402
from references import OUT  # noqa: E402


def main():
    targets = data.load_targets()
    dev, test = list(data.cfg.DEV_SEQUENCES), list(data.cfg.TEST_SEQUENCES)
    mean = np.stack([t for (s, _), t in targets.items() if s in dev]).mean(0)
    avg = {}
    for seq in test:
        steps = sorted(a for (s, a) in targets if s == seq)
        pred = pd.DataFrame([dict(seq=seq, frame_a=a, frame_b=a + 5, position=0,
                                  **{f"pred_{k}": v for k, v in zip(TARGETS, mean)},
                                  **{f"gt_{k}": v for k, v in zip(TARGETS, targets[(seq, a)])}) for a in steps])
        avg[seq], _ = metrics(pred)
        m = avg[seq]
        print(f"seq{seq:02d}: trans {m['all']['trans_err_mean_m'] * 100:.2f} cm  rot {m['all']['rot_err_mean_deg']:.2f} deg  "
              f"ATE raw {m['trajectory']['ate_raw_rmse_m']:.2f} m  scale-aligned {m['trajectory']['ate_scale_aligned_rmse_m']:.2f} m")
    json.dump(avg, open(OUT / "test_average_motion_metrics.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
