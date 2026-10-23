#!/bin/bash
# Does a simple start-up style IMU calibration rescue the IMU / fused networks on the new site?
# No training - makes the calibrated copies, then evaluates the 6 IMU-using models (a few minutes).
#
#     bash src/run_calibrated.sh
set -e
python src/make_calibrated.py
ARCH=$(python -c "import pandas as pd; print(' '.join(pd.read_csv('data/processed/summary_arch.csv').seq))")
NEW=""
for A in $ARCH; do NEW="$NEW ${A}gyro ${A}acc ${A}cal"; done
for SEED in 0 1 2; do
  for MODE in imu fused; do
    python src/evaluate.py --run "${MODE}_final_s${SEED}" --seqs harb04cal harb07cal $NEW
  done
done

SHOW="04 harb04cal 07 harb07cal"
for A in $ARCH; do SHOW="$SHOW $A ${A}gyro ${A}acc ${A}cal"; done
echo ""
echo "=================== SUMMARY: original vs calibrated IMU (mean ± std over 3 seeds) ==================="
python src/compare.py --group imu_final_s0 imu_final_s1 imu_final_s2 \
    fused_final_s0 fused_final_s1 fused_final_s2 --seqs $SHOW --out calib