#!/bin/bash
# Final harbour experiments: 3 networks x 3 seeds, trained on ALL 5 non-test sequences,
# fixed number of epochs (no validation set), then evaluated on the test sequences 04 and 07.
#
# Run from the project root with the venv active:
#     caffeinate -i bash src/run_final.sh
# Takes roughly 3-4 hours on a MacBook Air (camera and fused runs are the slow ones).
# If it stops halfway, just run it again: finished runs are skipped.

set -e
TRAIN="01 02 03 05 06"
EPOCHS=8

for SEED in 0 1 2; do
  for MODE in imu cam fused; do
    NAME="${MODE}_final_s${SEED}"
    if [ -f "runs/${NAME}/metrics.csv" ]; then
      echo "=== ${NAME}: already done, skipping ==="
      continue
    fi
    echo ""
    echo "=================== ${NAME} ==================="
    python src/train.py --mode "$MODE" --name "$NAME" --seed "$SEED" \
        --train $TRAIN --val none --epochs $EPOCHS
    python src/evaluate.py --run "$NAME"
  done
done

echo ""
echo "=================== SUMMARY (mean ± std over 3 seeds) ==================="
python src/compare.py --group imu_final_s0 imu_final_s1 imu_final_s2 \
    cam_final_s0 cam_final_s1 cam_final_s2 fused_final_s0 fused_final_s1 fused_final_s2