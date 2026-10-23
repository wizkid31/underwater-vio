#!/bin/bash
# Cross-site test: evaluate the 9 final harbour models (3 networks x 3 seeds) on the
# archaeological sequences, both focal-matched (archNN) and naive (archNNnaive) images.
# No training needed - it only evaluates (a few minutes).
#
# Run from the project root with the venv active, AFTER preprocess_site.py:
#     bash src/run_crosssite.sh
set -e
SITE_SEQS=$(python -c "import pandas as pd; s=pd.read_csv('data/processed/summary_arch.csv').seq; print(' '.join(list(s)+[x+'naive' for x in s]))")
echo "New-site sequences: $SITE_SEQS"
for SEED in 0 1 2; do
  for MODE in imu cam fused; do
    python src/evaluate.py --run "${MODE}_final_s${SEED}" --seqs 04 07 $SITE_SEQS
  done
done
echo ""
echo "=================== SUMMARY: harbour test (04, 07) vs new site (mean ± std over 3 seeds) ==================="
python src/compare.py --group imu_final_s0 imu_final_s1 imu_final_s2 \
    cam_final_s0 cam_final_s1 cam_final_s2 fused_final_s0 fused_final_s1 fused_final_s2