#!/usr/bin/env bash
# End-to-end Level 1 pipeline. Edit the paths below to match the organisers' files.
#
#   bash scripts/run_level1.sh
#
set -euo pipefail

TRAIN_IMAGES=${TRAIN_IMAGES:-data/train/images}
TRAIN_CSV=${TRAIN_CSV:-data/train/metadata.csv}
VAL_IMAGES=${VAL_IMAGES:-data/val/images}
VAL_CSV=${VAL_CSV:-data/val/metadata.csv}
TEAM=${TEAM:-"Your Team Name"}
CONFIG=${CONFIG:-configs/default.yaml}

echo "==> 1/4  Calibrating Image Quality Agent thresholds on training data"
dermaguard calibrate-quality --images "$TRAIN_IMAGES" --csv "$TRAIN_CSV" \
  --out configs/quality_calibrated.yaml

echo "==> 2/4  Training Diagnosis Agent on the training images"
dermaguard train --config "$CONFIG" --images "$TRAIN_IMAGES" --csv "$TRAIN_CSV" \
  --out runs/diagnosis

echo "==> 3/4  Running both agents on the validation images"
dermaguard evaluate --config "$CONFIG" --config configs/quality_calibrated.yaml \
  --images "$VAL_IMAGES" --csv "$VAL_CSV" \
  --checkpoint runs/diagnosis/diagnosis_agent.pt --out runs/level1 --team "$TEAM"

echo "==> 4/4  Submission payload (dry run). Re-run without --dry-run once the API URL is set."
dermaguard submit --summary runs/level1/summary.json --dry-run
