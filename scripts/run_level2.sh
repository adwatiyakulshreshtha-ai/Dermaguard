#!/usr/bin/env bash
# Level 2, end to end. Safe to re-run: finished models are reused.
#   DATA=/content/data/Health  OUT=/content/drive/MyDrive/dermaguard  bash scripts/run_level2.sh
set -euo pipefail
DATA=${DATA:-/content/data/Health}
OUT=${OUT:-/content/drive/MyDrive/dermaguard}
TEAM=${TEAM:-SMARTSCAPE}
WORKERS=${WORKERS:-2}
TR="--images $DATA/training/images --csv $DATA/training/metadata.csv --num-workers $WORKERS"
mkdir -p "$OUT"

echo "==> 1/4 Image Quality Agent: calibrate thresholds on training data"
[ -f "$OUT/quality_calibrated.yaml" ] || dermaguard calibrate-quality --images $DATA/training/images \
  --csv $DATA/training/metadata.csv --out "$OUT/quality_calibrated.yaml" --workers $WORKERS > /dev/null
CFG="--config configs/default.yaml --config $OUT/quality_calibrated.yaml"

echo "==> 2/4 Diagnosis Agent: train model 1 (EfficientNet-B3 @300)"
[ -f "$OUT/m1_effb3/diagnosis_agent.pt" ] || dermaguard train $CFG $TR --epochs ${EPOCHS1:-15} \
  --out "$OUT/m1_effb3" 2>&1 | grep -E "epoch|Best|Early|Error"

echo "==> 2/4 Diagnosis Agent: train model 2 (ConvNeXt-Tiny @256)"
[ -f "$OUT/m2_convnext/diagnosis_agent.pt" ] || dermaguard train $CFG $TR --backbone convnext_tiny.in12k_ft_in1k \
  --image-size 256 --lr 0.0001 --epochs ${EPOCHS2:-15} --out "$OUT/m2_convnext" 2>&1 | grep -E "epoch|Best|Early|Error"

CK="--checkpoint $OUT/m1_effb3/diagnosis_agent.pt --checkpoint $OUT/m2_convnext/diagnosis_agent.pt"
echo "==> 3/4 Fit Lesion (A3), Context (A4) and fusion (A6) on validation; out-of-fold report"
dermaguard fit $CFG $CK --train-images $DATA/training/images --train-csv $DATA/training/metadata.csv \
  --val-images $DATA/eval/images --val-csv $DATA/eval/metadata.csv --out "$OUT/artifacts" --workers $WORKERS --team "$TEAM"

echo "==> 4/4 Done. Report: $OUT/artifacts/validation_report/report.md · demo: demo.html"
