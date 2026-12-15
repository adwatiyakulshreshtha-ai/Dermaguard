#!/usr/bin/env bash
# Hidden test day (10 AM):  TEST_IMAGES=... TEST_CSV=... bash scripts/run_hidden_test.sh
set -euo pipefail
OUT=${OUT:-/content/drive/MyDrive/dermaguard}
CSV_ARG=""; [ -n "${TEST_CSV:-}" ] && CSV_ARG="--csv $TEST_CSV --expected-ids $TEST_CSV"
dermaguard predict-test --config configs/default.yaml --config "$OUT/quality_calibrated.yaml" \
  --checkpoint "$OUT/m1_effb3/diagnosis_agent.pt" --checkpoint "$OUT/m2_convnext/diagnosis_agent.pt" \
  --artifacts "$OUT/artifacts" --images "$TEST_IMAGES" $CSV_ARG --out "$OUT/hidden_test" --team "${TEAM:-SMARTSCAPE}"
