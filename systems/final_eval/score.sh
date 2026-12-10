#!/bin/bash
# Scores every system on the test split once and compares them pairwise (exact McNemar).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=systems/final_eval/results; mkdir -p "$OUT"
declare -A P=( [B0]=systems/final_eval/pred_B0_test.csv [B1]=systems/final_eval/pred_B1_test.csv [B2]=systems/final_eval/pred_B2_test.csv )
for s in B0 B1 B2; do
  [ -f "${P[$s]}" ] || { echo "missing ${P[$s]}"; exit 1; }
  python3 systems/eval/evaluate.py --pred "${P[$s]}" --split test --final --errors "$OUT/errors_$s.csv" > "$OUT/metrics_$s.txt"
done
for pair in "B0 B1" "B0 B2" "B1 B2"; do read -r a b <<< "$pair"
  python3 systems/eval/evaluate.py --pred "${P[$a]}" --compare "${P[$b]}" --split test --final | grep -E "McNemar" > "$OUT/mcnemar_${a}_${b}.txt"
done
echo "results in $OUT"
