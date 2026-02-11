#!/usr/bin/env bash
set -euo pipefail

# Runs BR baselines across all experts with 5 seeds by default.
# Usage:
#   ./run_br_all_experts.sh
#   ./run_br_all_experts.sh 5
#   ./run_br_all_experts.sh 5 /path/to/output_root

NUM_SEEDS="${1:-5}"
OUTPUT_ROOT="${2:-results/l2d_hierarchical_v3_br_baselines}"

EXPERTS=(R8 R9 R10)
METHODS=(BR BR-continue BR-finetune)

mkdir -p "$OUTPUT_ROOT"

for expert in "${EXPERTS[@]}"; do
  expert_out="${OUTPUT_ROOT}/${expert}"
  mkdir -p "$expert_out"

  echo "============================================================"
  echo "Running expert: ${expert} | num_seeds: ${NUM_SEEDS}"
  echo "Methods: ${METHODS[*]}"
  echo "Output dir: ${expert_out}"
  echo "============================================================"

  python run_exps.py \
    --expert "$expert" \
    --num_seeds "$NUM_SEEDS" \
    --methods "${METHODS[@]}" \
    --output_dir "$expert_out"

done

echo "All BR baseline runs completed."
