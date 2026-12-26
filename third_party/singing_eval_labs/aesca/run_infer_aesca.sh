# Copyright (c) 2026 CyberAgent, Inc.
# This source code is licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

#!/bin/bash

# Export PYTHONPATH to include rational_kat_cu
export PYTHONPATH="$PYTHONPATH:$(pwd)/rational_kat_cu"

# Arguments check
if [ $# -lt 1 ]; then
  echo "Usage: $0 <input_jsonl_file>"
  exit 1
fi

INPUT_PATH="$1"
INPUT_DIR="$(dirname "$INPUT_PATH")"
INPUT_FILE="$(basename "$INPUT_PATH")"

# Set project name (KAN #{1..4})
PROJECT_NAMES=(
  1 # KAN-#1
  2 # KAN-#2
  3 # KAN-#3
  4 # KAN-#4
)

# Loop over each project name and run inference
for PROJECT_NAME in "${PROJECT_NAMES[@]}"; do
  # Path to the model checkpoint
  CHECKPOINT="./pretrained/kan/${PROJECT_NAME}/checkpoints/best_epoch.pth"
  echo "Using checkpoint: $CHECKPOINT"

  # Output file for the inference results
  OUTPUT_DIR="${INPUT_DIR}/kan/${PROJECT_NAME}"
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_BASE="${INPUT_FILE%.*}_result"
  OUTPUT_EXT="${INPUT_FILE##*.}"
  OUTPUT_FILE="${OUTPUT_DIR}/${OUTPUT_BASE}.${OUTPUT_EXT}"

  # Execute the inference script
  BATCH_SIZE_INFER=1
  uv run python infer_aesca.py \
    --input "${INPUT_DIR}/${INPUT_FILE}" \
    --ckpt "$CHECKPOINT" \
    --batch-size "$BATCH_SIZE_INFER" \
    --project-name "$PROJECT_NAME" \
    --output "$OUTPUT_FILE"

done

# Ensemble the results from all projects kan #1-#4
OUTPUT_DIR_ENS="${INPUT_DIR}"
OUTPUT_FILE_ENS="${OUTPUT_DIR_ENS}/${OUTPUT_BASE}.${OUTPUT_EXT}"
uv run python infer_aesca_ensemble_kan.py \
  --input "${INPUT_DIR}/${INPUT_FILE}" \
  --output "${OUTPUT_FILE_ENS}"