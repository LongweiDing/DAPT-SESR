#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python}"

ENH_MODEL_NAME="${ENH_MODEL_NAME:-Entire_LSUI}"
ENH_TRAIN_DIR="${ENH_TRAIN_DIR:-path/to/enh_train_data}"
ENH_VAL_DIR="${ENH_VAL_DIR:-path/to/enh_val_data}"
ENH_TEST_DIR="${ENH_TEST_DIR:-path/to/enh_test_data}"
ENH_SAVE_DIR="${ENH_SAVE_DIR:-UIE/checkpoints}"

ENH_SR_MODEL_NAME="${ENH_SR_MODEL_NAME:-UFO1202x_no_spatial_attention_tm}"
ENH_SR_TRAIN_DIR="${ENH_SR_TRAIN_DIR:-path/to/enh_sr_train_data}"
ENH_SR_VAL_DIR="${ENH_SR_VAL_DIR:-path/to/enh_sr_val_data}"
ENH_SR_TEST_DIR="${ENH_SR_TEST_DIR:-path/to/enh_sr_test_data}"
ENH_SR_SAVE_DIR="${ENH_SR_SAVE_DIR:-SR/checkpoints}"

usage() {
    cat <<'EOF'
Usage:
  ./run_tasks.sh enh_train [extra args]
  ./run_tasks.sh enh_eval [extra args]
  ./run_tasks.sh enh_sr_train [extra args]
  ./run_tasks.sh enh_sr_eval [extra args]

Set the default data paths in this file or override them with environment variables.
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

task="$1"
shift

case "$task" in
    enh_train)
        "$PYTHON_EXE" scripts/enh_train.py --train-dir "$ENH_TRAIN_DIR" --val-dir "$ENH_VAL_DIR" --save-dir "$ENH_SAVE_DIR" --model-name "$ENH_MODEL_NAME" "$@"
        ;;
    enh_eval)
        "$PYTHON_EXE" scripts/enh_eval.py --mode eval --test-dir "$ENH_TEST_DIR" --test-save-dir "$ENH_SAVE_DIR" --model-name "$ENH_MODEL_NAME" "$@"
        ;;
    enh_sr_train)
        "$PYTHON_EXE" scripts/enh_sr_train.py --train-dir "$ENH_SR_TRAIN_DIR" --val-dir "$ENH_SR_VAL_DIR" --save-dir "$ENH_SR_SAVE_DIR" --model-name "$ENH_SR_MODEL_NAME" "$@"
        ;;
    enh_sr_eval)
        "$PYTHON_EXE" scripts/enh_sr_eval.py --mode eval --test-dir "$ENH_SR_TEST_DIR" --test-save-dir "$ENH_SR_SAVE_DIR" --model-name "$ENH_SR_MODEL_NAME" "$@"
        ;;
    *)
        usage
        exit 1
        ;;
esac
