#!/usr/bin/env bash
# Optional: evaluate one full-channel checkpoint with channels masked only at
# validation/test time. This measures sensitivity without retraining.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
: "${CHECKPOINT:?Set CHECKPOINT to the full-channel TDS-CTC .ckpt path}"
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
CHECKPOINT="$(cd "$(dirname "$CHECKPOINT")" && pwd)/$(basename "$CHECKPOINT")"

ACCELERATOR="${ACCELERATOR:-cpu}"
MASK_SEED="${MASK_SEED:-42}"
K_VALUES="${K_VALUES:-16 12 8 4 2}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
CSV_PATH="${RESULTS_CSV:-reports/channel_ablation_results.csv}"
mkdir -p logs/channel_ablation "$(dirname "$CSV_PATH")"

for k in $K_VALUES; do
  run_dir="logs/channel_ablation/${RUN_STAMP}/inference_k${k}_mask${MASK_SEED}"
  mkdir -p "$run_dir"
  start_epoch=$(date +%s)
  python -m emg2qwerty.train \
    user=single_user \
    model=tds_conv_ctc \
    transforms=channel_ablation \
    train=False \
    checkpoint="$CHECKPOINT" \
    trainer.accelerator="$ACCELERATOR" \
    trainer.devices=1 \
    channel_mask.keep_channels="$k" \
    channel_mask.seed="$MASK_SEED" \
    hydra.run.dir="$run_dir" \
    hydra.job.chdir=true \
    2>&1 | tee "$run_dir/console.log"
  end_epoch=$(date +%s)
  elapsed_min=$(( (end_epoch - start_epoch) / 60 ))
  python scripts/append_channel_result.py \
    --log "$run_dir/console.log" \
    --k "$k" \
    --train-seed NA \
    --mask-seed "$MASK_SEED" \
    --epochs 0 \
    --elapsed-minutes "$elapsed_min" \
    --mode inference_only \
    --checkpoint "$CHECKPOINT" \
    --csv "$CSV_PATH"
done
