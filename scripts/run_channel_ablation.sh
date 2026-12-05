#!/usr/bin/env bash
# Run the TDS-CTC model from scratch with fixed K-channel masks.
# Execute from the emg2qwerty repository root after copying this package in.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ACCELERATOR="${ACCELERATOR:-cpu}"
MAX_EPOCHS="${MAX_EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MASK_SEED="${MASK_SEED:-42}"
SEEDS="${SEEDS:-1501}"
K_VALUES="${K_VALUES:-16 12 8 4 2}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ ! -d data ]]; then
  echo "ERROR: ./data is missing. Link/extract the course subject dataset at ./data first." >&2
  exit 2
fi
if [[ ! -f config/transforms/channel_ablation.yaml ]]; then
  echo "ERROR: config/transforms/channel_ablation.yaml is missing. Copy the package into the repo root." >&2
  exit 2
fi

mkdir -p reports logs/channel_ablation
CSV_PATH="${RESULTS_CSV:-reports/channel_ablation_results.csv}"
if [[ ! -f "$CSV_PATH" ]]; then
  printf 'mode,keep_per_wrist,total_active_channels,train_seed,mask_seed,epochs,best_val_CER,test_CER,elapsed_minutes,checkpoint,log_path\n' > "$CSV_PATH"
fi

for train_seed in $SEEDS; do
  for k in $K_VALUES; do
    run_name="${RUN_STAMP}/k${k}_train${train_seed}_mask${MASK_SEED}"
    run_dir="logs/channel_ablation/${run_name}"
    mkdir -p "$run_dir"
    echo "============================================================"
    echo "Channel ablation: K=$k per wrist; total=$((2 * k)); train_seed=$train_seed; mask_seed=$MASK_SEED"
    echo "Accelerator=$ACCELERATOR; epochs=$MAX_EPOCHS; log=$run_dir/console.log"
    echo "============================================================"
    start_epoch=$(date +%s)

    python -m emg2qwerty.train \
      user=single_user \
      model=tds_conv_ctc \
      transforms=channel_ablation \
      lr_scheduler=cosine_annealing \
      trainer.accelerator="$ACCELERATOR" \
      trainer.devices=1 \
      trainer.max_epochs="$MAX_EPOCHS" \
      batch_size="$BATCH_SIZE" \
      num_workers=0 \
      seed="$train_seed" \
      +run_test=false \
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
      --train-seed "$train_seed" \
      --mask-seed "$MASK_SEED" \
      --epochs "$MAX_EPOCHS" \
      --elapsed-minutes "$elapsed_min" \
      --mode trained \
      --csv "$CSV_PATH"
  done
done

echo "Finished. Results appended to: $CSV_PATH"
echo "Create a summary/plot with: python scripts/summarize_channel_ablation.py --csv '$CSV_PATH'"
