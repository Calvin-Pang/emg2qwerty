#!/bin/bash
set -euo pipefail

CSV="results/channel_ablation/individual_zero_shot.csv"
BASELINE="/Users/PurabsAsusGaming/emg2qwerty/checkpoints/partner_baseline/epoch=119-step=14400.ckpt"
LOGDIR="logs/individual_channel_ablation/zero_shot"

mkdir -p "$LOGDIR"

for channel in $(seq 5 31); do
    if awk -F, -v c="$channel" '$1 == c { found=1 } END { exit !found }' "$CSV"; then
        echo "Channel $channel already recorded; skipping."
        continue
    fi

    printf "\n========== CHANNEL %s / 31 ==========\n" "$channel"

    log=$(printf "%s/channel_%02d.log" "$LOGDIR" "$channel")

    python -m emg2qwerty.train \
        user=single_user \
        model=tds_conv_ctc \
        transforms=specified_channel_ablation \
        train=false \
        "checkpoint='$BASELINE'" \
        trainer.accelerator=cpu \
        trainer.devices=1 \
        batch_size=2 \
        num_workers=0 \
        "channel_mask.ablate_channels=[$channel]" \
        "hydra.run.dir=$LOGDIR/channel_$(printf '%02d' "$channel")" \
        hydra.job.chdir=true \
        2>&1 | tee "$log"

    python - "$log" "$channel" "$CSV" <<'PY'
import re
import sys

log_path, channel, csv_path = sys.argv[1:]
with open(log_path) as f:
    output = f.read()

val = re.findall(r"'val/CER':\s*([0-9.eE+-]+)", output)
test = re.findall(r"'test/CER':\s*([0-9.eE+-]+)", output)

if not val or not test:
    raise SystemExit(f"Could not extract CER for channel {channel}; inspect {log_path}")

with open(csv_path, "a") as f:
    f.write(f"{channel},{float(val[-1]):.6f},{float(test[-1]):.6f}\n")

print(f"Saved channel {channel}: val CER={val[-1]}, test CER={test[-1]}")
PY
done

echo "All individual zero-shot evaluations completed."
