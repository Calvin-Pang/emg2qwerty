#!/usr/bin/env bash
# Runs 04 and 05 back to back (second starts even if the first fails).
cd ~/emg2qwerty
PY=~/miniforge3/envs/emg2qwerty/bin/python
COMMON="model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0"

echo "$(date '+%F %T') run04 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train $COMMON +module.bidirectional=true \
  > experiments/04-bigru-ln/bigru-ln-40epochs.log 2>&1
echo "$(date '+%F %T') run04 exit code $?"

echo "$(date '+%F %T') run05 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train $COMMON +module.num_layers=2 \
  > experiments/05-gru2-ln/gru2-ln-40epochs.log 2>&1
echo "$(date '+%F %T') run05 exit code $?"
