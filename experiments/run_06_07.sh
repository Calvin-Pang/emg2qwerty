#!/usr/bin/env bash
# Runs 06 and 07 back to back (second starts even if the first fails). Both ~5.2M params (TDS: 5.29M).
cd ~/emg2qwerty
PY=~/miniforge3/envs/emg2qwerty/bin/python
COMMON="model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0 +module.num_layers=2 +module.bidirectional=true"

echo "$(date '+%F %T') run06 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train $COMMON module.hidden_size=360 \
  > experiments/06-bigru2x360-ln/bigru2x360-ln-40epochs.log 2>&1
echo "$(date '+%F %T') run06 exit code $?"

echo "$(date '+%F %T') run07 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train $COMMON module.hidden_size=224 \
  module._target_=emg2qwerty.lightning.TDSGRUCTCModule +module.block_channels=[24,24] +module.kernel_width=32 \
  > experiments/07-tds2-bigru2x224-ln/tds2-bigru2x224-ln-40epochs.log 2>&1
echo "$(date '+%F %T') run07 exit code $?"
