#!/usr/bin/env bash
# Run 09 = run 07 hybrid (TDS conv x2 -> BiGRU 2x224 + LN) with peak lr 1e-3 (as in run 08).
cd ~/emg2qwerty
PY=~/miniforge3/envs/emg2qwerty/bin/python
echo "$(date '+%F %T') run09 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=1e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=224 \
  module._target_=emg2qwerty.lightning.TDSGRUCTCModule +module.block_channels=[24,24] +module.kernel_width=32 \
  > experiments/09-tds2-bigru2x224-ln-lr1e-3/tds2-bigru2x224-ln-lr1e-3-40epochs.log 2>&1
echo "$(date '+%F %T') run09 exit code $?"
