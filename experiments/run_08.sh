#!/usr/bin/env bash
# Run 08 = run 06 with peak lr 1e-3 (TDS default). Waits for run 07 to finish so the GPU is never shared.
cd ~/emg2qwerty
PY=~/miniforge3/envs/emg2qwerty/bin/python
until grep -q "run07 exit code" experiments/run_06_07.out; do sleep 30; done
echo "$(date '+%F %T') run08 start (commit $(git rev-parse --short HEAD))"
$PY -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=1e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=360 \
  > experiments/08-bigru2x360-ln-lr1e-3/bigru2x360-ln-lr1e-3-40epochs.log 2>&1
echo "$(date '+%F %T') run08 exit code $?"
