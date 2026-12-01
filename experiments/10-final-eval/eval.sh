#!/usr/bin/env bash
# Usage: eval.sh <run: 08|09|...> <decoder: ctc_greedy|ctc_beam> <split: val|test>
# Evaluates a run's best checkpoint (no training). split=val disables the test loop.
set -u
cd ~/emg2qwerty
PY=~/miniforge3/envs/emg2qwerty/bin/python
RUN=$1; DEC=$2; SPLIT=$3
declare -A CK=(
  [01]="logs/2026-11-29/10-55-01/checkpoints/epoch=37-step=4560.ckpt"
  [02]="logs/2026-11-30/03-38-50/checkpoints/epoch=36-step=4440.ckpt"
  [03]="logs/2026-11-30/04-49-54/checkpoints/epoch=37-step=4560.ckpt"
  [04]="logs/2026-11-30/05-32-05/checkpoints/epoch=39-step=4800.ckpt"
  [05]="logs/2026-11-30/06-00-46/checkpoints/epoch=36-step=4440.ckpt"
  [06]="logs/2026-11-30/06-56-31/checkpoints/epoch=38-step=4680.ckpt"
  [07]="logs/2026-11-30/07-26-46/checkpoints/epoch=37-step=4560.ckpt"
  [08]="logs/2026-11-30/07-58-39/checkpoints/epoch=38-step=4680.ckpt"
  [09]="logs/2026-11-30/08-39-13/checkpoints/epoch=36-step=4440.ckpt"
)
# Hybrid runs need the hybrid class so the checkpoint loads into the right module.
EXTRA=""
case $RUN in 07|09) EXTRA="module._target_=emg2qwerty.lightning.TDSGRUCTCModule +module.block_channels=[24,24] +module.kernel_width=32" ;; esac
LIMIT=""; [ "$SPLIT" = val ] && LIMIT="+trainer.limit_test_batches=0"
# split=test: skip the (already recorded) validation pass, which train.py always runs first.
[ "$SPLIT" = test ] && LIMIT="+trainer.limit_val_batches=0"
OUT=experiments/10-final-eval/run${RUN}_${DEC}_${SPLIT}.log
echo "$(date '+%F %T') start run$RUN $DEC $SPLIT" | tee -a experiments/10-final-eval/progress.out
$PY -m emg2qwerty.train model=gru_ctc train=False checkpoint="'$HOME/emg2qwerty/${CK[$RUN]}'" decoder=$DEC $LIMIT $EXTRA > $OUT 2>&1
RC=$?
echo "$(date '+%F %T') end run$RUN $DEC $SPLIT exit $RC" | tee -a experiments/10-final-eval/progress.out
