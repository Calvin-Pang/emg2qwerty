# Experiment 06: BiGRU 2×360 + LayerNorm (TDS-sized), peak lr 3e-3, grad clip 1.0

**Status:** completed. Best val CER is **36.77%**. That is *worse* than the much smaller run 04 BiGRU 1×256 (33.54%), and TDS is 21.80%.
**Run dir:** `logs/2026-11-30/06-56-31/` (git-ignored, local only)
**Stdout log:** [`bigru2x360-ln-40epochs.log`](bigru2x360-ln-40epochs.log)
**Code:** tag `exp06-bigru2x360-ln` = commit `d5095a8` (clean tree at launch)
**Launch:** [`../run_06_07.sh`](../run_06_07.sh) in tmux session `runs`, chained with run 07 ([`../run_06_07.out`](../run_06_07.out))
**Hardware:** 1× NVIDIA L4, about 30 min (06:56 to 07:26, 2026-11-30)
**Pre-check:** [`memorization/RESULTS.md`](memorization/RESULTS.md) (exact memorization by step 500)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=360
```

## Model

BiGRU, 2 layers × 360 per direction, input LayerNorm. **5.26M params**, matched to TDS (5.29M).
Run 04 had 1 layer × 256 and 2.03M params. The training recipe is identical to runs 02–05.

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=38-step=4680.ckpt` (best by val/CER) | 38 | 4680 | 36.774 | `e355b7b9ba1b58b3e853a239919904ddb5fb91c09161ff24cd89e2e1acc7132f` |
| `checkpoints/last.ckpt` | 39 | 4800 | 36.89 | `fa4a2b086cab2ea1060bc4ee6a84a41710a4acc49800c24316559368adbf87f4` |

63 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys.

| Metric | Value |
|---|---|
| val/loss | 1.1367 |
| val/CER | **36.77** |
| missed keys (val/IER) | 11.81 |
| wrong keys (val/SER) | 21.87 |
| extra keys (val/DER) | 3.10 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Trajectory vs run 04 (val CER; train CER is measured with augmentation)

| Epoch | LR | Run 06 train / val | Run 04 train / val |
|---|---|---|---|
| 6 | 1.8e-3 | 63.6 / **52.0** | 95.1 / 90.9 |
| 10 | 3.0e-3 | 52.0 / 48.9 | 56.7 / 56.8 |
| 14 | 2.9e-3 | 52.8 / 54.9 | 51.0 / 52.4 |
| 20 | 2.3e-3 | 48.3 / 47.0 | 46.5 / 48.7 |
| 25 | 1.5e-3 | 46.4 / 46.2 | 42.9 / **38.6** |
| 30 | 7.5e-4 | 41.8 / 39.5 | 39.4 / 36.2 |
| 38 | 3.4e-5 | 38.4 / 36.8 | 35.6 / 34.1 |

## Observations

- **More capacity did not help at this learning rate.** The model is 2.6× larger than run 04 but 3.2 points worse.
- **It starts faster, then stalls.** It escapes the blank plateau earliest of any run (val CER < 90 at epoch 5) and is far ahead of run 04 at epoch 6. Then, during epochs 8–25 while the LR is at or near its 3e-3 peak, both **train** and val CER stop improving (~47–56%). Val loss even rises from 1.49 (ep 12) to 1.77 (ep 14). It only improves again once cosine decay brings the LR below ~1.5e-3.
- **This looks like LR-limited optimization, not lack of capacity or overfitting.** Train CER stalls along with val CER, and train ≈ val throughout (38.3 vs 36.9 at the end). Likely reason: lr 3e-3 was picked for the 1.22M-param GRU. Larger and deeper recurrent models usually need a smaller step size, and the clip at 1.0 does not stop sustained noisy steps.
- **Errors look like run 04's** (missed 11.8 vs 10.5, wrong 21.9 vs 19.4), just slightly worse across the board.

## Implication

The capacity comparison against TDS is still open. Testing it fairly needs this model trained with a lower peak LR (e.g. 1e-3, TDS's own default). That is a candidate follow-up run (not yet run).

## Caveats

A single seed. Epoch-to-epoch val swings of ±4 points at high LR mean the 3.2-point gap to run 04 is within plausible seed noise. Treat "bigger is not better here" as a hypothesis to confirm, not a result.
