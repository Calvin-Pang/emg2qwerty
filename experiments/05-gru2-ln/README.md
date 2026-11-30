# Experiment 05: 2-layer GRU-CTC + LayerNorm, peak lr 3e-3, grad clip 1.0

**Status:** completed. Best val CER is **42.18%** (run 02 1-layer: 50.22%, run 04 BiGRU: 33.54%, TDS: 21.80%).
**Run dir:** `logs/2026-11-30/06-00-46/` (git-ignored, local only)
**Stdout log:** [`gru2-ln-40epochs.log`](gru2-ln-40epochs.log)
**Code:** tag `exp05-gru2-ln` = commit `7fd8dee` (clean tree at launch)
**Launch:** [`../run_04_05.sh`](../run_04_05.sh) in tmux session `runs`, started automatically after run 04 ([`../run_04_05.out`](../run_04_05.out))
**Hardware:** 1× NVIDIA L4, about 28 min (06:00 to 06:29, 2026-11-30)
**Pre-check:** [`../04-bigru-ln/memorization/RESULTS.md`](../04-bigru-ln/memorization/RESULTS.md) (exact memorization by step 400)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0 +module.num_layers=2
```

## The only difference from run 02

| Setting | Run 02 | Run 05 |
|---|---|---|
| Stacked GRU layers | 1 | **2** (unidirectional, dropout 0 between layers) |
| Parameters | 1.22M | 1.62M |
| Everything else | same | same |

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=36-step=4440.ckpt` (best by val/CER) | 36 | 4440 | 42.180 | `abf054d8f3f032a77ff3b6abf967f1f64cb3ea72064b16361d64a4e72c9718fa` |
| `checkpoints/last.ckpt` | 39 | 4800 | 42.36 | `54ea9374c7e29ce80dfcb29abce73b066ec0a3e29d1e2986016f8be0f933127f` |

19.4 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys (see [`../02-gru-ln/README.md`](../02-gru-ln/README.md)).

| Metric | Value |
|---|---|
| val/loss | 1.2965 |
| val/CER | **42.18** |
| missed keys (val/IER) | 14.24 |
| wrong keys (val/SER) | 24.99 |
| extra keys (val/DER) | 2.95 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv). The full comparison is in [`../SUMMARY.md`](../SUMMARY.md).

## Observations

- **Depth helps without future context.** 2 layers vs 1: 50.2 → 42.2 (−8.0 points) for +0.40M params. This is the best model so far that **can decode in real time** (unidirectional).
- **The bidirectional GRU is still clearly better** (33.5). Run 04 has +0.81M params over run 02 and gains −16.7 points, so it gains more per added parameter than depth does. Capacity alone does not explain run 04's advantage, which suggests future context itself matters. This is suggestive only: one seed each, and the parameter counts don't match.
- **Deeper and bidirectional models differ in which errors they reduce.** Missed keys: run 02 29.2 → run 05 14.2 → run 04 10.5. Wrong keys *rise* for run 05 (25.0 vs 20.0 and 19.4). The 2-layer model attempts many more keys but is less precise about which key.
- **It escapes later than run 04** (val CER < 90 at epoch 11 vs 7) but earlier than run 02 (14). The memorization pre-check had predicted it would be a little slower than 1 layer.
- **It still underfits.** Final train CER is 45.5% vs val 42.4%.
