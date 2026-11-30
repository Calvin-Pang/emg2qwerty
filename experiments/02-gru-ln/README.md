# Experiment 02: GRU-CTC + input LayerNorm, peak lr 3e-3, grad clip 1.0

**Status:** completed. The model leaves the blank plateau, and best val CER is **50.22%** (run 01: 99.71%, TDS baseline: 21.80%).
**Run dir:** `logs/2026-11-30/03-38-50/` (git-ignored, local only)
**Stdout log:** [`gru-ln-40epochs.log`](gru-ln-40epochs.log)
**Code:** tag `exp02-gru-ln` = commit `1cfd28e` (clean tree at launch)
**Hardware:** 1× NVIDIA L4, about 29 min (03:38 to 04:07, 2026-11-30)
**Motivation:** the diagnosis in [`../01-gru/memorization_test.md`](../01-gru/memorization_test.md)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0
```

Full resolved config: [`hydra_configs/config.yaml`](hydra_configs/config.yaml).

## Changes from run 01 (everything else identical, incl. seed 1501, data, augmentation, schedule shape)

| Setting | Run 01 | Run 02 | Course topic |
|---|---|---|---|
| LayerNorm(768) before GRU | off | on | (d) normalization |
| Peak LR (warmup 10 ep, cosine to 1e-6) | 1e-3 | 3e-3 | (e) optimization |
| Gradient clipping (L2 norm) | none | 1.0 | (e)/(h) exploding gradients |

These settings came from a single-batch memorization test on training data. No val or test data was used to choose them.

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=36-step=4440.ckpt` (best by val/CER) | 36 | 4440 | 50.222 | `c5e341cf370d192421de0a872428de2c53d53666d99bb8f509aae59924ddd086` |
| `checkpoints/last.ckpt` | 39 | 4800 | 51.64 | `f32bc78023de2685ba4021d00f334ce9c280f224f2ab052928f78d0088aeb195` |

## Validation results (best checkpoint)

Metric names follow the repo code. `IER` counts **missed** keys and `DER` counts **extra** keys,
because `Levenshtein.editops(prediction, target)` treats the prediction as the source.

| Metric | Value |
|---|---|
| val/loss | 1.4168 |
| val/CER | **50.22** |
| missed keys (val/IER) | 29.24 |
| wrong keys (val/SER) | 19.96 |
| extra keys (val/DER) | 1.02 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Comparison

| Model | Best val CER | Missed | Wrong | Extra | First epoch emitting characters |
|---|---|---|---|---|---|
| TDS baseline (teammate, defaults) | 21.80 | see note | 14.16 | see note | n/a |
| GRU run 01 (defaults) | 99.71 | 99.69 | 0.02 | 0.00 | ~30 |
| **GRU run 02** | **50.22** | 29.24 | 19.96 | 1.02 | 8 |

Note: the teammate's report lists missed 6.03 / extra 1.62. Confirm that those columns come from `val/IER` / `val/DER` respectively before comparing them.

## Observations

- **The fix carries over to the full data.** Characters first appear at epoch 8 (run 01: epoch ~30). Val loss reaches 2.38 at epoch 9 (run 01's best, at epoch 36). CER falls steeply from 99.6% (epoch 10) to 63.9% (epoch 20).
- **The model underfits.** Train CER at the end is 53.9% with augmentation on, about the same as val CER (50–52%). The model hasn't fit the training set, so the remaining gap to TDS is capacity, context or training time, not overfitting.
- **Missed keys still dominate** (29% of the 50%). The model is still biased toward blank, the tail of the same plateau.
- **Val CER is noisy between epochs** (e.g. 63.3 → 65.1 → 58.5 at epochs 22–24) while LR is high. It steadies once cosine decay brings the LR below ~5e-4 (epochs 32+).
- **Still improving when the LR ran out.** Train CER was still falling at epoch 39 (LR ~1e-5). Under the fixed 40-epoch budget, most of the escape happened during the high-LR stretch, and the low-LR tail was spent on refinement.

## Limitations

- Three changes at once. The memorization test suggests LR and LayerNorm both matter; run 03 (no LayerNorm) is the full-data ablation.
- A single seed. Epoch-to-epoch val noise of ±3–5 CER points suggests seed variance could be a few points.
