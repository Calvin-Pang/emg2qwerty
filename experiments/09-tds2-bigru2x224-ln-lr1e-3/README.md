# Experiment 09: CNN+RNN hybrid (TDS conv ×2 → BiGRU 2×224 + LN), peak lr **1e-3**

**Status:** completed. Best val CER is **17.01%**, statistically tied with run 08 (pure BiGRU 2×360, 17.12%). Both are well below TDS (21.80%).
**Run dir:** `logs/2026-11-30/08-39-13/` (git-ignored, local only)
**Stdout log:** [`tds2-bigru2x224-ln-lr1e-3-40epochs.log`](tds2-bigru2x224-ln-lr1e-3-40epochs.log)
**Code:** tag `exp09-tds2-bigru2x224-ln-lr1e-3` = commit `df15dc4` (model code identical to `d5095a8`; clean tree at launch)
**Launch:** [`../run_09.sh`](../run_09.sh) in tmux session `run09` ([`../run_09.out`](../run_09.out))
**Hardware:** 1× NVIDIA L4, about 31 min (08:39 to 09:10, 2026-11-30)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=1e-3 +trainer.gradient_clip_val=1.0 \
  +module.num_layers=2 +module.bidirectional=true module.hidden_size=224 \
  module._target_=emg2qwerty.lightning.TDSGRUCTCModule +module.block_channels=[24,24] +module.kernel_width=32
```

## The only difference from run 07

Peak LR 3e-3 → **1e-3**. Same model (5.10M params), clip, schedule shape and seed.

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=36-step=4440.ckpt` (best by val/CER) | 36 | 4440 | 17.014 | `893e409841e5849ed1b1241e36b868be59da889ae5754aee605ece22bedc6f9f` |
| `checkpoints/last.ckpt` | 39 | 4800 | 17.28 | `fb506f439b72f67a055dea8431a6462c55481e68097c4eea302aea8c0e014896` |

61 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys.

| Metric | Value |
|---|---|
| val/loss | 0.5829 |
| val/CER | **17.01** |
| missed keys (val/IER) | 2.57 |
| wrong keys (val/SER) | 12.25 |
| extra keys (val/DER) | 2.19 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Comparison with run 08 (both lr 1e-3, ~5.2M params)

| | Run 08: BiGRU 2×360 | Run 09: TDS×2 → BiGRU 2×224 |
|---|---|---|
| Best val CER (epoch) | 17.12 (38) | **17.01** (36) |
| Mean val CER, epochs 32–39 | **17.41** (sd 0.25) | 17.55 (sd 0.40) |
| Missed / wrong / extra | 3.94 / **11.12** / 2.06 | **2.57** / 12.25 / 2.19 |
| Val CER at epochs 20 / 25 | 24.9 / 21.0 | **22.6 / 19.7** |
| Final train CER (with aug) | 11.8 | 9.5 |

- **A tie.** The best-epoch difference (0.11) is smaller than either run's epoch-to-epoch spread over the last 8 epochs (sd 0.25–0.40). Averaged over epochs 32–39, run 08 is slightly lower.
- **The hybrid learns faster mid-training** (about 1–2 points ahead at epochs 10–25), but both converge to the same place by epoch 40.
- **The error profiles differ.** The hybrid has fewer missed keys (2.6 vs 3.9) but more wrong keys (12.3 vs 11.1). At this LR the conv front end no longer reduces wrong keys, unlike at lr 3e-3 (run 07 vs 06).
- **The hybrid overfits a bit more** (train 9.5 vs val 17.3, gap 7.8; run 08 gap 5.5).

## What this changes

At lr 3e-3 the conv front end looked worth 14 points (run 07 vs 06). At the right LR, it is worth about 0. Its earlier benefit was mostly making the larger recurrent model **trainable at a too-high LR** (the TDS blocks have internal LayerNorm and residual paths), not a better representation for the final model.

## Caveats

A single seed for both runs. Not real-time capable (bidirectional).
