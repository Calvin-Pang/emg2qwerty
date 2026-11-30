# Experiment 04: bidirectional GRU-CTC + LayerNorm, peak lr 3e-3, grad clip 1.0

**Status:** completed. Best val CER is **33.54%** (run 02 unidirectional: 50.22%, TDS baseline: 21.80%).
**Run dir:** `logs/2026-11-30/05-32-05/` (git-ignored, local only)
**Stdout log:** [`bigru-ln-40epochs.log`](bigru-ln-40epochs.log)
**Code:** tag `exp04-bigru-ln` = commit `7fd8dee` (clean tree at launch)
**Launch:** [`../run_04_05.sh`](../run_04_05.sh) in tmux session `runs`, chained with run 05
**Hardware:** 1× NVIDIA L4, about 29 min (05:32 to 06:00, 2026-11-30)
**Pre-check:** [`memorization/RESULTS.md`](memorization/RESULTS.md) (exact memorization by step 200)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  +module.input_norm=true optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0 +module.bidirectional=true
```

## The only difference from run 02

| Setting | Run 02 | Run 04 |
|---|---|---|
| GRU direction | forward only | **forward + backward**, outputs concatenated (512 → Linear → 99) |
| Parameters | 1.22M | 2.03M |
| Everything else | same | same |

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=39-step=4800.ckpt` (best by val/CER; identical to `last.ckpt`) | 39 | 4800 | 33.540 | `ffc12bd736fae902def31d11f5f460d02f88b14ab357ed03fda85daf3ff0474d` |

24.4 MB each.

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys (see [`../02-gru-ln/README.md`](../02-gru-ln/README.md)).

| Metric | Value |
|---|---|
| val/loss | 1.0574 |
| val/CER | **33.54** |
| missed keys (val/IER) | 10.52 |
| wrong keys (val/SER) | 19.38 |
| extra keys (val/DER) | 3.63 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Comparison

| Run | Model | First epoch val CER < 90 | Best val CER | Missed | Wrong | Extra | Final train CER |
|---|---|---|---|---|---|---|---|
| 01 | GRU | never | 99.71 | 99.69 | 0.02 | 0.00 | 99.79 |
| 03 | GRU, lr 3e-3 + clip | 21 | 67.57 | 58.04 | 9.22 | 0.31 | 72.49 |
| 02 | GRU + LN, lr 3e-3 + clip | 14 | 50.22 | 29.24 | 19.96 | 1.02 | 53.91 |
| **04** | **BiGRU + LN, lr 3e-3 + clip** | **7** | **33.54** | 10.52 | 19.38 | 3.63 | 35.37 |
| TDS | teammate, defaults | n/a | 21.80 | | 14.16 | | |

## Observations

- **Future context is worth about 17 CER points for the GRU** (50.2 → 33.5).
- **Almost all of the gain is fewer missed keys** (29.2 → 10.5). Wrong keys hardly change (20.0 → 19.4). Seeing what comes after a frame mainly helps the model decide *that* a key was pressed. It barely helps decide *which* key.
- **It escapes the blank plateau twice as fast** (val CER < 90 at epoch 7 vs 14) and was at 58% by epoch 8.
- **It still underfits.** Final train CER (35.4%, with augmentation) is no better than val (33.5%). The best checkpoint is the final epoch, and val CER was still falling when the LR ran out.
- **The remaining gap to TDS (11.7 points) is now mostly wrong keys** (19.4 vs 14.2) and extra keys (3.6 vs TDS's ~1.6, if the teammate's column mapping is right).

## Caveats

- **Not usable for real-time decoding.** The backward GRU needs the whole window or session before it can output anything. TDS has only ~100 ms of lookahead. Part of the gain over the unidirectional GRU therefore comes from information a real-time decoder wouldn't have.
- **Two confounds.** Run 04 has 66% more parameters than run 02, and it escapes the plateau sooner, which gives it more high-LR epochs. Some of the 17 points may come from capacity or training time rather than direction. Run 05 (2-layer unidirectional, 1.62M params) partly controls for capacity.
- A single seed.
