# Experiment 03: GRU-CTC, peak lr 3e-3, grad clip 1.0, **no** LayerNorm (ablation of run 02)

**Status:** completed. Best val CER is **67.57%** (run 02 with LayerNorm: 50.22%, run 01: 99.71%, TDS: 21.80%).
**Run dir:** `logs/2026-11-30/04-49-54/` (git-ignored, local only)
**Stdout log:** [`gru-noln-40epochs.log`](gru-noln-40epochs.log)
**Code:** tag `exp03-gru-noln` = commit `6085a9c` (clean tree at launch). Launched by the user in tmux session `run03`.
**Hardware:** 1× NVIDIA L4, about 28 min (04:49 to 05:17, 2026-11-30)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0 \
  optimizer.lr=3e-3 +trainer.gradient_clip_val=1.0
```

Full resolved config: [`hydra_configs/config.yaml`](hydra_configs/config.yaml). `module.input_norm` is absent, so it takes the default `False`.

## The only difference from run 02

| Setting | Run 02 | Run 03 |
|---|---|---|
| LayerNorm(768) before GRU | on | **off** |
| Peak LR / clipping / everything else | 3e-3 / 1.0 / same | same |

## Checkpoints

| File | Epoch | Step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=37-step=4560.ckpt` (best by val/CER) | 37 | 4560 | 67.568 | `765be4218567c37b03eb20efbebee6e4a0b0d0be54d42b0b3e8d6cfb2b4171e3` |
| `checkpoints/last.ckpt` | 39 | 4800 | 68.32 | `a697e0f0ac7ca3bbf705da0c36b33d94f6e0ba319ee84a15a5dd8daf9e8350d1` |

## Validation results (best checkpoint)

`IER` = missed keys and `DER` = extra keys (see [`../02-gru-ln/README.md`](../02-gru-ln/README.md)).

| Metric | Value |
|---|---|
| val/loss | 1.6526 |
| val/CER | **67.57** |
| missed keys (val/IER) | 58.04 |
| wrong keys (val/SER) | 9.22 |
| extra keys (val/DER) | 0.31 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

## Comparison of runs 01–03

| Run | LayerNorm | Peak LR | Clip | First epoch val CER < 90 | Best val CER | Missed | Wrong | Extra | Final train CER |
|---|---|---|---|---|---|---|---|---|---|
| 01 | off | 1e-3 | none | never | 99.71 | 99.69 | 0.02 | 0.00 | 99.79 |
| 03 | off | 3e-3 | 1.0 | 21 | 67.57 | 58.04 | 9.22 | 0.31 | 72.49 |
| 02 | **on** | 3e-3 | 1.0 | **14** | **50.22** | 29.24 | 19.96 | 1.02 | 53.91 |
| TDS (teammate) | n/a | 1e-3 | none | n/a | 21.80 | | 14.16 | | |

## Observations

- **Higher LR + clipping alone gets the GRU out of the plateau** (run 01 → run 03: 99.7% → 67.6%).
- **LayerNorm adds a further 17 points** (run 03 → run 02: 67.6% → 50.2%). It also lets the model escape 7 epochs sooner (val CER < 90 at epoch 14 vs 21).
- **Run 03 is still mostly missing keys** (58 of its 67.6 points), so it is further from finishing the escape than run 02.
- **Like run 02, it underfits.** Final train CER is 72.5% and val is 67.6%.
- This agrees with the single-batch memorization test, where LR was the larger factor and LayerNorm sped it up again.

## Caveat: speed vs. final quality

With a fixed 40-epoch cosine schedule, a model that escapes later gets fewer high-LR epochs to improve afterwards. Run 03 had about 19 epochs after its escape and run 02 had 26. So these results show that LayerNorm makes the GRU **train faster** under this budget. They do *not* show that LayerNorm gives a better model given unlimited training. Separating the two would need longer runs (e.g. 80 epochs each), which would break comparability with the 40-epoch TDS baseline. A single seed each.
