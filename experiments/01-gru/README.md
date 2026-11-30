# Experiment 01: GRU-CTC (single user, 40 epochs)

**Status:** completed. The model collapsed to predicting (almost) only CTC blanks.
**Run dir:** `logs/2026-11-29/10-55-01/` (git-ignored, local only)
**Stdout log:** [`gru-40epochs.log`](gru-40epochs.log) (console output incl. final validate)
**Code:** branch `eric-gru`, commit `e0ba953` ("Add GRU Module and Model"), clean tree at launch apart from the untracked log
**Hardware:** 1× NVIDIA L4, about 1 min per epoch, about 40 min total (10:55 to 11:35, 2026-11-29)

## Command

```
python -m emg2qwerty.train model=gru_ctc trainer.max_epochs=40 +trainer.limit_test_batches=0
```

(Reconstructed from `hydra_configs/overrides.yaml`. The test set was **not** evaluated: `limit_test_batches=0`.)

## Configuration

Full resolved config: [`hydra_configs/config.yaml`](hydra_configs/config.yaml). Overrides: [`hydra_configs/overrides.yaml`](hydra_configs/overrides.yaml).

| Item | Value |
|---|---|
| User / split | `single_user` (89335547): 16 train sessions, 1 val, 1 test |
| Module | `GRUCTCModule` |
| Front end | `SpectrogramNorm(32)` → `MultiBandRotationInvariantMLP(in=528, mlp=[384], bands=2)` → flatten (768) |
| Encoder | `nn.GRU(768 → 256)`, **1 layer, unidirectional**, no dropout |
| Head | `Linear(256 → 99)` + `LogSoftmax` |
| Params | ≈1.22 M (state-dict elements, incl. buffers) |
| Window / padding | 8000 samples (4 s) / [1800, 200] |
| Features | LogSpectrogram n_fft=64, hop=16; train aug: band rotation ±1, temporal jitter 120, SpecAugment (3×25 time, 2×4 freq) |
| Optimizer | Adam, lr 1e-3, no weight decay, **no gradient clipping** |
| LR schedule | LinearWarmupCosineAnnealing: warmup 10 epochs from 1e-8, cosine to 1e-6 at epoch 40 |
| Batch size | 32 (120 train steps/epoch) |
| Decoder | `CTCGreedyDecoder` |
| Seed | 1501 |

## Checkpoints

| File | Epoch | Global step | val/CER | SHA-256 |
|---|---|---|---|---|
| `checkpoints/epoch=37-step=4560.ckpt` (best, monitor `val/CER` min) | 37 | 4560 | 99.712 | `1c1643c24c602f428aac5a90a347b6a213a25f787b7a7743339a382463e5231a` |
| `checkpoints/last.ckpt` | 39 | 4800 | 99.756 | `d65c313f18b376f756f20e885e88b123412c167f8c74df2233599683a15fa8b2` |

Both are 14.7 MB.

## Validation results (best checkpoint, final `trainer.validate`)

| Metric | Value |
|---|---|
| val/loss | 2.3773 |
| val/CER | **99.712** |
| val/IER | 99.690 |
| val/DER | 0.000 |
| val/SER | 0.022 |
| test | not run |

Per-epoch numbers: [`val_metrics_per_epoch.csv`](val_metrics_per_epoch.csv).

### How to read these numbers

`CharacterErrorRates` calls `Levenshtein.editops(prediction, target)`, which counts the edits that turn the **prediction** into the **target**. An empty prediction therefore scores 100% *IER* ("insertions") and 0% DER. IER ≈ CER ≈ 99.7% means the greedy decoder output is almost empty: the model emits blank at nearly every frame.

### Trajectory

- **Epoch 0** (lr ≈ 1e-8): CER 920%, loss 142. The untrained net emits many random characters.
- **Epochs 1–29:** CER exactly 100%. The net has learned "always blank". Loss falls slowly from 3.8 to 2.5.
- **Epochs 30–39:** a few characters start to appear (val CER 99.96 → 99.71). Loss reaches 2.38. By then cosine decay had cut the LR from 2.5e-4 (epoch 30) to 3.7e-6 (epoch 39), so the run ends before it escapes the plateau.

## Diagnosis

The pipeline is correct (the TDS baseline memorizes a fixed batch in 300 steps). The GRU as configured optimizes too slowly to leave the CTC blank plateau within this schedule. Its gates saturate on unnormalized MLP output, and the LR is low for it. LayerNorm before the GRU + lr 3e-3 + grad clip 1.0 makes it memorize as fast as TDS. Details and reproduction: [`memorization_test.md`](memorization_test.md).
