# Memorization pre-checks for runs 06 and 07 (2026-11-30)

Protocol as in `../../01-gru/memorization_test.md`: 8 fixed train windows, no augmentation, Adam lr 3e-3,
clip 1.0, 1000 steps, GPU otherwise idle.

```
PYTHONPATH=experiments/06-bigru2x360-ln/memorization:. python experiments/06-bigru2x360-ln/memorization/memo_overfit.py 1000 3e-3 1.0 360 bigru2_ln
PYTHONPATH=experiments/06-bigru2x360-ln/memorization:. python experiments/06-bigru2x360-ln/memorization/memo_overfit.py 1000 3e-3 1.0 224 hybrid
```

| Variant | Params | Loss @200 | Loss @500 | Loss @1000 | First exact decode of item 1 |
|---|---|---|---|---|---|
| Run 06: BiGRU 2×360 + LN | 5.26M | 1.264 | 0.083 | 0.001 | step 500 |
| Run 07: TDS×2 → BiGRU 2×224 + LN | 5.10M | 2.459 | 0.760 | 0.080 | step 1000 |
| (ref) TDS baseline, lr 1e-3 | 5.29M | 0.716 | 0.001 | 0.000 | step 300 |
| (ref) BiGRU 1×256 + LN (run 04) | 2.03M | 0.002 | 0.000 | 0.000 | step 200 |

Both pass. The hybrid memorizes more slowly than either pure model on one batch.
