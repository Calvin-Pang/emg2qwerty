# Memorization pre-checks for runs 04 and 05 (2026-11-30)

Same protocol as `../../01-gru/memorization_test.md`: one fixed batch of 8 train windows, no
augmentation, constant-LR Adam (lr 3e-3), grad clip 1.0, 1500 steps. These use the module flags in
`emg2qwerty` (commit with `num_layers`/`bidirectional`), not model surgery.

```
PYTHONPATH=experiments/04-bigru-ln/memorization:. python experiments/04-bigru-ln/memorization/memo_overfit.py 1500 3e-3 1.0 256 {bigru_ln|gru2_ln}
```

| Variant | Params | Loss @100 | Loss @300 | First exact decode of item 1 |
|---|---|---|---|---|
| GRU + LN, 1 layer (run 02 config) | 1.22M | n/a | 0.007 | step 300 |
| BiGRU + LN (run 04) | 2.03M | 0.229 | 0.001 | **step 200** |
| GRU + LN, 2 layers (run 05) | 1.62M | 2.108 | 0.589 | step 400 |

The BiGRU timing (149 s) was measured while run 02 shared the GPU. Step counts are unaffected.
