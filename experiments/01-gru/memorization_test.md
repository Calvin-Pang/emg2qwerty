# Why GRU-CTC predicts blanks: memorization test (2026-11-30)

Goal: decide whether the all-blank output of run `logs/2026-11-29/10-55-01` comes from a broken
pipeline (data, labels, CTC lengths, decoder) or from the GRU model failing to optimize.

Method: take **one fixed batch** (8 consecutive 4 s windows from train session 0, val transforms,
no augmentation). Train on it alone with constant-LR Adam and no scheduler. A model that can't
memorize 8 windows can't learn the full dataset.

Reproduce (from repo root, ~40 s each on an L4):

```
PYTHONPATH=experiments/01-gru/memorization:. python experiments/01-gru/memorization/memo_overfit.py STEPS LR CLIP HIDDEN ARCH
# ARCH in {gru, gru_ln, tds}; CLIP=0 disables clipping
```

## Steps and results

1. **Data sanity.** Inputs are (622, 8, 2, 16, 33). Targets are 17–24 characters per window (window 0 is empty: session start). About 27 frames per character, so CTC alignment is feasible.
2. **Untrained GRU.** Loss 392, P(blank) 0.013 (uniform is 0.010). Greedy decode is random characters. This matches epoch 0 of the run (CER 920%).
3. **Overfit, as configured** (GRU, lr 1e-3, no clip). The model collapses to all-blank by step 100 (P(blank) 0.976) and then crawls. At step 1500, loss is 0.96 and item 1 decodes to `'th'`.
4. **Control: TDS baseline**, same test. Exact decode by step 300, loss → 0. So the pipeline is fine and the problem is in the GRU branch.
5. **Gate saturation.** At init the GRU input has std 0.39 with no saturated gates. In the trained epoch-37 checkpoint the GRU input has std 0.78 and max 24. From the input term alone, 80% of update-gate and 44% of candidate pre-activations are beyond ±3. The checkpoint picks blank as argmax on 100% of frames.
6. **+ LayerNorm(768) before the GRU** (lr 1e-3). Much better: loss 0.10 at step 1500, decode `'the uick brown fox jum'`. Still on the blank plateau for about 400 steps.
7. **+ LayerNorm, lr 3e-3, clip 1.0.** Exact decode by step 300, the same speed as TDS.
8. **Plain GRU, lr 3e-3, clip 1.0** (ablation). Exact by step 800. A higher LR alone helps a lot, and LayerNorm halves the time again.

| Variant | Loss @300 | Loss @1500 | First exact decode of item 1 |
|---|---|---|---|
| TDS baseline, lr 1e-3 | 0.009 | 0.000 | step 300 |
| GRU as in run 01, lr 1e-3 | 2.55 | 0.963 | never (`'th'`) |
| GRU + LayerNorm, lr 1e-3 | 2.50 | 0.102 | not yet (1 char off) |
| GRU, lr 3e-3, clip 1 | 1.29 | 0.005 | step 800 |
| **GRU + LayerNorm, lr 3e-3, clip 1** | **0.007** | **0.000** | **step 300** |

## Conclusion

The pipeline is correct. The GRU, as configured, **optimizes too slowly to leave the CTC "all-blank"
plateau** within the 40-epoch schedule. The full run only started emitting characters at epoch ~30,
by which point cosine decay had taken the LR to ~2e-4 and falling. Contributing causes:

- unnormalized MLP→GRU input that grows during training and saturates the GRU gates;
- a learning rate (peak 1e-3, reached only after a 10-epoch warmup) that is low for this recurrent model;
- no gradient clipping. Clipping is less important here, but it is standard for RNNs and lets the higher LR stay stable.

Candidate changes for the next full run (not yet run, pending approval):
`LayerNorm(num_features)` before `GRUEncoder`, `optimizer.lr=3e-3`, `trainer.gradient_clip_val=1.0`.
Bidirectionality or more layers are separate questions for accuracy, not for the blank collapse.

Caveat: memorizing 8 windows shows that the model *can be optimized*. It does not show that it will *generalize*.
The full-data run is the real test.
