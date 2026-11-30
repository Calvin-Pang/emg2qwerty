# Recurrent-model experiments: summary (subject 89335547, val split only)

All runs: 40 epochs, seed 1501, batch 32, 4 s windows, default augmentation, linear warmup (10 ep)
+ cosine LR schedule, greedy CTC decoding, 1× L4. **The test set has not been evaluated.**
Metric naming: in this repo `IER` = **missed** keys and `DER` = **extra** keys.

| Run | Model | LN | Peak LR | Clip | Params | Val CER < 90 from | Best val CER | Missed | Wrong | Extra | Real-time capable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [01](01-gru/README.md) | GRU 1×256 | – | 1e-3 | – | 1.22M | never | 99.71 | 99.69 | 0.02 | 0.00 | yes |
| [03](03-gru-noln/README.md) | GRU 1×256 | – | 3e-3 | 1.0 | 1.22M | ep 21 | 67.57 | 58.04 | 9.22 | 0.31 | yes |
| [02](02-gru-ln/README.md) | GRU 1×256 | ✓ | 3e-3 | 1.0 | 1.22M | ep 14 | 50.22 | 29.24 | 19.96 | 1.02 | yes |
| [05](05-gru2-ln/README.md) | GRU 2×256 | ✓ | 3e-3 | 1.0 | 1.62M | ep 11 | 42.18 | 14.24 | 24.99 | 2.95 | yes |
| [04](04-bigru-ln/README.md) | BiGRU 1×256 | ✓ | 3e-3 | 1.0 | 2.03M | ep 7 | **33.54** | 10.52 | 19.38 | 3.63 | no |
| TDS baseline (teammate) | TDS conv | – | 1e-3 | – | – | – | **21.80** | 6.03* | 14.16 | 1.62* | ~100 ms lookahead |

\*The teammate's missed/extra columns still need checking against `val/IER`/`val/DER`.
Parameter counts are rounded state-dict sizes. The TDS count was not measured here.

## Findings so far

1. **The default GRU collapses to blank** (run 01). The data pipeline is not at fault: TDS memorizes a fixed batch in 300 steps while the GRU barely does ([01-gru/memorization_test.md](01-gru/memorization_test.md)). Observed cause: slow escape from the CTC blank plateau. The GRU input gates saturate on unnormalized features, and the fixed cosine schedule decays the LR before the escape.
2. **The optimization fixes are additive.** lr 3e-3 + clipping (99.7 → 67.6) and input LayerNorm (→ 50.2). Each makes the model escape earlier, which leaves more high-LR epochs to improve.
3. **Capacity and context then dominate.** All fixed models underfit (train CER ≈ val CER). Depth gives −8 points (run 05), and bidirectionality gives −16.7 points (run 04), mostly by cutting missed keys.
4. **The gap to TDS is now mainly wrong keys** (19–25 vs 14), i.e. *which* key, not *whether* a key.

## Open caveats

- A single seed per configuration. Val CER moves ±3–5 points between epochs at high LR.
- Faster-escaping models get more effective training under the fixed schedule, so "better architecture" and "trains faster" are partly confounded.
- Runs 04/05 have more parameters than run 02.
