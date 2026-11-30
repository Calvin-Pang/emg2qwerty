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
| [06](06-bigru2x360-ln/README.md) | BiGRU 2×360 | ✓ | 3e-3 | 1.0 | 5.26M | ep 5 | 36.77 | 11.81 | 21.87 | 3.10 | no |
| [04](04-bigru-ln/README.md) | BiGRU 1×256 | ✓ | 3e-3 | 1.0 | 2.03M | ep 7 | 33.54 | 10.52 | 19.38 | 3.63 | no |
| [07](07-tds2-bigru2x224-ln/README.md) | **TDS×2 → BiGRU 2×224** | ✓ | 3e-3 | 1.0 | 5.10M | ep 7 | **22.82** | **4.56** | 15.42 | 2.84 | no |
| TDS baseline (teammate) | TDS conv ×4 | – | 1e-3 | – | 5.29M | – | **21.80** | 6.03* | **14.16** | 1.62* | ~100 ms lookahead |
| 08 (running) | BiGRU 2×360 | ✓ | **1e-3** | 1.0 | 5.26M | | | | | | no |

\*The teammate's missed/extra columns still need checking against `val/IER`/`val/DER`.

## Findings so far

1. **The default GRU collapses to blank** (run 01). The data pipeline is not at fault: TDS memorizes a fixed batch in 300 steps while the GRU barely does ([01-gru/memorization_test.md](01-gru/memorization_test.md)). Observed cause: slow escape from the CTC blank plateau. The GRU input gates saturate on unnormalized features, and the fixed cosine schedule decays the LR before the escape.
2. **The optimization fixes are additive.** lr 3e-3 + clipping (99.7 → 67.6) and input LayerNorm (→ 50.2). Each makes the model escape earlier, which leaves more high-LR epochs to improve.
3. **Recurrent depth and bidirectionality help, but size alone doesn't.** Depth gives −8 (run 05) and bidirectionality −16.7 (run 04), mostly by cutting missed keys. Scaling the BiGRU to TDS's size *hurt* at lr 3e-3 (run 06: 36.8): train and val CER stalled at peak LR. Run 08 tests whether a lower LR fixes this.
4. **A conv front end closes the gap to TDS.** At equal size, TDS×2 → BiGRU reaches 22.8 (run 07) vs 36.8 for the pure BiGRU. Its error profile combines both parents: fewest missed keys of any model (BiGRU context), and wrong keys close to TDS (conv features).
5. **Memorization speed ≠ final quality.** The hybrid was the slowest passing model on the one-batch test but generalizes best.

## Open caveats

- A single seed per configuration. Val CER moves ±2–5 points between epochs at high LR, so gaps under ~3 points (e.g. run 07 vs TDS) aren't resolved.
- Faster-escaping models get more effective training under the fixed schedule, so "better architecture" and "trains faster" are partly confounded.
- The bidirectional models (04, 06, 07, 08) can't decode in real time. The GRU recipe (lr 3e-3 + clip) differs from TDS's (lr 1e-3, no clip).
- Deferred: beam search + character LM decoding (`decoder=ctc_beam`). Report it separately from greedy, for all models including TDS.
