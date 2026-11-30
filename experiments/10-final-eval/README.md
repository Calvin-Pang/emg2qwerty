# Experiment 10: final evaluation

Evaluates saved checkpoints only (no training) with [`eval.sh`](eval.sh) (`train=False`). Each command's
console output is in `run<NN>_<decoder>_<split>.log`, and start/end times are in `progress.out`.

## Selection rule (fixed 2026-11-30 ~09:30, before any test-set evaluation)

1. **Candidates:** run 08 (BiGRU 2×360 + LN, lr 1e-3) and run 09 (TDS×2 → BiGRU 2×224 + LN, lr 1e-3),
   each with greedy decoding and with beam search + 6-gram character LM (`decoder=ctc_beam`, repo defaults:
   beam 50, LM weight 2.0, insertion bonus 2.0). No decoder parameters are tuned.
2. **Final model and decoder = the candidate with the lowest val CER** (best checkpoint of each run).
   If two candidates are within 0.1 CER on val, prefer greedy (simpler).
3. **The test set is evaluated once per reported configuration**, after step 2:
   - the final model + decoder, plus the other finalist with the same decoder (as a robustness check);
   - greedy test CER for every run 01–09 best checkpoint, for the comparison table.
   Test numbers are reported but **not used to change the selection**, and no further models are
   trained after the test evaluation.
4. **Comparison with TDS:** greedy vs greedy (TDS: val 21.80, test 24.01, teammate's report).
   If the final pick uses LM decoding, its greedy numbers are reported alongside, and the LM gain is
   presented as a decoding effect, not an architecture effect.

## Results

To be filled in after evaluation.
