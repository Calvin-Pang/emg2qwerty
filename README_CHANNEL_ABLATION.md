# Channel-ablation experiment package

This package adds a controlled electrode-channel ablation to the UCLA Fall 2026 `emg2qwerty` course repository. It does **not** change the TDS-CTC model or the official subject split. This is the channel-ablation contribution, not the entire group final: the handout separately requires a baseline-versus-recurrent-architecture comparison (at least one RNN, LSTM, or GRU), which must be integrated by the team.

## What the experiment tests

The input contains two wrist bands with 16 electrodes each. Each run keeps exactly `K` channels per wrist and zeros the remaining raw EMG channels **before** the spectrogram is computed. The input tensor remains `(time, 2, 16)`, so the existing model's input width and downstream layers stay unchanged.

| Kept per wrist | Active channels total | Fraction of 32 |
|---:|---:|---:|
| 16 | 32 | 100% (full-channel baseline) |
| 12 | 24 | 75% |
| 8 | 16 | 50% |
| 4 | 8 | 25% |
| 2 | 4 | 12.5% |

For a fixed `MASK_SEED`, the subsets are deterministic and nested across K (the K=4 subset is contained in K=8, etc.). Each wrist gets its own subset. The same mask is used for train, validation, and test. The original split in `config/user/single_user.yaml` is left unchanged.

## Prepare the subject data

The handout provides subject 89335547 here: [UCLA Box subject-data download](https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg). Extract the session `.hdf5` files directly into `~/emg2qwerty/data/` (not inside an extra nested folder). The course split refers to 16 training sessions, one validation session, and one test session; filenames are defined in `config/user/single_user.yaml`.

From the repository root, confirm that the files are present:

```bash
ls data/*.hdf5 | wc -l
```

The runner will stop if `./data` is missing. It does not download the dataset automatically.

## Install into the existing repository

Unzip this package into the root of your local `emg2qwerty` clone so the paths merge into the repo:

```bash
cd ~/emg2qwerty
unzip ~/Downloads/channel_ablation_package.zip -d .
```

Expected additions:

```text
channel_ablation.py
config/transforms/channel_ablation.yaml
scripts/check_ctc_backend.py
scripts/run_channel_ablation.sh
scripts/run_inference_ablation.sh
scripts/append_channel_result.py
scripts/summarize_channel_ablation.py
reports/channel_ablation_report.tex
reports/references.bib
reports/channel_ablation_results.csv
```

Run the transform unit tests:

```bash
chmod +x scripts/run_channel_ablation.sh scripts/run_inference_ablation.sh
python -m pytest -q tests/test_channel_mask.py
```

The package was smoke-tested with PyTorch CPU tensors; the three transform tests passed. This verifies masking shape/count/reproducibility only, not end-to-end model training.

## Check the compute backend before training

The model uses `torch.nn.CTCLoss`. An available Apple MPS device does not guarantee that this operator supports both forward and backward on MPS. Run this check first:

```bash
python scripts/check_ctc_backend.py --device mps
```

If it fails, use CPU:

```bash
ACCELERATOR=cpu ./scripts/run_channel_ablation.sh
```

You can also test CPU fallback for unsupported MPS operators in a fresh shell:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 ACCELERATOR=mps ./scripts/run_channel_ablation.sh
```

Use MPS only if the CTC smoke test succeeds in your installed environment. If fallback is enabled, some operations may execute on CPU and reduce the speed benefit. The script defaults to CPU for compatibility.

## Run the trained ablation sweep

Start with one controlled seed and all five channel counts:

```bash
ACCELERATOR=cpu ./scripts/run_channel_ablation.sh
```

The default is 40 epochs, batch size 32, training seed 1501, mask seed 42, and K values `16 12 8 4 2`. The model, optimizer, learning-rate schedule, preprocessing, and user split otherwise come from the repository's Hydra configuration. The script uses `transforms=channel_ablation`; K=16 is an identity mask and serves as the full-channel control under the same transform pipeline. Each run changes into its own Hydra output directory (`hydra.job.chdir=true`), preventing a previous condition’s checkpoint from being reused.

For repeated training seeds (recommended when compute permits):

```bash
SEEDS="1501 1502 1503" ACCELERATOR=cpu ./scripts/run_channel_ablation.sh
```

To test a different random electrode subset while preserving nested K subsets, change the mask seed:

```bash
MASK_SEED=77 SEEDS="1501" ACCELERATOR=cpu ./scripts/run_channel_ablation.sh
```

To shorten a pilot run before committing to 40 epochs:

```bash
MAX_EPOCHS=2 K_VALUES="16 8" ACCELERATOR=cpu ./scripts/run_channel_ablation.sh
```

Do not report a 2-epoch pilot as the final comparison. For the course-aligned comparison, use 40 epochs or explain any compute-driven deviation.

## Optional: inference-only channel sensitivity

After training a full-channel checkpoint, this optional run masks channels only during validation/test. It measures how sensitive the trained 32-channel model is to missing electrodes, and is distinct from the trained ablation above (where each K model is retrained from scratch).

```bash
CHECKPOINT="logs/.../checkpoints/epoch=....ckpt" \
ACCELERATOR=cpu ./scripts/run_inference_ablation.sh
```

Use this as a supplemental analysis, not a replacement for training a separate model at each K.

## Results and plots

Training logs are saved under `logs/channel_ablation/`. CER metrics are parsed from the final summary and appended to:

```text
reports/channel_ablation_results.csv
```

Summarize the trained runs and plot validation CER against the total active channel count:

```bash
python scripts/summarize_channel_ablation.py --csv reports/channel_ablation_results.csv
```

Check the CSV for blank CER cells; if the Lightning log format prevented automatic parsing, copy the final `val/CER` and `test/CER` values from the corresponding `console.log` into the CSV. Use validation CER for comparisons/model selection. Keep the test split as held-out final evaluation; do not tune K, masks, epochs, or other settings based on test CER.

## Baseline reference versus measured results

The course handout reports an approximate **30% validation CER** for a 40-epoch, single-subject baseline run on Colab. This is a course-provided reference, not a measured result from your local environment and not a guaranteed target. The report deliberately leaves new CER values blank until the local run logs exist. Do not replace pending values with guessed numbers.

## Files

- `channel_ablation.py`: deterministic fixed-channel mask transform.
- `config/transforms/channel_ablation.yaml`: preserves the baseline transform pipeline and inserts the mask for all splits.
- `scripts/run_channel_ablation.sh`: trains K=16/12/8/4/2 models from scratch.
- `scripts/run_inference_ablation.sh`: optional post-hoc mask sensitivity evaluation.
- `scripts/check_ctc_backend.py`: checks CTC forward/backward on CPU/MPS/CUDA.
- `scripts/append_channel_result.py`: collects the final CER summary from each run.
- `scripts/summarize_channel_ablation.py`: aggregates repeated runs and plots CER.
- `reports/channel_ablation_report.tex`: report draft using the `neurips_2024` style required by the handout.
- `reports/channel_ablation_report.docx`: editable content draft; use the LaTeX file and course-provided NeurIPS style package for submission formatting.
- `reports/channel_ablation_results.csv`: results tracker.
