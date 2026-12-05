#!/usr/bin/env python3

import csv
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
BASELINE = ROOT / "checkpoints/partner_baseline/epoch=119-step=14400.ckpt"
OUT = ROOT / "logs/experiment2_random_channels"
CSV_PATH = OUT / "experiment2_results.csv"

FIELDS = [
    "active_channels",
    "trial",
    "subset_seed",
    "kept_channels",
    "ablated_channels",
    "val_CER",
    "test_CER",
    "elapsed_seconds",
    "status",
    "log_path",
]

def save_row(row):
    OUT.mkdir(parents=True, exist_ok=True)
    exists = CSV_PATH.exists()
    with CSV_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()

def completed_runs():
    done = set()
    if CSV_PATH.exists():
        with CSV_PATH.open() as f:
            for row in csv.DictReader(f):
                key = (int(row["active_channels"]), int(row["trial"]))
                if row["status"] == "complete":
                    done.add(key)
                else:
                    done.discard(key)
    return done

def extract_metric(output, name):
    pattern = rf"""['"]{re.escape(name)}['"]\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"""
    matches = re.findall(pattern, output)
    return matches[-1] if matches else ""

def main():
    if not BASELINE.exists():
        sys.exit(f"Baseline checkpoint not found: {BASELINE}")

    OUT.mkdir(parents=True, exist_ok=True)
    done = completed_runs()

    total = 156
    finished = len(done)

    print(f"Experiment 2: {finished}/{total} evaluations already complete.")
    print(f"Results: {CSV_PATH}")
    print("Using CPU, batch size 2, workers 0.")
    print("")

    for active in range(1, 33):
        trials = 1 if active == 32 else 5

        for trial in range(1, trials + 1):
            key = (active, trial)

            if key in done:
                print(f"Skipping {active} channels, trial {trial}: already complete.")
                continue

            subset_seed = 1501 + active * 100 + trial
            rng = random.Random(subset_seed)

            kept = sorted(rng.sample(range(1, 33), active))
            ablated = sorted(set(range(1, 33)) - set(kept))

            run_dir = OUT / f"active_{active:02d}" / f"trial_{trial:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)

            log_path = run_dir / "run.log"

            overrides = [
                "user=single_user",
                "model=tds_conv_ctc",
                "transforms=specified_channel_ablation",
                "train=false",
                f"checkpoint='{BASELINE}'",
                "trainer.accelerator=cpu",
                "trainer.devices=1",
                "batch_size=2",
                "num_workers=0",
                "seed=1501",
                f"channel_mask.ablate_channels=[{','.join(map(str, ablated))}]",
                f"hydra.run.dir={run_dir}",
                "hydra.job.chdir=true",
            ]

            command = [
                sys.executable, "-m", "emg2qwerty.train"
            ] + overrides

            print("=" * 65)
            print(
                f"Starting {finished + 1}/{total}: "
                f"{active} retained channels, trial {trial}/{trials}"
            )
            print(f"Kept channels: {kept}")
            print(f"Subset seed: {subset_seed}")

            start = time.monotonic()
            output = []

            with log_path.open("w") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )

                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    output.append(line)

                    if "Validation DataLoader" in line or "Testing DataLoader" in line:
                        print(line.rstrip())

                return_code = process.wait()

            elapsed = time.monotonic() - start
            output_text = "".join(output)

            val_cer = extract_metric(output_text, "val/CER")
            test_cer = extract_metric(output_text, "test/CER")

            success = (
                return_code == 0
                and val_cer != ""
                and test_cer != ""
            )

            row = {
                "active_channels": active,
                "trial": trial,
                "subset_seed": subset_seed,
                "kept_channels": ";".join(map(str, kept)),
                "ablated_channels": ";".join(map(str, ablated)),
                "val_CER": val_cer,
                "test_CER": test_cer,
                "elapsed_seconds": round(elapsed, 2),
                "status": "complete" if success else "failed",
                "log_path": str(log_path.relative_to(ROOT)),
            }

            save_row(row)

            if not success:
                print(f"FAILED. Inspect log: {log_path}")
                print("The result was recorded; rerun this script to retry.")
                sys.exit(1)

            finished += 1
            print(
                f"Completed {finished}/{total} | "
                f"Val CER: {val_cer}% | Test CER: {test_cer}% | "
                f"Time: {elapsed / 60:.1f} min"
            )

    print("")
    print("EXPERIMENT 2 COMPLETE")
    print(f"Results saved to: {CSV_PATH}")

if __name__ == "__main__":
    main()
