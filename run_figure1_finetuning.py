import csv
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "checkpoints/partner_baseline/epoch=119-step=14400.ckpt"
OUT = ROOT / "logs/individual_channel_ablation/fine_tuning"
CSV_PATH = OUT / "figure1_finetuning_results.csv"

EPOCHS = 5
LR = "0.0001"
SEED = "1501"
FIELDS = ["channel", "val_cer", "test_cer", "checkpoint", "status"]


def save_rows(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    temp_path = CSV_PATH.with_suffix(".tmp")
    with temp_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, CSV_PATH)


def load_rows():
    if not CSV_PATH.exists():
        return []
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def extract_metric(output, metric):
    pattern = rf"{re.escape(metric)}\s+│\s+([0-9]+(?:\.[0-9]+)?)"
    matches = re.findall(pattern, output)
    if not matches:
        raise RuntimeError(f"Could not find {metric} in command output.")
    return float(matches[-1])


def run_and_log(command, log_path):
    print(f"\nRunning: {' '.join(command)}", flush=True)
    output_parts = []

    with log_path.open("a") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            output_parts.append(line)

        return_code = process.wait()

    output = "".join(output_parts)
    if return_code != 0:
        raise RuntimeError(
            f"Command failed with exit code {return_code}. "
            f"See log: {log_path}"
        )
    return output


def training_command(channel, train_dir):
    return [
        sys.executable, "-m", "emg2qwerty.train",
        "user=single_user",
        "model=tds_conv_ctc",
        "transforms=specified_channel_ablation",
        "lr_scheduler=linear_warmup_cosine_annealing",
        "train=true",
        "+run_test=false",
        f"checkpoint='{BASELINE}'",
        f"seed={SEED}",
        f"trainer.max_epochs={EPOCHS}",
        "trainer.accelerator=mps",
        "trainer.devices=1",
        "batch_size=2",
        "num_workers=0",
        f"optimizer.lr={LR}",
        "lr_scheduler.scheduler.warmup_epochs=1",
        f"lr_scheduler.scheduler.max_epochs={EPOCHS}",
        "lr_scheduler.scheduler.warmup_start_lr=0.000001",
        "lr_scheduler.scheduler.eta_min=0.000001",
        f"channel_mask.ablate_channels=[{channel}]",
        f"hydra.run.dir={train_dir.relative_to(ROOT)}",
        "hydra.job.chdir=true",
    ]


def evaluation_command(channel, checkpoint, eval_dir):
    return [
        sys.executable, "-m", "emg2qwerty.train",
        "user=single_user",
        "model=tds_conv_ctc",
        "transforms=specified_channel_ablation",
        "train=false",
        f"checkpoint='{checkpoint}'",
        f"seed={SEED}",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "batch_size=1",
        "num_workers=0",
        f"channel_mask.ablate_channels=[{channel}]",
        f"hydra.run.dir={eval_dir.relative_to(ROOT)}",
        "hydra.job.chdir=true",
    ]


def main():
    if not BASELINE.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {BASELINE}")

    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()

    # Remove any previous channel-5 row so the MPS-trained pilot is used.
    rows = [r for r in rows if int(r["channel"]) != 5]

    mps_pilot = (
        OUT / "pilot_channel_05_5ep_mps_fallback"
        / "checkpoints" / "epoch=4-step=9590.ckpt"
    )
    if not mps_pilot.is_file():
        raise FileNotFoundError(f"MPS channel-5 pilot not found: {mps_pilot}")

    # Re-evaluate the MPS-trained pilot on CPU for a consistent workflow.
    channel5_eval_dir = OUT / "test_pilot_channel_05_5ep_cpu"
    channel5_log = OUT / "channel_05_pilot_cpu_evaluation.log"
    channel5_output = run_and_log(
        evaluation_command(5, mps_pilot, channel5_eval_dir),
        channel5_log,
    )
    channel5_val = extract_metric(channel5_output, "val/CER")
    channel5_test = extract_metric(channel5_output, "test/CER")

    rows.append({
        "channel": 5,
        "val_cer": channel5_val,
        "test_cer": channel5_test,
        "checkpoint": str(mps_pilot),
        "status": "complete",
    })
    rows.sort(key=lambda r: int(r["channel"]))
    save_rows(rows)

    completed = {
        int(r["channel"])
        for r in rows
        if r.get("status") == "complete"
    }

    print(f"Results CSV: {CSV_PATH}")
    print(f"Already completed: {sorted(completed)}")
    print("Channels to run:", [c for c in range(1, 32) if c not in completed])

    for channel in range(1, 32):
        if channel in completed:
            print(f"\nSkipping channel {channel}: already recorded.")
            continue

        tag = f"channel_{channel:02d}"
        train_dir = OUT / tag
        eval_dir = OUT / f"test_{tag}"
        train_log = OUT / f"{tag}_training.log"
        eval_log = OUT / f"{tag}_testing.log"
        checkpoint_dir = train_dir / "checkpoints"

        print(f"\n{'=' * 65}\nCHANNEL {channel}/31 — FINE-TUNING\n{'=' * 65}")

        # train.py automatically resumes from last.ckpt in this run directory.
        train_output = run_and_log(
            training_command(channel, train_dir),
            train_log,
        )
        val_cer = extract_metric(train_output, "val/CER")

        # Prefer the best validation checkpoint for final evaluation.
        best_checkpoints = [
            p for p in checkpoint_dir.glob("*.ckpt")
            if p.name != "last.ckpt"
        ]
        if not best_checkpoints:
            raise RuntimeError(
                f"No best checkpoint found for channel {channel}: "
                f"{checkpoint_dir}"
            )
        best_checkpoint = max(
            best_checkpoints, key=lambda p: p.stat().st_mtime
        )

        print(f"\n{'=' * 65}\nCHANNEL {channel}/31 — CPU EVALUATION\n{'=' * 65}")
        eval_output = run_and_log(
            evaluation_command(channel, best_checkpoint, eval_dir),
            eval_log,
        )
        eval_val_cer = extract_metric(eval_output, "val/CER")
        test_cer = extract_metric(eval_output, "test/CER")

        rows = [r for r in rows if int(r["channel"]) != channel]
        rows.append({
            "channel": channel,
            "val_cer": eval_val_cer,
            "test_cer": test_cer,
            "checkpoint": str(best_checkpoint),
            "status": "complete",
        })
        rows.sort(key=lambda r: int(r["channel"]))
        save_rows(rows)
        completed.add(channel)

        print(
            f"\nSaved channel {channel}: "
            f"validation CER={eval_val_cer:.4f}%, "
            f"test CER={test_cer:.4f}%"
        )
        print(f"Progress: {len(completed)}/31 channels complete.")
        print(f"Results saved to: {CSV_PATH}")

    print("\nFigure 1 fine-tuning runs are complete.")
    print(f"Final results: {CSV_PATH}")


if __name__ == "__main__":
    main()
