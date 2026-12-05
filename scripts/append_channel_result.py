#!/usr/bin/env python3
"""Extract final val/test CER from a Lightning run log and append one CSV row."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

FIELDS = [
    "mode", "keep_per_wrist", "total_active_channels", "train_seed", "mask_seed",
    "epochs", "best_val_CER", "test_CER", "elapsed_minutes", "checkpoint", "log_path",
]


def last_metric(text: str, name: str) -> str:
    # train.py pretty-prints a dictionary containing val_metrics/test_metrics.
    # Depending on Lightning version, metric values may be plain floats or
    # tensors represented as tensor(0.123, device=...).
    number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    pattern = re.compile(
        rf"['\"]?{re.escape(name)}['\"]?\s*:\s*(?:tensor\(\s*)?"
        + number
    )
    matches = pattern.findall(text)
    return matches[-1] if matches else ""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--train-seed", required=True)
    p.add_argument("--mask-seed", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--elapsed-minutes", type=int, default=0)
    p.add_argument("--mode", choices=["trained", "inference_only"], default="trained")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--csv", default="reports/channel_ablation_results.csv")
    args = p.parse_args()

    log_path = Path(args.log)
    text = log_path.read_text(errors="replace")
    val_cer = last_metric(text, "val/CER")
    test_cer = last_metric(text, "test/CER")
    ckpt = args.checkpoint
    if not ckpt:
        match = re.search(r"['\"]best_checkpoint['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
        if match:
            ckpt = match.group(1)

    if not val_cer and not test_cer:
        print(f"WARNING: could not parse final CER values from {log_path}; add them manually to the CSV.")

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "mode": args.mode,
            "keep_per_wrist": args.k,
            "total_active_channels": 2 * args.k,
            "train_seed": args.train_seed,
            "mask_seed": args.mask_seed,
            "epochs": args.epochs,
            "best_val_CER": val_cer,
            "test_CER": test_cer,
            "elapsed_minutes": args.elapsed_minutes,
            "checkpoint": ckpt,
            "log_path": str(log_path),
        })
    print(f"Appended result row to {csv_path}: val_CER={val_cer or 'NA'}, test_CER={test_cer or 'NA'}")


if __name__ == "__main__":
    main()
