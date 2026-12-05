#!/usr/bin/env python3
"""Summarize trained channel-ablation runs and optionally plot CER vs channels."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def parse_float(value: str) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="reports/channel_ablation_results.csv")
    p.add_argument("--plot", default="reports/channel_ablation_cer.png")
    args = p.parse_args()

    rows = list(csv.DictReader(Path(args.csv).open(newline="")))
    groups: dict[int, list[tuple[float, float | None]]] = defaultdict(list)
    for row in rows:
        if row.get("mode") != "trained":
            continue
        val = parse_float(row.get("best_val_CER", ""))
        test = parse_float(row.get("test_CER", ""))
        if val is not None:
            groups[int(row["total_active_channels"])].append((val, test))

    if not groups:
        print("No trained-run CER values found. Run experiments and check reports/channel_ablation_results.csv.")
        return

    print("Trained channel-ablation summary (CER; lower is better)")
    print("total_channels  n  val_mean  val_std  test_mean  test_std")
    plot_x, plot_y = [], []
    for channels in sorted(groups, reverse=True):
        vals = [v for v, _ in groups[channels]]
        tests = [t for _, t in groups[channels] if t is not None]
        mean_v = sum(vals) / len(vals)
        std_v = (sum((v - mean_v) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5
        mean_t = sum(tests) / len(tests) if tests else float("nan")
        std_t = (sum((t - mean_t) ** 2 for t in tests) / max(len(tests) - 1, 1)) ** 0.5 if tests else float("nan")
        print(f"{channels:14d} {len(vals):2d} {mean_v:8.4f} {std_v:8.4f} {mean_t:9.4f} {std_t:8.4f}")
        plot_x.append(channels)
        plot_y.append(mean_v)

    try:
        import matplotlib.pyplot as plt
        order = sorted(zip(plot_x, plot_y), key=lambda pair: pair[0])
        xs, ys = zip(*order)
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        ax.plot(xs, ys, marker="o")
        ax.set_xlabel("Active electrode channels (both wrists)")
        ax.set_ylabel("Validation character error rate")
        ax.set_title("Channel count vs. validation CER")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=180)
        print(f"Saved plot: {args.plot}")
    except ImportError:
        print("matplotlib is not installed; skipped plot generation.")


if __name__ == "__main__":
    main()
