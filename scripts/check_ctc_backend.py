#!/usr/bin/env python3
"""Check whether the installed PyTorch build can backpropagate CTCLoss on a device."""

import argparse
import sys

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        print("MPS is not available in this PyTorch/macOS environment.")
        return 2
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available in this environment.")
        return 2

    try:
        log_probs = torch.randn(40, 2, 8, device=device).log_softmax(-1)
        log_probs.requires_grad_(True)
        targets = torch.tensor([[1, 2, 3], [2, 4, 5]], dtype=torch.long, device=device)
        input_lengths = torch.tensor([40, 40], dtype=torch.long, device=device)
        target_lengths = torch.tensor([3, 3], dtype=torch.long, device=device)
        loss = torch.nn.CTCLoss(blank=0)(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        print(f"PASS: CTCLoss forward + backward worked on {device}; loss={loss.item():.6f}")
        return 0
    except Exception as exc:  # backend failures are the purpose of this diagnostic
        print(f"FAIL: CTCLoss did not complete on {device}: {type(exc).__name__}: {exc}")
        if device.type == "mps":
            print("Try CPU, or test PYTORCH_ENABLE_MPS_FALLBACK=1 in a fresh shell.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
