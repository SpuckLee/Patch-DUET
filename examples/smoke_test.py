"""Run a data-free forward pass through Patch-DUET."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from patch_duet import PatchDUETClassifier, PatchDUETConfig, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch-DUET smoke test.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=800)
    parser.add_argument("--channels", type=int, default=36)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    device = torch.device(args.device)
    config = PatchDUETConfig(
        seq_len=args.seq_len,
        enc_in=args.channels,
        d_model=args.d_model,
    )
    model = PatchDUETClassifier(config, num_classes=args.num_classes).to(device)
    model.eval()

    x = torch.randn(args.batch_size, args.seq_len, args.channels, device=device)
    with torch.no_grad():
        logits, aux_loss, features = model(x, return_features=True)

    print(f"input:    {tuple(x.shape)}")
    print(f"logits:   {tuple(logits.shape)}")
    print(f"features: {tuple(features.shape)}")
    print(f"aux_loss: {float(aux_loss):.6f}")
    print(f"params:   {count_parameters(model):,}")


if __name__ == "__main__":
    main()
