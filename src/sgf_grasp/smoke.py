"""Run a dependency-free synthetic forward/backward smoke test."""

from __future__ import annotations

import argparse
import json

import torch

from sgf_grasp.losses.dense import dense_grasp_loss
from sgf_grasp.models.network import build_model
from sgf_grasp.runtime import select_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    set_seed(42)
    device = select_device(args.device)
    model = build_model("sgf_grasp", base_channels=8, text_dim=32, fusion_dim=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    image = torch.randn(2, 3, 64, 64, device=device)
    text = torch.randn(2, 32, device=device)
    target_names = ("quality", "cos", "sin", "width", "height")
    targets = {
        name: torch.zeros(2, 1, 64, 64, device=device)
        for name in target_names
    }
    targets["quality"][:, :, 24:40, 24:40] = 1.0
    targets["cos"][:, :, 24:40, 24:40] = 1.0
    targets["width"][:, :, 24:40, 24:40] = 0.25
    targets["height"][:, :, 24:40, 24:40] = 0.10
    losses = []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        result = dense_grasp_loss(model(image, text), targets)
        result["loss"].backward()
        optimizer.step()
        losses.append(float(result["loss"].item()))
    if not all(torch.isfinite(torch.tensor(losses))):
        raise RuntimeError(f"Non-finite smoke-test losses: {losses}")
    print(json.dumps({"device": str(device), "steps": args.steps, "losses": losses}))


if __name__ == "__main__":
    main()
