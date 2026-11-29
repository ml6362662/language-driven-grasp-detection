"""Train a controlled SGF-Grasp experiment from an explicit manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sgf_grasp.data.dataset import (
    GraspAnythingPlusPlusDataset,
    PairedGraspAnythingDataset,
)
from sgf_grasp.losses.dense import dense_grasp_loss, spatial_ranking_loss
from sgf_grasp.models.network import build_model
from sgf_grasp.models.text_encoder import FrozenClipTextEncoder
from sgf_grasp.runtime import load_yaml, select_device, set_seed


def _model_from_config(config: dict) -> torch.nn.Module:
    model_config = config["model"]
    return build_model(
        model_config["name"],
        image_channels=int(model_config["image_channels"]),
        base_channels=int(model_config["base_channels"]),
        text_dim=int(model_config["text_dim"]),
        fusion_dim=int(model_config["fusion_dim"]),
    )


def _compute_losses(
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    batch: dict,
    loss_config: dict,
) -> dict[str, torch.Tensor]:
    losses = dense_grasp_loss(
        predictions,
        targets,
        quality_weight=float(loss_config["quality_weight"]),
        angle_weight=float(loss_config["angle_weight"]),
        size_weight=float(loss_config["size_weight"]),
    )
    ranking_weight = float(loss_config.get("ranking_weight", 0.0))
    if ranking_weight > 0.0:
        if "attention" not in predictions:
            raise ValueError("ranking_weight > 0 requires the sgf_grasp spatial model")
        ranking = spatial_ranking_loss(
            predictions["attention"],
            targets["quality"],
            batch["negative_quality"].to(targets["quality"].device),
            margin=float(loss_config["ranking_margin"]),
            valid_mask=batch["ranking_valid"],
        )
        losses["loss"] = losses["loss"] + ranking_weight * ranking
        losses["ranking_loss"] = ranking
    return losses


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    text_encoder: FrozenClipTextEncoder | None,
    loader: DataLoader,
    device: torch.device,
    loss_config: dict,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        image = batch["image"].to(device)
        text = None
        if text_encoder is not None:
            text = text_encoder(list(batch["instruction"]), device)
        targets = {name: value.to(device) for name, value in batch["targets"].items()}
        predictions = model(image, text)
        losses = _compute_losses(predictions, targets, batch, loss_config)
        total += float(losses["loss"].item()) * image.shape[0]
        count += image.shape[0]
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--clip-local-files-only", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    set_seed(int(config["seed"]))
    device = select_device(args.device)
    data_config = config["data"]
    train_config = config["train"]
    train_manifest = args.train_manifest or Path(data_config["train_manifest"])
    val_manifest = args.val_manifest or Path(data_config["val_manifest"])
    dataset_class = (
        PairedGraspAnythingDataset
        if float(config["loss"].get("ranking_weight", 0.0)) > 0.0
        else GraspAnythingPlusPlusDataset
    )
    train_dataset = dataset_class(train_manifest, int(data_config["image_size"]))
    validation_dataset = dataset_class(val_manifest, int(data_config["image_size"]))
    if isinstance(train_dataset, PairedGraspAnythingDataset):
        print(
            json.dumps(
                {
                    "train_candidate_pair_fraction": train_dataset.candidate_pair_fraction,
                    "val_candidate_pair_fraction": validation_dataset.candidate_pair_fraction,
                }
            )
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=int(data_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=int(data_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    model = _model_from_config(config).to(device)
    text_encoder = None
    if config["model"]["name"] != "vision_only":
        text_encoder = FrozenClipTextEncoder.from_pretrained(
            config["model"]["clip_model"],
            local_files_only=args.clip_local_files_only,
        ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    requested_steps = args.max_steps or int(train_config["steps"])
    amp_enabled = bool(train_config["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "metrics.jsonl"

    step = 0
    model.train()
    while step < requested_steps:
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            text = None
            if text_encoder is not None:
                text = text_encoder(list(batch["instruction"]), device)
            targets = {
                name: value.to(device, non_blocking=True)
                for name, value in batch["targets"].items()
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                predictions = model(image, text)
                losses = _compute_losses(
                    predictions,
                    targets,
                    batch,
                    config["loss"],
                )
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % 100 == 0 or step == requested_steps:
                scalar_losses = {
                    key: float(value.item()) for key, value in losses.items()
                }
                metrics = {"step": step, **scalar_losses}
                with log_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(metrics) + "\n")
                print(json.dumps(metrics))
            if step >= requested_steps:
                break

    validation_loss = validate(
        model,
        text_encoder,
        validation_loader,
        device,
        config["loss"],
    )
    checkpoint = {
        "model": model.state_dict(),
        "config": config,
        "step": step,
        "validation_loss": validation_loss,
    }
    torch.save(checkpoint, args.output_dir / "last.pt")
    print(json.dumps({"step": step, "validation_loss": validation_loss, "device": str(device)}))


if __name__ == "__main__":
    main()
