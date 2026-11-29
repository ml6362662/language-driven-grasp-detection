"""Evaluate two different target instructions on the same scene image."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from sgf_grasp.data.dataset import GraspAnythingPlusPlusDataset, load_grasps, read_jsonl
from sgf_grasp.geometry.grasp import (
    GraspRectangle,
    decode_dense_prediction,
    is_successful_grasp,
)
from sgf_grasp.models.network import build_model
from sgf_grasp.models.text_encoder import FrozenClipTextEncoder
from sgf_grasp.runtime import select_device


def _decode_batch(outputs: dict[str, torch.Tensor]) -> list[GraspRectangle]:
    grasps: list[GraspRectangle] = []
    batch_size = outputs["quality"].shape[0]
    for index in range(batch_size):
        maps = {
            "quality": torch.sigmoid(outputs["quality"])[index, 0].cpu().numpy(),
            "cos": outputs["cos"][index, 0].cpu().numpy(),
            "sin": outputs["sin"][index, 0].cpu().numpy(),
            "width": outputs["width"][index, 0].cpu().numpy(),
            "height": outputs["height"][index, 0].cpu().numpy(),
        }
        grasps.append(decode_dense_prediction(**maps))
    return grasps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of prompt pairs per model forward pass.",
    )
    parser.add_argument("--clip-local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model_config = config["model"]
    model = build_model(
        model_config["name"],
        image_channels=int(model_config["image_channels"]),
        base_channels=int(model_config["base_channels"]),
        text_dim=int(model_config["text_dim"]),
        fusion_dim=int(model_config["fusion_dim"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    text_encoder = None
    if model_config["name"] != "vision_only":
        text_encoder = FrozenClipTextEncoder.from_pretrained(
            model_config["clip_model"],
            local_files_only=args.clip_local_files_only,
        ).to(device)

    image_size = int(config["data"]["image_size"])
    dataset = GraspAnythingPlusPlusDataset(
        args.manifest,
        image_size=image_size,
        include_targets=False,
    )
    index_by_id = {
        record["sample_id"]: index for index, record in enumerate(dataset.records)
    }
    pairs = read_jsonl(args.pairs)
    if not pairs:
        raise ValueError(f"No prompt-switch pairs in {args.pairs}")

    rows = []
    pair_successes = 0
    individual_successes = 0
    center_distances = []
    with torch.no_grad():
        for start in range(0, len(pairs), args.batch_size):
            pair_batch = pairs[start : start + args.batch_size]
            samples = []
            for pair in pair_batch:
                try:
                    sample_a = dataset[index_by_id[pair["sample_a"]]]
                    sample_b = dataset[index_by_id[pair["sample_b"]]]
                except KeyError as error:
                    raise KeyError(
                        f"Pair references a sample absent from {args.manifest}: {error}"
                    ) from error
                if sample_a["source_width"] != sample_b["source_width"]:
                    raise ValueError(
                        f"Pair {pair['pair_id']} has inconsistent source sizes"
                    )
                samples.extend((sample_a, sample_b))
            images = torch.stack([sample["image"] for sample in samples]).to(device)
            instructions = [sample["instruction"] for sample in samples]
            text = None
            if text_encoder is not None:
                text = text_encoder(instructions, device)
            predictions = _decode_batch(model(images, text))
            for pair_index, pair in enumerate(pair_batch):
                pair_samples = samples[2 * pair_index : 2 * pair_index + 2]
                pair_predictions = predictions[2 * pair_index : 2 * pair_index + 2]
                pair_instructions = instructions[2 * pair_index : 2 * pair_index + 2]
                successes = []
                for prediction, sample in zip(
                    pair_predictions, pair_samples, strict=True
                ):
                    scale = image_size / sample["source_width"]
                    targets = load_grasps(sample["grasp_path"], scale=scale)
                    successes.append(
                        is_successful_grasp(
                            prediction,
                            targets,
                            iou_threshold=float(
                                config["evaluation"]["iou_threshold"]
                            ),
                            angle_threshold_deg=float(
                                config["evaluation"]["angle_threshold_deg"]
                            ),
                        )
                    )
                pair_success = all(successes)
                pair_successes += int(pair_success)
                individual_successes += sum(successes)
                center_distance = math.hypot(
                    pair_predictions[0].x - pair_predictions[1].x,
                    pair_predictions[0].y - pair_predictions[1].y,
                )
                center_distances.append(center_distance)
                rows.append(
                    {
                        **pair,
                        "instructions": pair_instructions,
                        "individual_success": successes,
                        "pair_success": pair_success,
                        "prediction_center_distance_px": center_distance,
                    }
                )

    result = {
        "pairs": len(rows),
        "pair_successes": pair_successes,
        "pair_success_rate": pair_successes / len(rows),
        "individual_success_rate": individual_successes / (2 * len(rows)),
        "mean_prediction_center_distance_px": sum(center_distances) / len(center_distances),
        "details": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
