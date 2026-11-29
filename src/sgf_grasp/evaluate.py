"""Evaluate top-1 rotated grasp success on one explicit manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sgf_grasp.data.dataset import GraspAnythingPlusPlusDataset, load_grasps
from sgf_grasp.geometry.grasp import decode_dense_prediction, is_successful_grasp
from sgf_grasp.models.network import build_model
from sgf_grasp.models.text_encoder import FrozenClipTextEncoder
from sgf_grasp.runtime import select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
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
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    rows = []
    successes = 0
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            text = None
            if text_encoder is not None:
                text = text_encoder(list(batch["instruction"]), device)
            outputs = model(image, text)
            quality = torch.sigmoid(outputs["quality"]).cpu().numpy()
            cosine = outputs["cos"].cpu().numpy()
            sine = outputs["sin"].cpu().numpy()
            width = outputs["width"].cpu().numpy()
            height = outputs["height"].cpu().numpy()
            for index in range(image.shape[0]):
                prediction = decode_dense_prediction(
                    quality=quality[index, 0],
                    cos=cosine[index, 0],
                    sin=sine[index, 0],
                    width=width[index, 0],
                    height=height[index, 0],
                )
                scale = image_size / int(batch["source_width"][index].item())
                targets = load_grasps(batch["grasp_path"][index], scale=scale)
                success = is_successful_grasp(
                    prediction,
                    targets,
                    iou_threshold=float(config["evaluation"]["iou_threshold"]),
                    angle_threshold_deg=float(
                        config["evaluation"]["angle_threshold_deg"]
                    ),
                )
                successes += int(success)
                rows.append(
                    {
                        "sample_id": batch["sample_id"][index],
                        "instruction": batch["instruction"][index],
                        "success": success,
                        "prediction": {
                            "x": prediction.x,
                            "y": prediction.y,
                            "w": prediction.w,
                            "h": prediction.h,
                            "theta_deg": prediction.theta_deg,
                            "score": prediction.score,
                        },
                    }
                )
    result = {
        "samples": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows) if rows else float("nan"),
        "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {key: value for key, value in result.items() if key != "predictions"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
