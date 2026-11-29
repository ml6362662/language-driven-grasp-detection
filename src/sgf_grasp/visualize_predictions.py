"""Render model predictions, valid grasps, and language attention overlays."""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from sgf_grasp.data.dataset import GraspAnythingPlusPlusDataset, load_grasps
from sgf_grasp.geometry.grasp import decode_dense_prediction, is_successful_grasp
from sgf_grasp.models.network import build_model
from sgf_grasp.models.text_encoder import FrozenClipTextEncoder
from sgf_grasp.runtime import select_device


def _draw_rectangle(
    draw: ImageDraw.ImageDraw,
    grasp,
    color: str,
    width: int,
) -> None:
    points = [tuple(map(float, point)) for point in grasp.corners()]
    draw.line(points + [points[0]], fill=color, width=width)
    radius = 2
    draw.ellipse(
        (grasp.x - radius, grasp.y - radius, grasp.x + radius, grasp.y + radius),
        fill=color,
    )


def _overlay_heatmap(image: Image.Image, values: np.ndarray) -> Image.Image:
    values = cv2.resize(
        values.astype(np.float32),
        image.size,
        interpolation=cv2.INTER_LINEAR,
    )
    minimum = float(values.min())
    maximum = float(values.max())
    normalized = (values - minimum) / max(maximum - minimum, 1e-8)
    heatmap_bgr = cv2.applyColorMap(
        np.rint(normalized * 255.0).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap = Image.fromarray(cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB))
    return Image.blend(image, heatmap, alpha=0.42)


def _select_indices(
    dataset: GraspAnythingPlusPlusDataset,
    count: int,
    seed: int,
    sample_ids: list[str],
    result_path: Path | None,
) -> list[int]:
    index_by_id = {
        record["sample_id"]: index for index, record in enumerate(dataset.records)
    }
    if sample_ids:
        missing = [sample_id for sample_id in sample_ids if sample_id not in index_by_id]
        if missing:
            raise KeyError(f"Sample IDs absent from manifest: {missing}")
        return [index_by_id[sample_id] for sample_id in sample_ids]

    generator = random.Random(seed)
    if result_path is None:
        indices = list(range(len(dataset)))
        generator.shuffle(indices)
        return indices[:count]

    result = json.loads(result_path.read_text(encoding="utf-8"))
    successes = []
    failures = []
    for row in result["predictions"]:
        index = index_by_id.get(row["sample_id"])
        if index is None:
            continue
        (successes if row["success"] else failures).append(index)
    generator.shuffle(successes)
    generator.shuffle(failures)
    success_count = min((count + 1) // 2, len(successes))
    failure_count = min(count - success_count, len(failures))
    selected = successes[:success_count] + failures[:failure_count]
    if len(selected) < count:
        selected_set = set(selected)
        remaining = [
            index
            for index in successes + failures
            if index not in selected_set
        ]
        selected.extend(remaining[: count - len(selected)])
    generator.shuffle(selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, help="Balance selected successes/failures.")
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-local-files-only", action="store_true")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")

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
    selected = _select_indices(
        dataset,
        args.count,
        args.seed,
        args.sample_id,
        args.result,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for output_index, dataset_index in enumerate(selected):
            sample = dataset[dataset_index]
            record = dataset.records[dataset_index]
            image_tensor = sample["image"].unsqueeze(0).to(device)
            text = None
            if text_encoder is not None:
                text = text_encoder([sample["instruction"]], device)
            outputs = model(image_tensor, text)
            quality = torch.sigmoid(outputs["quality"])[0, 0].cpu().numpy()
            prediction = decode_dense_prediction(
                quality=quality,
                cos=outputs["cos"][0, 0].cpu().numpy(),
                sin=outputs["sin"][0, 0].cpu().numpy(),
                width=outputs["width"][0, 0].cpu().numpy(),
                height=outputs["height"][0, 0].cpu().numpy(),
            )
            scale = image_size / sample["source_width"]
            targets = load_grasps(sample["grasp_path"], scale=scale)
            success = is_successful_grasp(
                prediction,
                targets,
                iou_threshold=float(config["evaluation"]["iou_threshold"]),
                angle_threshold_deg=float(
                    config["evaluation"]["angle_threshold_deg"]
                ),
            )

            with Image.open(record["image_path"]) as source:
                base = source.convert("RGB").resize(
                    (image_size, image_size),
                    resample=Image.Resampling.BILINEAR,
                )
            map_name = "attention" if "attention" in outputs else "quality"
            if map_name == "attention":
                map_tensor = F.interpolate(
                    outputs["attention"],
                    size=(image_size, image_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                map_values = map_tensor.cpu().numpy()
            else:
                map_values = quality
            panels = [base.copy(), _overlay_heatmap(base, map_values)]
            prediction_color = "#007aff" if success else "#ff3b30"
            for panel in panels:
                draw = ImageDraw.Draw(panel)
                for target in targets:
                    _draw_rectangle(draw, target, "#34c759", width=2)
                _draw_rectangle(draw, prediction, prediction_color, width=4)

            caption_height = 58
            canvas = Image.new(
                "RGB",
                (2 * image_size, image_size + caption_height),
                color="white",
            )
            canvas.paste(panels[0], (0, caption_height))
            canvas.paste(panels[1], (image_size, caption_height))
            draw = ImageDraw.Draw(canvas)
            status = "SUCCESS" if success else "FAILURE"
            title = f"GT green | prediction {'blue' if success else 'red'} | {status}"
            draw.text((4, 3), title, fill="black")
            instruction_lines = textwrap.wrap(sample["instruction"], width=68)[:2]
            draw.multiline_text((4, 20), "\n".join(instruction_lines), fill="black")
            draw.text((image_size + 4, 3), f"Normalized {map_name} heatmap", fill="black")

            stem = f"{output_index:03d}_{sample['sample_id']}"
            canvas.save(args.output_dir / f"{stem}.jpg", quality=95)
            (args.output_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "sample_id": sample["sample_id"],
                        "instruction": sample["instruction"],
                        "success": success,
                        "map": map_name,
                        "prediction": {
                            "x": prediction.x,
                            "y": prediction.y,
                            "w": prediction.w,
                            "h": prediction.h,
                            "theta_deg": prediction.theta_deg,
                            "score": prediction.score,
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    print(json.dumps({"rendered": len(selected), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
