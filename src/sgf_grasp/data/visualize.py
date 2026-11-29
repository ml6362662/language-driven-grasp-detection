"""Render real image-instruction-grasp triples for data auditing."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from sgf_grasp.data.dataset import load_grasps, read_jsonl


def visualize_record(record: dict, output: Path) -> None:
    with Image.open(record["image_path"]) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = ["#ff3b30", "#34c759", "#007aff", "#ffcc00", "#af52de"]
    for index, grasp in enumerate(load_grasps(record["grasp_path"])):
        points = [tuple(map(float, point)) for point in grasp.corners()]
        draw.line(points + [points[0]], fill=colors[index % len(colors)], width=3)
        draw.ellipse(
            (grasp.x - 2, grasp.y - 2, grasp.x + 2, grasp.y + 2),
            fill=colors[index % len(colors)],
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    metadata = output.with_suffix(".json")
    metadata.write_text(
        json.dumps(
            {
                "sample_id": record["sample_id"],
                "instructions": record["instructions"],
                "image_path": record["image_path"],
                "grasp_path": record["grasp_path"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.manifest)
    random.Random(args.seed).shuffle(records)
    selected = records[: min(args.count, len(records))]
    for index, record in enumerate(selected):
        visualize_record(record, args.output_dir / f"{index:03d}_{record['sample_id']}.jpg")
    print(f"Wrote {len(selected)} audited samples to {args.output_dir}")


if __name__ == "__main__":
    main()
