"""Create a tiny Grasp-Anything++-shaped dataset for integration tests.

The generated samples are deliberately simple and must never be reported as a
benchmark. They exercise manifests, scene pairing, training, checkpoints, and
evaluation without access to the licensed dataset.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def create_synthetic_release(
    output: Path,
    scenes: int = 8,
    image_size: int = 128,
) -> tuple[Path, Path]:
    """Write base and plus-plus release trees and return their roots."""

    if scenes < 2:
        raise ValueError("At least two scenes are required for a scene-level split")
    if image_size < 64:
        raise ValueError("image_size must be at least 64")

    base_root = output / "grasp-anything"
    annotation_root = output / "grasp-anything++" / "seen"
    image_dir = base_root / "image"
    grasp_dir = annotation_root / "positive_grasp"
    instruction_dir = annotation_root / "grasp_instructions"
    for directory in (image_dir, grasp_dir, instruction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    centers = (image_size * 0.3, image_size * 0.7)
    colors = ((220, 70, 70), (60, 110, 230))
    names = ("red block", "blue block")
    for scene_index in range(scenes):
        scene_id = f"synthetic_{scene_index:03d}"
        image = Image.new("RGB", (image_size, image_size), color=(235, 235, 235))
        draw = ImageDraw.Draw(image)
        vertical_shift = (scene_index % 3 - 1) * image_size * 0.05
        center_y = image_size * 0.5 + vertical_shift
        object_width = image_size * 0.28
        object_height = image_size * 0.22
        for object_id, (center_x, color, name) in enumerate(
            zip(centers, colors, names, strict=True)
        ):
            draw.rounded_rectangle(
                (
                    center_x - object_width / 2,
                    center_y - object_height / 2,
                    center_x + object_width / 2,
                    center_y + object_height / 2,
                ),
                radius=max(2, image_size // 32),
                fill=color,
            )
            stem = f"{scene_id}_{object_id}_0"
            grasp = torch.tensor(
                [[1.0, center_x, center_y, object_width, object_height, 0.0]],
                dtype=torch.float32,
            )
            torch.save(grasp, grasp_dir / f"{stem}.pt")
            instructions = [
                f"grasp the {name}",
                f"pick up the object on the {'left' if object_id == 0 else 'right'}",
            ]
            with (instruction_dir / f"{stem}.pkl").open("wb") as file:
                pickle.dump(instructions, file)
        image.save(image_dir / f"{scene_id}.jpg", quality=95)
    return base_root, annotation_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    base_root, annotation_root = create_synthetic_release(
        args.output,
        scenes=args.scenes,
        image_size=args.image_size,
    )
    print(
        json.dumps(
            {
                "base_root": str(base_root.resolve()),
                "annotation_root": str(annotation_root.resolve()),
                "scenes": args.scenes,
                "samples": args.scenes * 2,
                "benchmark_data": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
