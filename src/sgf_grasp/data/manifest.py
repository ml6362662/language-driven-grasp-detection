"""Build explicit JSONL manifests for Grasp-Anything++.

The public release stores annotations per ``scene_object_part`` tuple. A
manifest makes those relationships inspectable and prevents train/test leakage
from being hidden inside a dataset class.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    scene_id: str
    object_id: int
    part_id: int
    official_group_id: str
    split: str
    image_path: str
    grasp_path: str
    instruction_path: str
    instructions: list[str]
    grasp_count: int
    image_width: int
    image_height: int


def parse_annotation_stem(stem: str) -> tuple[str, int, int]:
    """Parse ``scene_object_part`` from the right so scene IDs may contain `_`."""

    try:
        scene_id, object_id, part_id = stem.rsplit("_", 2)
        if not scene_id:
            raise ValueError
        return scene_id, int(object_id), int(part_id)
    except ValueError as error:
        raise ValueError(
            f"Expected annotation name '<scene>_<object_id>_<part_id>', got {stem!r}"
        ) from error


def _flatten_instruction_payload(payload: Any) -> list[str]:
    if isinstance(payload, str):
        value = payload.strip()
        return [value] if value else []
    if isinstance(payload, dict):
        preferred = ["instruction", "instructions", "query", "queries", "prompt", "text"]
        for key in preferred:
            if key in payload:
                result = _flatten_instruction_payload(payload[key])
                if result:
                    return result
        result: list[str] = []
        for value in payload.values():
            result.extend(_flatten_instruction_payload(value))
        return list(dict.fromkeys(result))
    if isinstance(payload, (list, tuple, set)):
        result = []
        for value in payload:
            result.extend(_flatten_instruction_payload(value))
        return list(dict.fromkeys(result))
    return []


def load_instructions(path: Path) -> list[str]:
    """Load all string instructions from a trusted dataset pickle."""

    with path.open("rb") as file:
        payload = pickle.load(file)  # noqa: S301 - official dataset is a trusted input
    instructions = _flatten_instruction_payload(payload)
    if not instructions:
        raise ValueError(f"No textual instruction found in {path}")
    return instructions


def _find_image(image_dir: Path, scene_id: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = image_dir / f"{scene_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _validate_grasp_tensor(path: Path) -> int:
    grasps = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(grasps, torch.Tensor):
        grasps = torch.as_tensor(grasps)
    if grasps.ndim != 2 or grasps.shape[1] != 6:
        raise ValueError(f"Expected grasp tensor [N, 6] in {path}, got {tuple(grasps.shape)}")
    if grasps.shape[0] == 0:
        raise ValueError(f"No positive grasps found in {path}")
    return int(grasps.shape[0])


def build_manifest(
    base_root: Path,
    annotation_root: Path,
    split: str,
    split_file: Path | None = None,
    strict: bool = True,
) -> tuple[list[SampleRecord], list[str]]:
    """Scan a release directory and return validated records and diagnostics."""

    image_dir = base_root / "image"
    grasp_dir = annotation_root / "positive_grasp"
    instruction_dir = annotation_root / "grasp_instructions"
    for directory in (image_dir, grasp_dir, instruction_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Required dataset directory does not exist: {directory}")

    selected_groups: set[str] | None = None
    if split_file is not None:
        with split_file.open("rb") as file:
            payload = pickle.load(file)  # noqa: S301 - pinned upstream split file
        if not isinstance(payload, (list, tuple, set)) or not all(
            isinstance(value, str) for value in payload
        ):
            raise ValueError(f"Expected a sequence of string IDs in {split_file}")
        selected_groups = set(payload)

    records: list[SampleRecord] = []
    diagnostics: list[str] = []
    grasp_paths = sorted(grasp_dir.glob("*.pt"))
    if not grasp_paths:
        raise FileNotFoundError(f"No .pt grasp annotations found in {grasp_dir}")

    for grasp_path in grasp_paths:
        try:
            scene_id, object_id, part_id = parse_annotation_stem(grasp_path.stem)
            official_group_id = f"{scene_id}_{object_id}"
            if selected_groups is not None and official_group_id not in selected_groups:
                continue
            image_path = _find_image(image_dir, scene_id)
            instruction_path = instruction_dir / f"{grasp_path.stem}.pkl"
            if image_path is None:
                raise FileNotFoundError(f"No image found for scene {scene_id!r}")
            if not instruction_path.is_file():
                raise FileNotFoundError(f"Missing instruction file: {instruction_path}")
            instructions = load_instructions(instruction_path)
            grasp_count = _validate_grasp_tensor(grasp_path)
            with Image.open(image_path) as image:
                image_width, image_height = image.size
            records.append(
                SampleRecord(
                    sample_id=grasp_path.stem,
                    scene_id=scene_id,
                    object_id=object_id,
                    part_id=part_id,
                    official_group_id=official_group_id,
                    split=split,
                    image_path=str(image_path.resolve()),
                    grasp_path=str(grasp_path.resolve()),
                    instruction_path=str(instruction_path.resolve()),
                    instructions=instructions,
                    grasp_count=grasp_count,
                    image_width=image_width,
                    image_height=image_height,
                )
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError, pickle.PickleError) as error:
            message = f"{grasp_path}: {error}"
            if strict:
                raise RuntimeError(message) from error
            diagnostics.append(message)
    if selected_groups is not None and not records:
        raise RuntimeError(
            f"None of the {len(selected_groups)} IDs from {split_file} matched {grasp_dir}"
        )
    return records, diagnostics


def manifest_summary(records: Iterable[SampleRecord]) -> dict[str, int | float]:
    materialized = list(records)
    scene_counts = Counter(record.scene_id for record in materialized)
    paired_samples = sum(count for count in scene_counts.values() if count >= 2)
    return {
        "samples": len(materialized),
        "scenes": len(scene_counts),
        "objects": len({(record.scene_id, record.object_id) for record in materialized}),
        "instructions": sum(len(record.instructions) for record in materialized),
        "grasps": sum(record.grasp_count for record in materialized),
        "samples_in_multi_instruction_scenes": paired_samples,
        "multi_instruction_sample_fraction": (
            paired_samples / len(materialized) if materialized else 0.0
        ),
    }


def write_jsonl(records: Iterable[SampleRecord], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument(
        "--split-file",
        type=Path,
        help="Optional upstream .obj file containing '<scene>_<object>' IDs.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip invalid samples and report them instead of stopping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records, diagnostics = build_manifest(
        base_root=args.base_root,
        annotation_root=args.annotation_root,
        split=args.split,
        split_file=args.split_file,
        strict=not args.allow_missing,
    )
    write_jsonl(records, args.output)
    print(json.dumps(manifest_summary(records), indent=2, ensure_ascii=False))
    if diagnostics:
        print(f"Skipped {len(diagnostics)} invalid samples:")
        for message in diagnostics:
            print(f"- {message}")


if __name__ == "__main__":
    main()
