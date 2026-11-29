"""PyTorch dataset backed by an explicit Grasp-Anything++ JSONL manifest."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from sgf_grasp.geometry.grasp import GraspRectangle, draw_dense_targets


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records


def load_grasps(path: str | Path, scale: float = 1.0) -> list[GraspRectangle]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    tensor = payload if isinstance(payload, torch.Tensor) else torch.as_tensor(payload)
    if tensor.ndim != 2 or tensor.shape[1] != 6:
        raise ValueError(f"Expected [N,6] grasp tensor in {path}, got {tuple(tensor.shape)}")
    return [GraspRectangle.from_grasp_anything(row.tolist()).scaled(scale) for row in tensor]


class GraspAnythingPlusPlusDataset(Dataset[dict[str, Any]]):
    """Load RGB images, real instructions, and dense grasp targets."""

    def __init__(
        self,
        manifest: str | Path,
        image_size: int = 224,
        normalize: bool = True,
        include_targets: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.records = read_jsonl(self.manifest_path)
        self.image_size = image_size
        self.normalize = normalize
        self.include_targets = include_targets
        if image_size <= 0:
            raise ValueError("image_size must be positive")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        source_width = int(record["image_width"])
        source_height = int(record["image_height"])
        if source_width != source_height:
            raise ValueError(
                f"Only square resize is currently supported; {record['sample_id']} is "
                f"{source_width}x{source_height}"
            )
        with Image.open(record["image_path"]) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR,
            )
            image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            image_tensor = (image_tensor - mean) / std

        instructions = record["instructions"]
        if not instructions:
            raise ValueError(f"No instructions for {record['sample_id']}")
        # Multiple strings in one file are paraphrases for the same annotated
        # target. Cycling by index is deterministic across workers and runs.
        instruction = instructions[index % len(instructions)]
        sample = {
            "image": image_tensor,
            "instruction": instruction,
            "sample_id": record["sample_id"],
            "grasp_path": record["grasp_path"],
            "source_width": source_width,
            "source_height": source_height,
        }
        if self.include_targets:
            scale = self.image_size / source_width
            grasps = load_grasps(record["grasp_path"], scale=scale)
            dense = draw_dense_targets(grasps, (self.image_size, self.image_size))
            sample["targets"] = {
                name: torch.from_numpy(value).unsqueeze(0)
                for name, value in dense.items()
            }
        return sample


class PairedGraspAnythingDataset(Dataset[dict[str, Any]]):
    """Add one deterministic same-scene negative grasp region per sample.

    Different objects are always preferred. Same-object/different-part pairs
    are disabled by default because they may describe overlapping valid grasps.
    """

    def __init__(
        self,
        manifest: str | Path,
        image_size: int = 224,
        normalize: bool = True,
        allow_same_object_parts: bool = False,
        max_region_overlap: float = 0.5,
    ) -> None:
        self.base = GraspAnythingPlusPlusDataset(manifest, image_size, normalize)
        self.records = self.base.records
        self.image_size = image_size
        self.max_region_overlap = max_region_overlap
        if not 0.0 <= max_region_overlap <= 1.0:
            raise ValueError("max_region_overlap must be in [0, 1]")

        by_scene: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(self.records):
            by_scene[record["scene_id"]].append(index)
        self.negative_indices: list[int | None] = []
        for index, record in enumerate(self.records):
            candidates = [
                other
                for other in by_scene[record["scene_id"]]
                if self.records[other]["object_id"] != record["object_id"]
            ]
            if not candidates and allow_same_object_parts:
                candidates = [
                    other
                    for other in by_scene[record["scene_id"]]
                    if other != index
                    and self.records[other]["part_id"] != record["part_id"]
                ]
            candidates.sort(key=lambda other: self.records[other]["sample_id"])
            if candidates:
                digest = hashlib.sha256(record["sample_id"].encode()).digest()
                selection = int.from_bytes(digest[:8], "big") % len(candidates)
                self.negative_indices.append(candidates[selection])
            else:
                self.negative_indices.append(None)

    @property
    def candidate_pair_fraction(self) -> float:
        valid = sum(index is not None for index in self.negative_indices)
        return valid / len(self.negative_indices) if self.negative_indices else 0.0

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.base[index]
        positive_quality = sample["targets"]["quality"]
        negative_quality = torch.zeros_like(positive_quality)
        negative_index = self.negative_indices[index]
        ranking_valid = False
        negative_sample_id = ""
        if negative_index is not None:
            negative_record = self.records[negative_index]
            positive_record = self.records[index]
            if negative_record["image_path"] != positive_record["image_path"]:
                raise ValueError(
                    "Same scene ID maps to different image paths: "
                    f"{positive_record['image_path']} vs {negative_record['image_path']}"
                )
            scale = self.image_size / int(negative_record["image_width"])
            negative_grasps = load_grasps(negative_record["grasp_path"], scale=scale)
            negative_maps = draw_dense_targets(
                negative_grasps,
                (self.image_size, self.image_size),
            )
            negative_quality = torch.from_numpy(negative_maps["quality"]).unsqueeze(0)
            positive_area = int((positive_quality > 0.5).sum().item())
            negative_area = int((negative_quality > 0.5).sum().item())
            overlap = int(
                ((positive_quality > 0.5) & (negative_quality > 0.5)).sum().item()
            )
            overlap_ratio = overlap / max(min(positive_area, negative_area), 1)
            ranking_valid = (
                positive_area > 0
                and negative_area > 0
                and overlap_ratio <= self.max_region_overlap
            )
            negative_sample_id = negative_record["sample_id"]
        sample["negative_quality"] = negative_quality
        sample["negative_sample_id"] = negative_sample_id
        sample["ranking_valid"] = torch.tensor(ranking_valid, dtype=torch.bool)
        return sample
