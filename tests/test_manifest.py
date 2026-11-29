import pickle
from pathlib import Path

import torch
from PIL import Image

from sgf_grasp.data.dataset import (
    GraspAnythingPlusPlusDataset,
    PairedGraspAnythingDataset,
)
from sgf_grasp.data.manifest import (
    build_manifest,
    load_instructions,
    manifest_summary,
    parse_annotation_stem,
)
from sgf_grasp.data.pairs import build_prompt_pairs


def test_parse_annotation_stem_supports_underscores() -> None:
    assert parse_annotation_stem("scene_with_underlines_12_3") == (
        "scene_with_underlines",
        12,
        3,
    )


def test_load_nested_instruction_payload(tmp_path: Path) -> None:
    path = tmp_path / "instruction.pkl"
    with path.open("wb") as file:
        pickle.dump({"instructions": ["Grasp the mug", "Pick up the mug"]}, file)
    assert load_instructions(path) == ["Grasp the mug", "Pick up the mug"]


def test_build_manifest_from_minimal_release(tmp_path: Path) -> None:
    base_root = tmp_path / "grasp-anything"
    annotation_root = tmp_path / "grasp-anything++" / "seen"
    image_dir = base_root / "image"
    grasp_dir = annotation_root / "positive_grasp"
    instruction_dir = annotation_root / "grasp_instructions"
    image_dir.mkdir(parents=True)
    grasp_dir.mkdir(parents=True)
    instruction_dir.mkdir(parents=True)

    Image.new("RGB", (416, 416), color=(20, 40, 60)).save(image_dir / "scene_001.jpg")
    annotations = [
        (2, 0, 100, "Grasp the blue mug"),
        (2, 1, 100, "Grasp the mug handle"),
        (3, 0, 300, "Grasp the green bottle"),
    ]
    for object_id, part_id, x, text in annotations:
        stem = f"scene_001_{object_id}_{part_id}"
        torch.save(torch.tensor([[0.9, x, 120, 40, 20, 15]]), grasp_dir / f"{stem}.pt")
        with (instruction_dir / f"{stem}.pkl").open("wb") as file:
            pickle.dump(text, file)

    records, diagnostics = build_manifest(base_root, annotation_root, split="seen")
    assert diagnostics == []
    assert len(records) == 3
    assert records[0].scene_id == "scene_001"
    assert records[0].official_group_id == "scene_001_2"
    assert records[0].image_width == 416
    assert records[0].grasp_count == 1
    summary = manifest_summary(records)
    assert summary["scenes"] == 1
    assert summary["objects"] == 2
    assert summary["samples_in_multi_instruction_scenes"] == 3
    assert summary["multi_instruction_sample_fraction"] == 1.0

    from sgf_grasp.data.manifest import write_jsonl

    manifest_path = tmp_path / "manifest.jsonl"
    write_jsonl(records, manifest_path)
    dataset = GraspAnythingPlusPlusDataset(manifest_path, image_size=64)
    sample = dataset[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["targets"]["quality"].shape == (1, 64, 64)
    assert sample["instruction"] in {"Grasp the blue mug", "Grasp the mug handle"}

    evaluation_dataset = GraspAnythingPlusPlusDataset(
        manifest_path,
        image_size=64,
        include_targets=False,
    )
    evaluation_sample = evaluation_dataset[0]
    assert "targets" not in evaluation_sample
    assert evaluation_sample["grasp_path"] == sample["grasp_path"]

    paired = PairedGraspAnythingDataset(manifest_path, image_size=64)
    assert paired.candidate_pair_fraction == 1.0
    paired_sample = paired[0]
    assert paired_sample["ranking_valid"].item()
    assert paired_sample["negative_sample_id"] == "scene_001_3_0"
    assert paired_sample["negative_quality"].sum() > 0

    prompt_pairs = build_prompt_pairs([record.__dict__ for record in records])
    assert len(prompt_pairs) == 2
    assert all(pair["sample_a"] != pair["sample_b"] for pair in prompt_pairs)
