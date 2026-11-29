"""Create a deterministic train/validation split with scene-level isolation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from sgf_grasp.data.dataset import read_jsonl


def split_by_scene(
    records: list[dict],
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    scenes = sorted({record["scene_id"] for record in records})
    random.Random(seed).shuffle(scenes)
    validation_count = max(1, round(len(scenes) * validation_fraction))
    validation_scenes = set(scenes[:validation_count])
    train = [record for record in records if record["scene_id"] not in validation_scenes]
    validation = [record for record in records if record["scene_id"] in validation_scenes]
    if not train or not validation:
        raise ValueError("Scene split produced an empty partition")
    return train, validation


def _write(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = read_jsonl(args.manifest)
    train, validation = split_by_scene(records, args.val_fraction, args.seed)
    _write(train, args.train_output)
    _write(validation, args.val_output)
    print(
        json.dumps(
            {
                "train_samples": len(train),
                "train_scenes": len({record["scene_id"] for record in train}),
                "val_samples": len(validation),
                "val_scenes": len({record["scene_id"] for record in validation}),
                "scene_overlap": len(
                    {record["scene_id"] for record in train}
                    & {record["scene_id"] for record in validation}
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
