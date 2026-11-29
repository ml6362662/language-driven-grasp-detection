"""Build a fixed prompt-switching pair list from a sample manifest."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

from sgf_grasp.data.dataset import read_jsonl


def build_prompt_pairs(
    records: list[dict],
    max_pairs_per_scene: int = 4,
) -> list[dict[str, str]]:
    if max_pairs_per_scene <= 0:
        raise ValueError("max_pairs_per_scene must be positive")
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_scene[record["scene_id"]].append(record)
    pairs = []
    for scene_id in sorted(by_scene):
        scene_records = sorted(by_scene[scene_id], key=lambda item: item["sample_id"])
        candidates = [
            (first, second)
            for first, second in itertools.combinations(scene_records, 2)
            if first["object_id"] != second["object_id"]
        ]
        for first, second in candidates[:max_pairs_per_scene]:
            pairs.append(
                {
                    "pair_id": f"{first['sample_id']}__{second['sample_id']}",
                    "scene_id": scene_id,
                    "sample_a": first["sample_id"],
                    "sample_b": second["sample_id"],
                }
            )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs-per-scene", type=int, default=4)
    args = parser.parse_args()
    records = read_jsonl(args.manifest)
    pairs = build_prompt_pairs(records, args.max_pairs_per_scene)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(pair) + "\n" for pair in pairs),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "pairs": len(pairs),
                "scenes": len({pair["scene_id"] for pair in pairs}),
                "samples": len(
                    {sample for pair in pairs for sample in (pair["sample_a"], pair["sample_b"])}
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
