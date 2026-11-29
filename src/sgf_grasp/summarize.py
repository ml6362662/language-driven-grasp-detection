"""Combine seen and unseen evaluation JSON files into paper-ready metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def harmonic_mean(first: float, second: float) -> float:
    return 0.0 if first + second == 0.0 else 2.0 * first * second / (first + second)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seen", type=Path, required=True)
    parser.add_argument("--unseen", type=Path, required=True)
    parser.add_argument(
        "--prompt-switch",
        type=Path,
        help="Legacy single prompt-switch result (normally the seen split).",
    )
    parser.add_argument("--prompt-switch-seen", type=Path)
    parser.add_argument("--prompt-switch-unseen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prompt_switch is not None and args.prompt_switch_seen is not None:
        parser.error("Use either --prompt-switch or --prompt-switch-seen, not both")
    seen = json.loads(args.seen.read_text(encoding="utf-8"))
    unseen = json.loads(args.unseen.read_text(encoding="utf-8"))
    seen_rate = float(seen["success_rate"])
    unseen_rate = float(unseen["success_rate"])
    summary = {
        "seen_success_rate": seen_rate,
        "unseen_success_rate": unseen_rate,
        "harmonic_mean": harmonic_mean(seen_rate, unseen_rate),
        "seen_samples": int(seen["samples"]),
        "unseen_samples": int(unseen["samples"]),
    }
    if args.prompt_switch is not None:
        prompt_switch = json.loads(args.prompt_switch.read_text(encoding="utf-8"))
        summary["pair_success_rate"] = float(prompt_switch["pair_success_rate"])
        summary["prompt_switch_pairs"] = int(prompt_switch["pairs"])
    prompt_results = {}
    for split, path in (
        ("seen", args.prompt_switch_seen),
        ("unseen", args.prompt_switch_unseen),
    ):
        if path is None:
            continue
        prompt = json.loads(path.read_text(encoding="utf-8"))
        prompt_results[split] = prompt
        summary[f"{split}_pair_success_rate"] = float(prompt["pair_success_rate"])
        summary[f"{split}_prompt_switch_pairs"] = int(prompt["pairs"])
        summary[f"{split}_prompt_individual_success_rate"] = float(
            prompt["individual_success_rate"]
        )
        summary[f"{split}_mean_center_distance_px"] = float(
            prompt["mean_prediction_center_distance_px"]
        )
    if prompt_results:
        total_pairs = sum(int(result["pairs"]) for result in prompt_results.values())
        total_successes = sum(
            int(result["pair_successes"]) for result in prompt_results.values()
        )
        summary["combined_pair_success_rate"] = total_successes / total_pairs
        summary["combined_prompt_switch_pairs"] = total_pairs
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
