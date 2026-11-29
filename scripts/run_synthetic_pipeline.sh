#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run_root="${1:-/tmp/sgf_grasp_integration}"
export PYTHONPATH="${project_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

cd "${project_root}"
python -m sgf_grasp.data.synthetic \
  --output "${run_root}" --scenes 8 --image-size 128
python -m sgf_grasp.data.manifest \
  --base-root "${run_root}/grasp-anything" \
  --annotation-root "${run_root}/grasp-anything++/seen" \
  --split synthetic --output "${run_root}/all.jsonl"
python -m sgf_grasp.data.split \
  --manifest "${run_root}/all.jsonl" \
  --train-output "${run_root}/train.jsonl" \
  --val-output "${run_root}/val.jsonl" \
  --val-fraction 0.25 --seed 42
python -m sgf_grasp.data.pairs \
  --manifest "${run_root}/val.jsonl" \
  --output "${run_root}/val_pairs.jsonl"
python -m sgf_grasp.train \
  --config configs/synthetic_smoke.yaml \
  --train-manifest "${run_root}/train.jsonl" \
  --val-manifest "${run_root}/val.jsonl" \
  --output-dir "${run_root}/run" --device cpu --max-steps 3
python -m sgf_grasp.evaluate \
  --checkpoint "${run_root}/run/last.pt" \
  --manifest "${run_root}/val.jsonl" \
  --output "${run_root}/eval.json" --device cpu
python -m sgf_grasp.prompt_switch \
  --checkpoint "${run_root}/run/last.pt" \
  --manifest "${run_root}/val.jsonl" \
  --pairs "${run_root}/val_pairs.jsonl" \
  --output "${run_root}/prompt_switch.json" --device cpu
python -m sgf_grasp.summarize \
  --seen "${run_root}/eval.json" \
  --unseen "${run_root}/eval.json" \
  --prompt-switch "${run_root}/prompt_switch.json" \
  --output "${run_root}/summary.json"
