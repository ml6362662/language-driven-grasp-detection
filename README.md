# SGF-Grasp

SGF-Grasp is a compact implementation of language-driven 2D grasp detection for
Grasp-Anything++. Given an RGB image and a grasping instruction, the model
predicts a rotated rectangle `(x, y, w, h, theta)`.

This repository was developed for a language-driven grasp-detection programming
assignment. It provides a reproducible project layout, selective official-data
preparation, dataset auditing, grasp geometry/evaluation, four controlled model
variants, same-scene ranking, and prompt-switch evaluation.

## Method

The model predicts dense grasp maps:

- grasp quality `Q`;
- `cos(2 theta)` and `sin(2 theta)`;
- rectangle width `W` and height `H`.

The baseline applies text-conditioned FiLM at the visual bottleneck. SGF-Grasp
adds a residual spatial gate computed from local visual features and the grasp
instruction. The optional ranking loss uses only same-scene, different-object
pairs whose compact grasp regions do not overlap excessively.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
sgf-check-environment
```

The reference environment uses Python 3.11 and PyTorch 2.11.0+cu130. Training,
a CUDA tensor operation, and the SGF smoke test were validated on NVIDIA H20
GPUs. Check the runtime used for a real training command with:

```bash
sgf-check-environment --require-cuda
```

The official `openai/clip-vit-base-patch32` tokenizer and text encoder are
already cached (about 1.2 GB). Point Hugging Face at the project-local cache to
load them without network access:

```bash
export HF_HOME="$PWD/artifacts/huggingface"
```

Run the complete CPU integration path without the official dataset or CLIP:

```bash
bash scripts/run_synthetic_pipeline.sh
```

This creates artificial data under `/tmp/sgf_grasp_integration` and exercises
manifest construction, splitting, pairing, checkpointing, standard evaluation,
prompt switching, and result aggregation. Its scores are not benchmark results.

## Official data preparation

The public Hugging Face repositories currently expose the required release
under the MIT license. Download the two Grasp-Anything++ annotation archives
pinned to the revision used here:

```bash
mkdir -p data/downloads/grasp-anything-pp
curl -L --retry 5 \
  -o data/downloads/grasp-anything-pp/grasp_instructions.zip \
  https://huggingface.co/datasets/airvlab/Grasp-Anything-pp/resolve/9b30c84/grasp_instructions.zip
curl -L --retry 5 \
  -o data/downloads/grasp-anything-pp/grasp_label_positive.zip \
  https://huggingface.co/datasets/airvlab/Grasp-Anything-pp/resolve/9b30c84/grasp_label_positive.zip
```

Prepare only scenes referenced by the official LGD split files. The command
views the two raw chunks of the 65 GB base-image ZIP as a seekable remote file,
downloads just the selected compressed members, and verifies size and ZIP CRC
before atomically installing each image:

```bash
sgf-prepare-official-data \
  --train-seen third_party/LGD/split/grasp-anything++/train/seen.obj \
  --test-seen third_party/LGD/split/grasp-anything++/test/seen.obj \
  --test-unseen third_party/LGD/split/grasp-anything++/test/unseen.obj \
  --instructions-zip data/downloads/grasp-anything-pp/grasp_instructions.zip \
  --positive-zip data/downloads/grasp-anything-pp/grasp_label_positive.zip \
  --output-root data
```

This selects 12,199 scene images and extracts 30,598 instruction files plus
their matching positive-grasp files. Build the three official manifests:

```bash
sgf-build-manifest \
  --base-root data/grasp-anything \
  --annotation-root data/grasp-anything++/seen \
  --split train_seen \
  --split-file third_party/LGD/split/grasp-anything++/train/seen.obj \
  --output manifests/train_seen.jsonl

sgf-build-manifest \
  --base-root data/grasp-anything \
  --annotation-root data/grasp-anything++/seen \
  --split test_seen \
  --split-file third_party/LGD/split/grasp-anything++/test/seen.obj \
  --output manifests/test_seen.jsonl

sgf-build-manifest \
  --base-root data/grasp-anything \
  --annotation-root data/grasp-anything++/unseen \
  --split test_unseen \
  --split-file third_party/LGD/split/grasp-anything++/test/unseen.obj \
  --output manifests/test_unseen.jsonl
```

Create a scene-isolated validation split and visually audit labels:

```bash
sgf-split-manifest \
  --manifest manifests/train_seen.jsonl \
  --train-output manifests/train.jsonl \
  --val-output manifests/val.jsonl

sgf-visualize-data \
  --manifest manifests/train.jsonl \
  --output-dir outputs/data_audit \
  --count 20

sgf-build-pairs \
  --manifest manifests/val.jsonl \
  --output manifests/val_pairs.jsonl

sgf-build-pairs \
  --manifest manifests/test_seen.jsonl \
  --output manifests/test_seen_pairs.jsonl

sgf-build-pairs \
  --manifest manifests/test_unseen.jsonl \
  --output manifests/test_unseen_pairs.jsonl
```

The local manifests contain 25,731 train, 2,890 validation, 1,376 seen-test,
and 601 unseen-test samples. See `manifests/README.md` for scene and pair counts.
The published Grasp-Anything++ annotations do not cover every object group in
the pinned LGD declarations: coverage is 69.785% for train-seen, 89.878% for
test-seen, and 92.174% for test-unseen. This is an upstream release/split
mismatch; the manifests retain every available matching annotation.

Verify model plumbing without downloading CLIP:

```bash
sgf-smoke --device cpu --steps 3
```

Train the controlled variants with the same seed and manifests:

```bash
sgf-train --config configs/vision_only.yaml --output-dir outputs/vision_only_seed42
sgf-train --config configs/film_baseline.yaml --output-dir outputs/film_seed42 \
  --clip-local-files-only
sgf-train \
  --config configs/base.yaml \
  --output-dir outputs/sgf_grasp_seed42 \
  --clip-local-files-only
sgf-train \
  --config configs/sgf_ranking.yaml \
  --output-dir outputs/sgf_ranking_seed42 \
  --clip-local-files-only

sgf-evaluate \
  --checkpoint outputs/sgf_grasp_seed42/last.pt \
  --manifest manifests/test_seen.jsonl \
  --output results/sgf_grasp_seen.json \
  --clip-local-files-only

sgf-evaluate-prompt-switch \
  --checkpoint outputs/sgf_grasp_seed42/last.pt \
  --manifest manifests/test_seen.jsonl \
  --pairs manifests/test_seen_pairs.jsonl \
  --output results/sgf_grasp_prompt_switch.json \
  --clip-local-files-only

sgf-visualize-predictions \
  --checkpoint outputs/sgf_ranking_seed42/last.pt \
  --manifest manifests/test_seen.jsonl \
  --result results/sgf_ranking_seen.json \
  --output-dir outputs/paper_visuals/seen \
  --count 12 \
  --clip-local-files-only
```

## Measured results

The following results were measured locally with seed 42 after 10,000 updates
per model. They use all annotations available for the pinned official split
declarations, not the complete million-scene release, so this is reported as a
fixed **Grasp-Anything++ subset protocol**. SR uses top-1 rotated IoU > 0.25 and
angular error < 30 degrees. PSR requires both instructions in a same-scene pair
to succeed.

| Model | Seen SR (%) | Unseen SR (%) | H (%) | Seen PSR (%) | Unseen PSR (%) |
|---|---:|---:|---:|---:|---:|
| Vision only | 37.21 | 44.76 | 40.64 | 12.05 | 9.23 |
| FiLM + CLIP | **54.14** | 46.26 | 49.89 | **25.90** | 4.62 |
| SGF-Grasp | 48.98 | **54.74** | **51.70** | 21.03 | 23.08 |
| SGF-Grasp + ranking | 50.80 | 51.75 | 51.27 | 25.64 | **32.31** |

SGF-Grasp has the best seen/unseen harmonic mean and unseen SR. Adding ranking
supervision slightly reduces ordinary H (51.70 to 51.27) but raises the
combined 455-pair PSR from 21.32% to 26.59% and unseen PSR from 23.08% to
32.31%. The result therefore supports a language-disambiguation benefit, not a
claim of uniform improvement. These are single-seed measurements without error
bars. Full protocol details and validation losses are in
`docs/EXPERIMENT_RESULTS.md`.

## Paper

The required English CVPR-format source is in `paper/main.tex`, and the included
submission copy is `paper/Feifan_He.pdf`. It is exactly two pages including the
reference section and contains the required sections, figures, result table,
and equations. The author and dedicated repository URL are included. See
`paper/README.md` for the final checklist.

Do not enable `configs/sgf_ranking.yaml` until the manifest reports adequate
same-scene coverage and rendered pairs have been visually audited.

The public LGD loader does not currently read its `grasp_instructions` file and
instead returns an object query from the base prompt file. This implementation
loads the Grasp-Anything++ instruction files directly and validates their
association with each grasp tensor.

The pinned upstream split lists contain 14,516 train-seen object groups, 573
test-seen groups, and 230 test-unseen groups. They have no object-group overlap.
There are 37 scene IDs shared by train-seen and test-unseen, so results using the
official protocol should be described as unseen-target evaluation rather than
complete visual-scene holdout.

## Reproducibility policy

- Data splits are stored as explicit JSONL manifests.
- Scene IDs, rather than individual instruction rows, are the leakage boundary.
- Test results are written only by the evaluation entry point.
- Published LGD results and locally measured results are kept separate.
- Large datasets, model weights, and generated outputs are ignored by Git.

See `THIRD_PARTY.md` for upstream references and reuse boundaries.
Current implementation and external prerequisites are tracked in
`docs/IMPLEMENTATION_STATUS.md`.
