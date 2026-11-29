# Implementation status

## Completed

- Created an isolated `src/`-layout Python project.
- Pinned the official LGD repository as a Git submodule at commit
  `501904dc5c30c8fad58d90f7e4f49b4095f11eb0`.
- Implemented strict Grasp-Anything++ manifest construction:
  - real `grasp_instructions` loading;
  - `[N, 6]` grasp tensor validation;
  - robust scene/object/part filename parsing;
  - optional filtering by the official `.obj` split files;
  - multi-instruction scene statistics.
- Implemented scene-isolated train/validation splitting.
- Implemented image/instruction/grasp visualization for manual data audit.
- Implemented rotated rectangles, dense target maps, top-1 decoding, rotated
  IoU, 180-degree angle periodicity, and the official success criterion.
- Implemented controlled model variants:
  - `vision_only`;
  - `film_baseline`;
  - `sgf_grasp` with residual local visual-text matching.
- Implemented masked dense regression and optional same-scene ranking losses.
- Implemented deterministic same-scene/different-object pair selection with
  overlap filtering and a fixed prompt-switch pair manifest.
- Implemented CLIP text-encoder wrapper, training, evaluation, and synthetic
  smoke-test entry points.
- Implemented prompt-switch evaluation and seen/unseen metric aggregation.
- Added a local environment audit and a Grasp-Anything++-shaped synthetic data
  generator.
- Verified 15 unit tests, linting, compilation, and a complete CPU CLI path:
  synthetic release -> manifest -> scene split -> pair list -> three-step train
  -> checkpoint -> normal evaluation -> prompt-switch evaluation -> summary.
- Confirmed host-level GPU access: eight NVIDIA H20 GPUs (97,871 MiB each),
  PyTorch reports CUDA available, a CUDA tensor operation succeeds, and the
  three-step SGF forward/backward smoke test completes on `cuda`.
- Cached `openai/clip-vit-base-patch32` under `artifacts/huggingface` and
  confirmed offline tokenizer/text-model loading.
- Implemented a pinned selective official-data downloader that uses HTTP Range
  requests to extract only split-referenced members from the 65 GB remote
  image ZIP and validates decompressed size and CRC.
- Downloaded and integrity-checked both Grasp-Anything++ annotation archives,
  extracted 12,199 official-split images and 30,598 matched instruction/grasp
  files, and built all real-data manifests.
- Created a scene-isolated 25,731-sample train / 2,890-sample validation split,
  plus 1,376 seen-test and 601 unseen-test samples. Prompt-switch manifests
  contain 652 validation, 390 seen-test, and 65 unseen-test pairs.
- Audited 20 rendered real samples. Most labels align; one documented apple
  example is an apparent upstream noisy annotation.
- Ran all four single-seed, 10,000-step controlled experiments on NVIDIA H20
  GPUs and completed seen, unseen, and prompt-switch evaluation. SGF-Grasp has
  the best harmonic mean (51.70%), while SGF-Grasp + ranking has the best
  combined PSR (26.59%). Full metrics are in `EXPERIMENT_RESULTS.md`.
- Batched evaluation and disabled unnecessary dense-target construction during
  inference; verified batched and single-item evaluation produce identical
  success decisions on all 601 unseen samples.
- Implemented prediction/GT/attention rendering and generated balanced
  success/failure examples plus successful seen and unseen same-scene prompt
  switches for paper figures.
- Wrote and compiled the required English CVPR-format paper. The draft is
  exactly two pages including references and contains every required section,
  two equations, a method diagram, the main result table, and a real unseen
  prompt-switch prediction figure. Both rendered pages were visually checked.

## Upstream split audit

The pinned LGD split files contain:

| Partition | Object groups | Scene IDs |
|---|---:|---:|
| train/seen | 14,516 | 11,616 |
| test/seen | 573 | 420 |
| test/unseen | 230 | 200 |

There is no object-group overlap. There are 37 scene IDs shared between
train/seen and test/unseen. This should be disclosed as unseen-target rather
than complete unseen-scene evaluation.

The available annotation archives cover 10,130 / 14,516 train-seen groups,
515 / 573 test-seen groups, and 212 / 230 test-unseen groups. This release and
split mismatch is disclosed in the experiment report.

## Remaining delivery work

1. Replace the two explicit paper placeholders with the author's English name
   and final public GitHub URL, rebuild, recheck the two-page limit, and rename
   the submission to `FirstName_LastName.pdf`.
2. Run additional seeds only if the submission schedule allows; current
   results are explicitly single-seed.
3. Publish code and small summaries to GitHub without local data, absolute-path
   manifests, model weights, or per-sample result files.

Training and evaluation require host GPU permissions because the coding sandbox
itself hides `/dev/nvidia*`. The dataset and CLIP weights are already available
locally; regeneration commands are documented in the root README.
