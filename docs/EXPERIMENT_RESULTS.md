# Real-data experiment report

## Protocol

Experiments were run on 2026-11-29 with NVIDIA H20 GPUs, PyTorch
2.11.0+cu130, seed 42, 224 x 224 inputs, batch size 16, AdamW, and 10,000
updates per model. The frozen text encoder is
`openai/clip-vit-base-patch32`. All four variants use the same training and
evaluation manifests.

The available pinned Grasp-Anything++ release produced 25,731 train samples
from 7,537 scenes and 2,890 validation samples from 837 disjoint scenes. Tests
contain 1,376 seen-target samples and 601 unseen-target samples. The official
LGD declarations share 37 scene IDs between train-seen and test-unseen, so
`unseen` means an unseen target category under the upstream protocol, not a
complete visual-scene holdout.

Top-1 success requires rotated IoU > 0.25 and 180-degree-periodic angular error
< 30 degrees against any valid grasp for the instruction. Prompt switching
uses 390 fixed seen pairs and 65 fixed unseen pairs. Pair Success Rate (PSR)
requires both instructions in the pair to succeed.

## Quantitative results

| Model | Val loss | Seen SR (%) | Unseen SR (%) | H (%) | Seen PSR (%) | Unseen PSR (%) | Combined PSR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vision only | 0.22944 | 37.21 | 44.76 | 40.64 | 12.05 | 9.23 | 11.65 |
| FiLM + CLIP | 0.22334 | **54.14** | 46.26 | 49.89 | **25.90** | 4.62 | 22.86 |
| SGF-Grasp | **0.22025** | 48.98 | **54.74** | **51.70** | 21.03 | 23.08 | 21.32 |
| SGF-Grasp + ranking | 0.22662 | 50.80 | 51.75 | 51.27 | 25.64 | **32.31** | **26.59** |

Prompt sensitivity provides an additional diagnostic. The vision-only model
predicts exactly the same center for both instructions (mean distance 0 px).
The language models change their centers by 67.20--74.02 px on seen pairs and
35.77--46.10 px on unseen pairs. A non-zero vision-only PSR is possible because
one unchanged prediction can satisfy both labels when valid grasp regions
overlap; PSR should therefore be interpreted together with center movement.

## Findings

- Adding language through FiLM improves the harmonic mean by 9.25 percentage
  points over vision only and yields the best seen SR.
- SGF-Grasp improves unseen SR by 8.48 points over FiLM and obtains the best
  harmonic mean, while its seen SR and seen PSR are lower than FiLM.
- Ranking supervision does not uniformly improve standard SR: H decreases by
  0.43 points relative to SGF-Grasp. It does improve combined PSR by 5.28
  points and unseen PSR by 9.23 points, matching its intended disambiguation
  role.
- All measurements use one seed. They establish a reproducible result for this
  programming test, but not statistical significance or a full-release SOTA
  comparison.

## Qualitative outputs

The `sgf-visualize-predictions` entry point renders all valid grasps in green,
the Top-1 prediction in blue (success) or red (failure), and a min-max
normalized attention overlay. Sixteen balanced seen/unseen success and failure
examples are stored locally under `outputs/paper_visuals/`.

Two successful same-scene prompt-switch examples were also rendered. In the
seen example, switching from `Take mug by its handle.` to `Grip spoon on its
handle.` moves the predicted center by 167.28 px. In the unseen example,
switching from candle wax to a pumpkin moves it by 174.01 px. The contact
sheets are `outputs/paper_visuals/prompt_seen_pair.jpg` and
`outputs/paper_visuals/prompt_unseen_pair.jpg`. Attention is treated as a
diagnostic visualization, not by itself as proof of language understanding.

## Data audit and limitations

The published annotations cover 69.785% of train-seen, 89.878% of test-seen,
and 92.174% of test-unseen object groups declared by the pinned LGD split
files. This appears to be an upstream release/split mismatch; every available
matching annotation is retained.

Twenty random rendered triples were inspected. Most grasp rectangles aligned
with the named target. One clear noisy upstream example was sample
`62219ed4f5be4153049bcda1ab72501f60378e106e59dee894f7e0ca7e915d94_0_3`
(instruction `Grip apple on its stem`), whose grasp rectangle lies on the
background to the left of the apple. Correct alignment on the other samples
indicates a label-quality issue rather than a global coordinate conversion
error.

Generated checkpoints, per-sample predictions, and manifests remain local
because they are large or contain machine-specific absolute paths. Compact
metrics are reproducible with the commands in the root README.
