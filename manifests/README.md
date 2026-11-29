# Generated manifests

JSONL manifests are generated locally and are intentionally not committed:
they contain absolute dataset paths and the current release produces about
56 MB of metadata. Rebuild them after preparing the data as described in the
root README.

The local experiment used the official LGD split declarations and seed 42.
The resulting sample counts are:

| Manifest | Samples | Scenes |
|---|---:|---:|
| `train.jsonl` | 25,731 | 7,537 |
| `val.jsonl` | 2,890 | 837 |
| `test_seen.jsonl` | 1,376 | 412 |
| `test_unseen.jsonl` | 601 | 193 |

The generated prompt-switch manifests contain 652 validation, 390 seen-test,
and 65 unseen-test pairs. Train and validation scene IDs are disjoint.
