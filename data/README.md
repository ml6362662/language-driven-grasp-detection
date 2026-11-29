# Data directory

Dataset archives are not committed. The official Hugging Face release can be
prepared with `sgf-prepare-official-data`; the command downloads only images
referenced by the pinned LGD splits instead of materializing the complete
65 GB image archive. Expected logical inputs are:

```text
grasp-anything/
  image/*.jpg
  prompt/*.pkl
  mask/*.npy
grasp-anything++/
  seen/
    positive_grasp/*.pt
    grasp_instructions/*.pkl
  unseen/
    positive_grasp/*.pt
    grasp_instructions/*.pkl
```

The local preparation used Grasp-Anything++ revision `9b30c84` for instruction
and positive-grasp archives, Grasp-Anything revision `6b49174` for images, and
LGD commit `501904dc5c30c8fad58d90f7e4f49b4095f11eb0` for split declarations.
