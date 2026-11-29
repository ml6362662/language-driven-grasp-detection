# Two-page paper

This directory contains the English paper required by the programming test.
`cvpr.sty` comes from the official CVPR 2023 author kit tag
`cvpr2023-author_kit-v1_1-1`; its header states that the style was modernized
for CVPR 2022, matching the template linked in the assignment.

The author is set to **Feifan He**, and the paper links to the dedicated public
repository:
`https://github.com/ml6362662/language-driven-grasp-detection`.

Build from this directory with a LaTeX engine, for example:

```bash
tectonic main.tex
```

Then verify that the output is at most two pages and inspect every link and
table. The submission copy is named `Feifan_He.pdf`; only that PDF should be
sent to HR. The paper deliberately reports the measured single-seed subset
results and does not present them as full-release or statistically significant
benchmarks.

The current draft has been compiled successfully to `main.pdf` and verified as
exactly two pages. Both pages were rendered and visually inspected: the table,
two equations, architecture diagram, real prompt-switch prediction figure,
citations, and links fit without clipping or overflow.

Required sections present in `main.tex`: Abstract, Introduction, Related Work,
Method, Experiment, Conclusion, and Reference.
