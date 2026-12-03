# Robotics-paper figure preset

These figures use compact, numbered panels, short headings, thin axes and lines,
light horizontal grids, and a consistent sans-serif type hierarchy. Large figure
headlines and long explanatory text are moved to the README captions and the
`caption_text` entries in [manifest.json](manifest.json).

The nominal canvas width is 7.16 inches. PNG exports use 300 dpi; PDFs preserve
vector text and plot geometry. This is a paper-oriented presentation preset,
not a statement of compliance with a particular conference template.

Method colors remain gray (Task-only), blue (Fixed), orange (Uniform), and green
(CE/ESR). Violations use red; new predicates and supplementary testing costs use
purple. Task identity and parent/child colors are categorical, not safety labels.

Data values, matrix values, and policy identities are unchanged. Automated artist
checks are recorded in the manifest. The controlled overview uses three grouped
bar panels, with four adjacent method bars per configuration and a zero baseline.
It preserves its two starred, unqualified profiles and the distinct basis of
their reported-event proportions.

Original figures and the previous [README preset](../styled/README.md) remain
available. Architecture and simulation GIFs retain their actual content. The two
historical curves with unavailable source series retain their original styling.

Rebuild from the locally available frozen evidence into a new directory:

```bash
.venv/bin/python -m esrb tools render readme-results \
  --style paper --out-dir assets/results/stage1/NEW_PAPER_EXPORT \
  --plot-python /usr/bin/python3
```

This command performs no simulation, model call, or statistical recomputation.
