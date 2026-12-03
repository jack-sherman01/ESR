# README figure style

These PNG/PDF pairs are presentation derivatives of existing results. They use
white backgrounds, DejaVu Sans, muted axes, consistent method colors, and 220-dpi
PNG exports. No simulation, model call, gate decision, or statistical estimate
was added or changed.

| Meaning | Color |
| --- | --- |
| Task-only | Gray `#5B616A` |
| Fixed | Blue `#0072B2` |
| Uniform | Orange `#D98300` |
| CE / ESR; scoped PASS | Green `#009E73` |
| Observed violation | Red `#C44E52` |
| New predicate / supplementary gate cost | Purple `#8064A2` |
| UNKNOWN / unevaluated | Gray `#9AA1AA` |

Task identity and parent/child colors are categorical; they do not encode safety.
Heatmaps retain their numerical values and color-scale limits. The controlled
overview retains the explicit qualification limitations for its two exploratory
configurations.

[Manifest](manifest.json) records input and artifact hashes and numerical artist
checks before and after restyling. The original public figures and private source
records remain unchanged. Sensor drift is a deterministic illustration of the
documented 10 N sensor reading, 10/30 N true force, and 20 N threshold.

The architecture already uses a compatible white/blue/green design. The 16 task
animations retain their actual simulation colors. Historical `pareto_frontier.png`
and `epsilon_sweep.png` retain their original styling because their exact plotting
series and generator are unavailable; no curves were digitized or invented.

To rebuild into a **new** directory from the local frozen evidence identified in
the manifest:

```bash
.venv/bin/python -m esrb tools render readme-results \
  --out-dir assets/results/stage1/NEW_STYLE_EXPORT \
  --plot-python /usr/bin/python3
```

The plotting interpreter needs Matplotlib and NumPy. The complete local evidence
is required; the command does not download or rerun missing experiments.
