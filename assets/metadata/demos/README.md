# Demo metadata

These records describe how the GIFs in [demos/](../../demos/) were produced.
The [asset catalog](../../catalog.json) maps historical output paths to current
locations without changing the original source records.

| Record | Purpose |
| --- | --- |
| `*_success_480p.source.json` | Archived ASPIRE program/action replay, seed, model and source hashes, replay error, and output hash |
| `*_animation.json` | Measured task outcomes, stage events, frame selection, playback duration, and rendering settings |
| `tool_handling_preview.json` | Tool-handling task semantics, synchronized normal/drop comparison, physical and display overrides, and source provenance |
| `physical_extensions_animation.json` | Shared multi-scene rendering/capture receipt |

ASPIRE demos select seed 1 from archived natural-update programs: the first
chain's V50 for Stack, PickPlaceCan, TwoArmHandover and NutAssemblySquare, and the
second chain's V50 for Wipe. These programs completed the five development task
conditions; the source campaign did not use ESR admission. Task success in a demo
is not a safety certificate. GIF playback is accelerated to five seconds.

The files remain byte-identical to their pre-organization versions. A local source
path is provenance, not a downloadable public dataset. The JSON records are not
needed by the runtime and should not be edited to change historical outcomes.
