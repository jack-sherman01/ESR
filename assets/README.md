# Public assets

Images, animations, figure data, and provenance used by the project READMEs and
technical documentation. Simulation models and runtime resources live under
`esrb/tasks/`, separately from these presentation assets.

## Layout

| Directory | Contents |
| --- | --- |
| [architecture/](architecture/) | Architecture diagram: PNG for GitHub, PDF for typesetting, editable SVG |
| [demos/](demos/) | Task GIFs, including in-house and ASPIRE demonstrations |
| [workcells/](workcells/) | Scene stills, stage diagrams, and tool-handling comparison panels |
| [results/stage1/paper/](results/stage1/paper/) | Current paper-style result figures, PNG/PDF pairs |
| [results/stage1/data/](results/stage1/data/) | Plot tables, metric definitions, and source/export records |
| [results/stage1/original/](results/stage1/original/) | Original stage-one result figures retained for comparison and report links |
| [results/stage1/styled/](results/stage1/styled/) | Earlier README-style derivatives retained for comparison |
| [results/historical/](results/historical/) | Earlier benchmark figures and the historical 20-row measurement report |
| [metadata/demos/](metadata/demos/) | Animation source, replay, and rendering records |

[The catalog](catalog.json) maps every relocated file from its original path to
its current path, with byte size and SHA-256. It also links task media to available
source metadata. The move did not change images, scientific values, CSV tables,
or JSON evidence.

## Why keep JSON files?

- `*.source.json` records the source experiment, program/model/action hashes,
  selected seed, replay checks, and GIF hash for an ASPIRE demonstration.
- `*_animation.json` and `tool_handling_preview.json` record measured demo
  outcomes, stage timing, sampled frames, and rendering settings. A preview
  record is not a formal experiment qualification result.
- Result `summary.json` and `controlled-overview*.json` contain reported values,
  definitions, sample scope, and source information used to interpret the plots.
- `manifest.json`, `provenance.json`, and related audit records preserve source
  and output hashes. `overview-plotted-points.json` stores plotted coordinates.

These are small provenance/data files, not model weights or the full trajectory
archives. Keep them with the corresponding public media; deleting them merely
because a README does not embed them removes traceability. Full local records
are not bundled here, and some historical source archives are no longer retained.

Historical JSON paths describe the location at export time and remain unchanged.
Use `catalog.json` to resolve relocated public files. Local source paths in JSON
still require the corresponding local experiment archive; relocation does not
restore missing raw data or make a historical audit reproducible from a GIF.

## Updating assets

Keep public demo names stable and separate their metadata into `metadata/demos/`.
Mixed preview exports default to `.esr-local/rendered/previews/`; inspect them
before publishing selected files. Basic task preview rendering writes directly
to `demos/` and `workcells/`. Research plotters export to `results/studies/`.

For figure restyling, export to a new directory and retain source provenance:

```bash
python -m esrb tools render readme-results \
  --style paper --out-dir assets/results/stage1/NEW_PAPER_EXPORT
```

Update affected Markdown links and the catalog when publishing a replacement.
PNG/PDF pairs serve different uses and are not redundant copies to remove.
