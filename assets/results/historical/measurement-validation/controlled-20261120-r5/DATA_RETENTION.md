# Legacy controlled-measurement data retention

On November 30, 2026, the raw dataset for `controlled-20261120-r5` was
retired at the project owner's request to recover storage space.

The published `combined.png`, `combined.csv`, `RESULTS.md`, `summary.json`,
`provenance.json`, `reporter_source.json` and `postrun-audit.json` remain
byte-for-byte unchanged. The figure continues to describe the historical
eight configurations and the twelve early controlled-measurement scenarios;
it does not represent the newer 23-configuration study.

The removed data include raw physical trajectories, action and task time
series, model assets and their old working directories. About 25.3 GiB of
unique allocated file data were retired. Derived records, protocols, source
code and existing hash manifests were retained in a verified metadata archive
of about 26 MiB. This archive does not contain the raw physical evidence and
cannot support physical replay or a new raw-trajectory audit.

Local cleanup records and the retained metadata archive are stored under
`.esr-local/storage-cleanups/legacy-measurement-20261130/`. The archive SHA256 is
`549e3e9c419159157896a22df404eb0128eeb9a22657906fa240bbdff334cc36`.

The separate `.esr-local/controlled-validation/` dataset for the newer
23-configuration study was preserved. No experimental result, gate decision,
engineering acceptance status or reported metric was changed by this cleanup.
