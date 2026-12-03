# Data layout and provenance

Code and public documentation live in the checkout. Large research data use local
data disks and project links. Do not infer present mount locations, migration
completion, disk use or active workers from an old narrative; inspect real paths
and the bound status/delivery receipts.

## Evidence locations

| Evidence | Project/local entry |
| --- | --- |
| Controlled 23-configuration raw runs | `.esr-local/controlled-validation/`, normally under `/mnt/data1/zhifeng/ESR-data/.esr-local/controlled-validation/` |
| Controlled frozen sources, repairs and status matrices | `.esr-local/codex-background/controlled-20261124/` |
| Natural campaign coordination | `.esr-local/natural-campaigns/natural-seeds1to5-r3-v50-20261118` |
| Natural raw programs and episodes | `/mnt/data1/zhifeng/ESR-natural/20261118-r3-v50/` |
| Consolidated natural safety audit | `private/analysis/natural-safety-20261119/`, under the data1 `ESR-data/private/analysis/` tree |
| Executed natural hidden panel | `/mnt/data1/zhifeng/ESR-natural-panels/natural-panel33-g16-r20-20261130-exec-v3` |
| Online original and bound continuation | `/mnt/data1/zhifeng/ESR-online/online-stack-can-r3-v50-20261130` and its `-resume-20261201` continuation |
| Paper tables, cases and source indices | `private/papers/rss2027-stage1/` |
| Consolidated findings | [STAGE1_REPORT.md](STAGE1_REPORT.md) |
| Public animations and figures | `assets/`, with source metadata |
| Storage migration/cleanup receipts | `.esr-local/storage-migrations/`, `.esr-local/storage-cleanups/` |

The data2-to-data1 natural migration records are under
`.esr-local/storage-migrations/data2-to-data1-20261201/`. Consult `status.json`,
`terminal.json` where present, and final `delivery.json`; planning or a running
status is not completion. Historical data2 paths can be retained as symbolic links.
Verify real paths before copying or deleting, and preserve hardlink relationships.

## Run contents and interpretation

A run binds protocol/source hashes, executable parent/candidate identities, actual
initial states and models, requests/attempts, action logs, physical chunks, task
results, rule/reference records, decisions and actual promotions. Calibration,
qualification, method queries, hidden reference, strength, replay, retries and
reporting are different phases and costs. Frozen capsules, original failures and
imported evidence retain their identities after offline recovery.

A source-index manifest locates retained files. Pruning indices preserve removed
paths and hashes; they are not substitutes for deleted raw evidence. Consolidated
natural v2 predicates and no-execution diagnoses are already in the primary audit;
do not stack retired supplemental directories on top of it. Source/definition and
fixture records are located through its retained provenance indices.

`stage1-evidence/controlled-scene-status.csv`, `controlled-points.csv`,
`controlled-default-methods.csv`, and `sources.json` in the paper directory provide
current derivative indices. They preserve qualification/acquisition scope and exact
point sources. Current narrative reports are not additional physical experiments.

## Retired twelve-model data

The earlier `controlled-20261120-r5` raw trajectories and models were retired on
November 30, 2026. Its historical eight-plus-twelve figure, CSV, summaries, and
verified metadata remain under `assets/results/historical/measurement-validation/controlled-20261120-r5/`
and the local metadata archive. See the [retention receipt](../assets/results/historical/measurement-validation/controlled-20261120-r5/DATA_RETENTION.md).
This is not the newer 23-configuration dataset. Removed physical trajectories
cannot be replayed or freshly raw-audited from the figure or a hash index.

## Sampling, models, and storage accounting

Current direct acquisition is 50 Hz with original dynamics steps. Historical
full-rate audit conclusions retain their source metadata after 50 Hz retention;
see [recording](PHYSICS_RECORDING.md). Retention failures preserve originals.
Models use immutable content-addressed sharing and byte-exact reconstruction.

Logical referenced bytes are not unique allocated bytes. Shared inodes and imported
phase links prevent adding directory sizes as exclusive use. A cloud upload binds
a particular source snapshot; after local sampling or pruning its old transport
hashes do not describe the changed snapshot. Data migration and source sharing
do not change scientific labels, decisions or sample denominators.
