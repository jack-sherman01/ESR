# Physical recording and retention

The permanent physical recording target is 50 Hz. Simulation timesteps,
controller frequencies, candidate programs, initial conditions and actions are
unchanged. For a 2 ms physics timestep, retention keeps the first integration
interval in each group of ten steps. It copies the selected values exactly;
there is no interpolation or averaging. Contact offsets are rebuilt for those
selected intervals. Numerical tasks without physical timestamps are unchanged.

New direct physical recorders, controlled protocols and natural-Agent protocols
default to 50 Hz. New controlled requests bind the acquisition frequency into
their identity. State copying, contact-force extraction, encoding, rule reduction
and independent reference reconstruction operate on the selected observation
grid; no full-rate intermediate trajectory is written for later downsampling.
Forcing callbacks and physical integration still execute at every original
integration step. Legacy gantry telemetry uses the final integration interval
in each observation period to match its control-end sensor convention.

Previously frozen experiments retain their own source capsule and protocol.
The direct-acquisition implementation is a new source revision: editing the
checkout does not hot-patch running workers or change old qualification results.
Existing results are not reclassified or silently rewritten.

Previously computed task, safety and gate results are preserved and may be
shown together without separate plot groups. Historical audit outcomes were
computed from the original full-rate evidence; the 50 Hz retained trajectories
cannot fully reproduce transient contacts, full-rate peaks or every original
reference check. Each recording retains its source sampling metadata, hashes,
original step indices and an explicit retention manifest. Those are provenance
fields, not extra experimental samples or new safety decisions.

Models, model sharing, action logs, images, videos, programs and reported metrics
are preserved. The reduction applies to physical trajectory samples, not to
the complete directory size. Higher-frequency original chunks are deleted only
after the selected states and contact mappings have been verified. A failed
conversion preserves the original data and is reported separately.

Read sparse trajectories with `esrb.measurement.retention.sampled_chunks`.
New direct sampled acquisition is additionally validated by
`esrb.measurement.evidence.ObservationGrid`, which checks the exact sample count,
source indices, physical durations, clock grid, control mapping, model identity
and contact ranges. Intentional observation spacing is not a missing frame;
an omitted or corrupt expected observation still produces UNKNOWN. Detection
and reference results report the observation frequency and scope. A reported
sampled PASS concerns observed samples, not unobserved inter-sample impacts or
full-rate peaks. Duration statistics use observation intervals; they do not
establish continuous loading between those observations.

The continuous-physics decoder rejects them rather than silently treating
20 ms recording gaps as complete 2 ms integration evidence. Original result
seals describe the historical acquisition; the retention manifest binds the
current sampled files separately.

The resumable migration entry is:

```bash
python -m esrb tools data sample-physics --phase plan \
  --roots /mnt/data1/zhifeng/ESR-data/.esr-local/controlled-validation \
  --job NEW_MIGRATION --hz 50 --workers 4

python -m esrb tools data sample-physics --phase run \
  --roots /mnt/data1/zhifeng/ESR-data/.esr-local/controlled-validation \
  --job NEW_MIGRATION --hz 50 --workers 16 --executor processes \
  --barrier COORDINATOR_DRAIN_ACK.json
```

Process workers use the `spawn` start method. Only one migration writer owns
the job lock and journal. After a cold worker-count change, completed records
are reconciled against their retained-file hashes and skipped, preserved
failures stay preserved, and unjournaled transactions recover through their
existing retention commits. Increasing concurrency does not change the
sampling rule or create additional experimental episodes.

The drain receipt requires `status: DRAINED_FOR_50HZ_RETENTION` and
`active_scientific_workers: 0`. Controlled roots cannot be migrated without it.
If the original coordinator has already exited, the storage maintainer may
issue a host-verified replacement after checking all fixed queue terminal
hashes and confirming that no scientific workers, drivers or raw-file users
remain. The receipt records its actual issuer and does not claim an
acknowledgment from the exited coordinator.
Run the destructive migration on the host so its `/proc` checks can see actual
file users. No model invocation or simulation is started by this tool.

Current local migration receipts are under
`.esr-local/storage-migrations/sampling50hz-20261130/`. Existing cloud transport
snapshots require a new source revision after local sampling; their previous
file hashes must not be reused as if the source data were unchanged.

### Existing controlled-cohort switch

The explicit user-authorized switch of the five remaining running controlled cohorts is tracked by
`.esr-local/codex-background/controlled-20261124/user-amendments/switch-direct50hz-20261201-v1/status.json`.
The switch first drains already-admitted full-rate work, then resumes only remaining logical queries under frozen capsule-specific acquisition overlays. Original sources and completed evidence are preserved. New `sampling-acquisition.json` receipts bind the original logical request and the new execution amendment; direct acquisition produces 20 ms observation spacing while physical integration remains 2 ms. The raw-grid/model/hash check and independent sampled reference use that declared cadence.

These are mixed-acquisition continuations, not retroactive full-rate qualification. Their completion is reported separately from the 18 historical strictly completed method cohorts. `activation.json` records actual execution confirmation; the dispatcher waiting for natural drain alone is not proof that the formal queues have switched. Historical and new numerical results may be displayed together while their source metadata and limitations remain auditable.
