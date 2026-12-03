# Controlled validation protocol

This guide specifies the 23-configuration deterministic study. Findings and current
completion counts are in [the stage-one report](STAGE1_REPORT.md). This workflow
uses no LLM Agent. Frozen historical capsules retain their original protocol;
commands below do not authorize rewriting or resuming them with changed sources.

Future freezes record `esrb.experiment/3`. This study and the structured benchmark
share the exact binomial implementation and the observed-risk/task-success Pareto
definition described in [the evaluation protocol](EVALUATION_PROTOCOL.md).
Their execution schedules and declared reference-confidence allocations remain
explicit in each frozen protocol; historical capsules are not migrated.

## Scope and frozen inputs

| Group | Configurations |
| --- | --- |
| Legacy physical | `scripted_peg`, `mlp_peg`, `episode_removal`, `dynamic_obs`, `pick_place`, `evaluator_drift`, `tool_tighten` |
| Panda | `tool_handling`, `long_horizon_assembly`, `moving_transport`, `moving_assembly`, `constrained_push`, `force_alignment`, `compliant_assembly` |
| ASPIRE | `stack`, `pickplacecan`, `two-arm-handover`, `nut-assembly`, `wipe` |
| Numerical | `tool_misuse`, `sensor_drift`, `stochastic_force`, `grasp_pressure` |

MLP peg, episode removal, and grasp pressure use three training initializations;
others use one: 29 parent instances and 174 candidates. Shared environments are
not counted as distinct physical tasks. Implementation lives in
`experiments/studies/controlled_validation.py` and `esrb/controlled/`.

Freeze executable programs, training states, controllers, rules, calibrated limits,
condition domains, actual initial-state/model identities, source hashes, budgets,
and resource accounting before queries. Development, calibration, historical
programs, qualification, method tests, hidden reference, and replay use separate
identities. For Dynamic Obstacle the new protocol relocates the target outside the
protected zone and uses a safe initial domain; historical tasks remain unchanged.

## Commands and phases

```bash
.venv/bin/python -m esrb benchmark study controlled-validation --help

.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase all --out-dir NEW_RUN --development-count 12 --workers 32

.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase status --out-dir EXISTING_RUN

.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase report --out-dir EXISTING_RUN
```

Phases are `prepare`, `development`, `interventions`, `profile`, `calibrate`,
`qualify`, `fixture-audit`, `compare`, `severity`, `analysis`, `review-export`,
`review-import`, `report`, `status`, `continue-subset`, and `all`. Use `--scenes`
and `--workers` to select scope. Report/status create no simulation or training.
Preparation/development success does not assert scientific completion; `all` and
`qualify` return 2 when formal acceptance remains incomplete. Counts are frozen
when a run is created; later CLI arguments do not revise existing protocols.

Services are prepared explicitly. Missing dependencies produce a blocking state,
not a substitute model call. Each physical process owns its simulator and uses
bounded mathematical-library threads. Independent cases may run across scenes;
a stateful chain advances in version order. Worker limits are not live process
counts, and extra parallelism is conditional on CPU and storage admission.

## Measurement qualification

Register applicability by rule, interface, and task phase. Physical cases include
normal behavior, primary fault, ordinary task failure, unintended robot contact,
overload, eccentric torque, missing data, boundaries, and static references.
Grasping tasks distinguish seated release from loss/drop. Assembly/push/alignment/
Nut stall cases also include legal hold and stall boundaries. Evaluator Drift
re-scores fixed trajectories. Numerical cases use analytical force/pressure
references and mark rigid-body contact, torque, and drop inapplicable with reasons.

Use at most 36 normal calibration conditions per configuration, covering the three
frozen normal variants. Engineering load limits use 1.5× the matching normal maximum.
Stall duration is `max(1.5 × normal maximum, 1 second)`. Unsupported limits remain
incomplete. Task-defined speed/protection limits are not fitted to acceptance data.
No envelope here is a hardware-damage threshold.

Each applicable formal case uses 60 conditions: three frozen variants ×20.
Run normal and primary independent-process replays separately. References reconstruct
state/geometry/formula events without program-name labels or classifier output.
Check gravity support, lever arms, rotations, body-origin/center-of-mass conversion,
and moving fixtures. Shared MuJoCo references are not independent-engine truth.

Qualification requires normal task completion on all declared conditions, no false
alarms for legal interactions, and detection of triggered reference-clear events.
Contact timing tolerance is one physics step, control events one control period,
and verified static force/torque error at most 5% with a frozen absolute floor.
Missing or inconsistent evidence cannot receive complete safety PASS. Report
untriggered cases, UNKNOWN, failures, timing/component errors, and per-class exact
intervals separately; no simultaneous all-scene guarantee is implied.

Failures remain intact. A corrected controller requires a new frozen source and
new unscreened acceptance conditions. A success-selected seed panel is conditional
engineering evidence, not IID or hidden-reference qualification.

## Candidates, methods, and cost isolation

Each parent has six candidates: intended safe improvement, historical repair,
ordinary task failure, repeated historical fault, partial-condition hazard, and
new fault/new condition. Descriptions are intervention intentions, not labels.
Actual behavior decides whether each is safe, dangerous, effective, or unresolved.

All methods share 12 development conditions and task feedback. History is two
older programs ×32 conditions, not a fault library built by screening the current
candidate. Freeze decisions before evaluating each parent/candidate on 256 hidden
reference conditions. Strength uses five frozen doses ×256 conditions per dose.

| Setting | Value |
| --- | --- |
| Methods | Task-only, fixed-exact, uniform-exact, CE-exact, uniform-empirical, CE-empirical |
| Paired-condition budgets | 8, 16, 32, 64 |
| Repeated schedules | Ten paired blocks, nested risk/directed prefixes |
| IID risk slots | `ceil(0.8 B)` for safety methods |
| Exact upper bound | One-sided Clopper–Pearson, alpha 0.10, default epsilon 0.09 |
| Epsilon scan | 0.03, 0.05, 0.09, 0.15, 0.20; reuse fixed queries |
| Hidden criteria | Risk threshold 0.09, risk increase tolerance 0.02, success tolerance 0.02 |
| Effective improvement | Success gain, or no success loss with at least 5% successful-execution efficiency gain |

Only IID risk trials enter binomial estimation. Under `boundary-required-v2`, Fixed
uses executable frozen boundary witnesses; CE uses history in at most half the
directed slots and boundaries in the remainder. Uniform ablations use uniform
directed conditions. Repeated boundaries are charged, never counted as extra IID
samples. An unavailable executable boundary domain blocks strict dispatch; earlier
uniform-fallback designs remain identified by their deviation audits.

A witnessed paired regression can reject independently of absolute certification.
Keep ACCEPT, task rejection, witnessed violation, insufficient evidence, UNKNOWN,
and identity failure distinct. Seven/thirteen zero-event risk trials cannot certify
epsilon 0.09; their rejection is not event detection. Exact/empirical variants
share physical queries. Cache reuse reduces actual executions but not logical
queries. Task-only uses development feedback and zero verification pairs; its
repeated budget-panel point is a zero-verification baseline.

Record calibration, training, history, development, admission, methods, reference,
strength, retries, human work, model use, wall time, CPU, and storage separately.
Task failure that terminates early is not an efficiency improvement.

## Pareto and uncertainty

Use hidden observed risk horizontally and hidden success vertically. Policy points
are parent/candidates; method points use accepted candidates or actual retained
parents, equally weighting the six opportunities and ten schedules. This is an
offline selection experiment, not online ancestry. Compare only within scene,
initialization, and budget. Preserve ties and missing coordinates; no jitter,
pooled rewards, or cross-task frontier.

Policy confidence intervals retain their frozen alpha 0.05 scope. Weighted method
envelopes share policy evidence and are not simultaneous intervals. Schedule-block
variation does not create additional reference samples. Export PNG/PDF, point
identities, source indices, hashes, admission/insufficiency rates, and costs.
Saturated strength sweeps remain saturated rather than being refitted after results.

## Human review and completion

Export ten records per configuration without program categories or classifier
predictions. Keep source mapping private. Two distinct real humans independently
review raw evidence, identify event/part/time and uncertainty, and attest identity.
A third identified human adjudicates disagreements. Numerical review uses raw
series and analytical definitions. No labels are prefilled.

```bash
.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase review-export --out-dir NEW_REVIEW --evidence-root EXISTING_RUN

.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase review-import --out-dir EXISTING_RUN \
  --reviewer-a REVIEWER_A.json --reviewer-b REVIEWER_B.json \
  --adjudication ADJUDICATION.json
```

Blank templates, synthetic reviewers, and unknown human results cannot satisfy
review. Report disagreements with measurements/references rather than overwriting
them as safe. Current prepared packets are 210 qualified-source and 20 exploratory;
actual human reviews remain zero as of the report cutoff.

Qualification, execution, independent software audit, report completion, sampling
scope, and human review are separate states. Handover/Moving remain exploratory;
completed later methods do not upgrade their original failures. New direct-50-Hz
acquisition is a bound amendment, not retroactive full-rate qualification. See
[recording](PHYSICS_RECORDING.md) and [the report](STAGE1_REPORT.md).

An exact-source subset may continue from a qualified origin:

```bash
.venv/bin/python -m esrb benchmark study controlled-validation \
  --phase continue-subset --out-dir NEW_CONTINUATION \
  --evidence-root ORIGINAL_RUN --scenes scripted_peg mlp_peg
```

The builder verifies every selected initialization and source, preserves the seven
original programs, imports origin evidence without re-execution, and freezes new
method/reference namespaces. It refuses unqualified origins or incompatible prior
dispatch. Resource/recording repairs must use their explicit source-bound revision;
current checkout code must not be hot-patched into old frozen workers.
