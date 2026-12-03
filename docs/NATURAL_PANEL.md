# Natural-update hidden panel

This protocol compares methods offline on frozen natural parent–child updates.
It does not generate new candidates or construct actual ESR ancestry. Results are
in [stage-one report Section 6](STAGE1_REPORT.md#6-frozen-natural-update-panel-filtering-versus-new-fault-discovery).
The completed panel contains 33 pairs and 2,676 unique formal executions.

## Freeze selection and initial conditions

Select three accepted updates from each of 11 learned chains. Seed 20261124 controls
selection; at most one per chain is sampled from known development-regression
anchors, with other pairs sampled from the remaining stratum. The actual sample
has four anchors plus 29 other pairs. This outcome-stratified panel cannot estimate
regression prevalence in all 417 accepted post-parent updates. Keep selection
reasons private from selectors.

Use 16 gate conditions and 20 reference conditions per task, excluding development
seeds 1–5 and discoverable prior seeds. Preserve the scan roots, accessible-history
limits, failures and hashes in `seed-inventory.json`. A new seed label is not proof
of a new physical initial state. Independent probes bind actual model/initial-state
identity, including Handover's hammer and Wipe's seed-dependent scene geometry.

Each chain's initial history comes from its first qualified parent and preceding
program, each run on the 16 gate conditions. No dangerous case is fabricated if
history contains none. Process selected updates in chronological order; do not
fill in intermediate versions or share future/cross-chain history.

| Role-based allocation | Maximum logical executions |
| --- | ---: |
| 33 pairs ×16 gate conditions ×2 programs | 1,056 |
| 33 pairs ×20 reference conditions ×2 programs | 1,320 |
| 11 chains ×2 historical programs ×16 conditions | 352 |
| Total | 2,728 |

Only identical frozen program/source/config/model/condition identities can share
actual executions. Logical query costs remain separate. The completed panel uses
65 distinct selected programs; role counts and unique physical jobs differ.
Engineering probes and model/service checks are separately charged.

## Algorithms, budget, and information isolation

Compare Task-only, Fixed, Uniform, and historical CE replay at paired-query budgets
1, 2, and 4. Fixed uses a task-specific frozen order; Uniform uses a frozen
without-replacement permutation. CE uses `[uniform, history, uniform, history]`
prefixes. History priority is recency, hit count, and frozen random tie-breaking;
unavailable/used history falls back to Uniform. At budget one or cold start CE
equals Uniform. Each method/budget/block owns its subsequent history.

Ten paired random blocks reuse physical outcomes; they are not ten new physics
replicates. A paired query charges two logical role executions. Stop additional
queries at a rejection condition, but preserve full observation of each executed
trajectory. The selector reads only queried results through `GateCache.query`;
it cannot inspect selection strata, unqueried labels, hidden reference, or other
chains. This trusted-code interface is not a malicious-code operating-system sandbox.

Separate witnessed violation, task rejection, UNKNOWN/not-evaluated, and identity
mismatch. An already confirmed violation remains valid when another rule is
unknown. Budget exhaustion means `NO_VIOLATION_FOUND_WITHIN_BUDGET`, not a risk
certificate or proof of no new fault.

Seal decisions and query traces before opening/scheduling reference outcomes.
`decisions-seal.json` binds frozen inputs and gate receipts; reference receipts
have their own seal. Recovery verifies sources, programs, job/seed/model/result,
audit and actual initial identity. Preserve old attempts. Never replace a label
or silently change a reference panel during report recovery.

## Metrics and analysis

Report finite-panel child violations, new same-seed/rule regressions, UFAR,
beneficial-update retention, UNKNOWN, query counts, detection position, unique
executions, cache hits and costs. Distinguish a detected new predicate from an
inherited fault, and matching-reference hazards from other newly observed hazards.
A gate/reference disagreement is not automatically a false positive.

Beneficial means complete reference evidence, no child violation, and higher
success count, or equal success with at least 5% fewer control steps on common
successful conditions. Early task failure cannot improve efficiency. The current
panel has no qualifying beneficial update; retention therefore has no denominator.
Do not add post-hoc positive candidates to the frozen panel.

Twenty IID zero-event reference trials give a single-policy one-sided 95% upper
bound of about 13.91%. This is not population truth, a joint parent/child guarantee,
or a binomial bound for directed CE queries. Shared seeds/programs and random
schedule blocks retain their dependence.

## Existing evidence and commands

Frozen design: `.esr-local/natural-panels/natural-panel33-g16-r20-20261125`.
Executed evidence:
`/mnt/data1/zhifeng/ESR-natural-panels/natural-panel33-g16-r20-20261130-exec-v3`.
Use the frozen execution capsule for historical dispatch/recovery, not the current
checkout. Engineering initialization/probe runs are outside formal totals. The
completed panel used full-rate audit evidence before retaining 50 Hz trajectories
and selected event witnesses; see [recording](PHYSICS_RECORDING.md).

```bash
.venv/bin/python -m esrb tools analyze natural-panel --help

.venv/bin/python -m esrb tools analyze natural-panel-review \
  --panel /mnt/data1/zhifeng/ESR-natural-panels/natural-panel33-g16-r20-20261130-exec-v3 \
  --development private/papers/rss2027-stage1/natural-analysis \
  --out NEW_ANALYSIS --plot-python /usr/bin/python3
```

The review entry point verifies seals, replays 3,960 decisions, analyzes development/
hidden generalization, incomplete release/drop evidence, matching hazards, history
hits and positive-control coverage. It starts no detector, simulator, LLM, or new
selector experiment. Preserve original decisions alongside supplementary diagnoses.
Input/output manifests bind artifacts. `positive-control-design.json` is an
unexecuted follow-up design, not completed hidden validation.
