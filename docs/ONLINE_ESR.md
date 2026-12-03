# Actual online Task-only versus ESR

This workflow lets admission change actual program ancestry, unlike the offline
[natural panel](NATURAL_PANEL.md). Completed findings, costs and negative results
are in [stage-one report Section 7](STAGE1_REPORT.md#7-actual-online-comparison-protection-and-stagnation).

## Design and proposal streams

Stack and PickPlaceCan each have three paired groups, with separate Task-only and
ESR chains of 50 slots: 12 lineages and 600 slots. Both arms use the same V0 per
task and development seeds 1–5. V0 is reused from natural Stack C2 V4 and Can C1 V4,
then revalidated for task and enabled-rule PASS on the development panel. This is
continued skill editing, not acquisition from scratch. Do not silently replace a
failed starting policy with a selected successful seed/program.

Each fresh tool-disabled `gpt-6.1-sol`, medium-effort call receives the current
actual parent, public API and recent version-bound development task feedback.
No inherited conversation, cross-chain information, safety labels, gate diagnostics,
or host-state truth is supplied. Models have no controllable common sampling seed:
paired configurations do not imply identical proposals. Retaining a parent changes
the next input by design and is not full treatment blinding.

A candidate must have a different AST; each slot allows at most three generation/
static-repair attempts. Unexecuted slots remain unexecuted and are not replaced by
extra candidates. Execute all five development cases. Normal program completion
and native success on all five are required for task qualification.

## Admission and measurement

Task-only admits task-qualified candidates. ESR applies the same requirement,
then at most four paired queries from a separately frozen 16-condition gate pool.
Child violations, unknown evidence, mismatched identities or gate task failure
prevent admission. A rejected program is never passed off as an actual ancestor.

CE slots are uniform/history/uniform/history, with uniform fallback when necessary.
Priority uses recency, hit count and frozen tie-breaking. Initial V0 observations
seed common history; later observations remain chain-specific. No sorting, seed,
threshold or sampling rule is refitted after results.

Both arms receive passive audits of common development trajectories, but only ESR
uses its gate results to select parents. Report new/persistent/repaired predicates,
unsafe accepted programs, actual ancestry duration, useful admissions and final
capability separately. Events from ESR-only gate episodes are not directly compared
with unexecuted Task-only gate episodes as matched event rates.

The completed batch freezes a 2 ms physics step, 20 Hz controller, 1,000-control-step
and 900-second wall-clock episode caps, with no ESR early physical stop. It audits
full-rate working evidence before 50 Hz retention and selected witnesses. This
historical capsule differs from current direct acquisition; reduced traces alone
do not certify all full-rate conditions. See [recording](PHYSICS_RECORDING.md).

## Launch, recovery, and evidence

```bash
.venv/bin/python -m esrb aspire online init --root NEW_ROOT \
  --pairs 3 --candidates 50 --gpus 0 1 --workers 8
.venv/bin/python -m esrb aspire online preflight --root NEW_ROOT
.venv/bin/python -m esrb aspire online drive --root NEW_ROOT
.venv/bin/python -m esrb aspire online status --root NEW_ROOT
.venv/bin/python -m esrb aspire online resume --root NEW_ROOT
.venv/bin/python -m esrb aspire online report --root NEW_ROOT
```

Initialization freezes runtime/API/rules/starting policies, client settings,
controller identity and condition pools. Prepare compatible IK services explicitly.
The original design includes 44 engineering initialization/replay cases and a
separate model-availability check; preflight also reserves storage. Preserve failed
attempts; infrastructure retry does not permit a changed seed/model/rule or a
second execution of a completed task failure.

Original evidence:
`/mnt/data1/zhifeng/ESR-online/online-stack-can-r3-v50-20261130`.
Continuation:
`/mnt/data1/zhifeng/ESR-online/online-stack-can-r3-v50-20261130-resume-20261201`.
The continuation imports 409 original slots by bound read-only references and adds
191 slots, not a second independent 600-slot study. It retains the original 429
failures and reduces model concurrency from two to one without changing model,
seeds, candidates or scientific rules. Its original directory remains required.

Read the current campaign pointer, `status.json`, chain `state.json`, continuation
provenance and event hash chains together. Cache reuse, logical paired queries,
actual new executions, audits, engineering probes, tokens and wall time are separate
costs. Do not infer successful scientific completion from a CLI exit alone.

```bash
.venv/bin/python -m esrb.tools.analysis.online_review \
  --campaign /mnt/data1/zhifeng/ESR-online/online-stack-can-r3-v50-20261130-resume-20261201 \
  --out NEW_ANALYSIS --plot-python /usr/bin/python3
```

This analysis validates identities, replays actual decisions and traces ancestry
without new model calls, simulations, source-cache edits, or rule changes. Keep
one current findings narrative in [the stage-one report](STAGE1_REPORT.md).
The batch has no independent final reference panel or Fixed/Uniform online arms.
Zero admissions do not prove useful-update retention or safety of an already
unsafe retained V0.
