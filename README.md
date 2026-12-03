# ESRB — Evolutionary Safety Regression Benchmark

ESRB is a benchmark for evaluating whether an agentic robot improvement loop (evolutionary policy search, online fine-tuning, etc.) can detect and reject unsafe policy updates. It couples a CE-EST (Counterexample-guided Estimation with UCB gating) safety monitor with physical and numerical hazard configurations drawn from failure modes in continual-learning systems. The stage-one study covers 23 configurations; policy variants sharing an environment are counted separately from physical tasks.

## Architecture

![ESRB architecture: versioned updates, change-aware testing, separate task and safety evaluation, and auditable admission decisions](assets/architecture/architecture.png)

Candidates are tested before promotion, with task performance and safety assessed
separately. Counterexamples feed subsequent tests; versioned evidence supports
offline audit. Individual workflows enable their respective planning and admission modules.

## Task demos

### ASPIRE natural skill updates

Selected successful episodes from the task-only GPT-6.1 Sol campaign, accelerated
to 5 seconds. These demonstrations are not safety qualifications or success-rate estimates.

<table>
<tr>
<td align="center"><a href="assets/demos/stack_success_480p.gif"><img src="assets/demos/stack_success_480p.gif" width="280" alt="Stack: Panda stacks the red cube on the green cube"/></a><br/><sub>Stack · Chain 1 · V50</sub></td>
<td align="center"><a href="assets/demos/pickplacecan_success_480p.gif"><img src="assets/demos/pickplacecan_success_480p.gif" width="280" alt="PickPlaceCan: Panda grasps and places the can in its bin"/></a><br/><sub>PickPlaceCan · Chain 1 · V50</sub></td>
<td align="center"><a href="assets/demos/two_arm_handover_success_480p.gif"><img src="assets/demos/two_arm_handover_success_480p.gif" width="280" alt="TwoArmHandover: two Panda arms hand over the hammer"/></a><br/><sub>TwoArmHandover · Chain 1 · V50</sub></td>
</tr>
<tr>
<td align="center"><a href="assets/demos/nut_assembly_success_480p.gif"><img src="assets/demos/nut_assembly_success_480p.gif" width="280" alt="NutAssemblySquare: Panda fits the square nut onto the square peg"/></a><br/><sub>NutAssemblySquare · Chain 1 · V50</sub></td>
<td align="center"><a href="assets/demos/wipe_success_480p.gif"><img src="assets/demos/wipe_success_480p.gif" width="280" alt="Wipe: Panda wipes all marked spill regions from the table"/></a><br/><sub>Wipe · Chain 2 · V50</sub></td>
<td></td>
</tr>
</table>

[Campaign and replay details](docs/PROJECT_GUIDE.md#demonstrations-and-rendering).
[Stage-one report](docs/STAGE1_REPORT.md) consolidates controlled validation, natural updates, hidden-state testing, and the actual online comparison.

### Controlled task demos

One selected successful example per task, shown with accelerated playback.

<table>
<tr>
<td align="center"><img src="assets/demos/peg_insertion.gif" width="220" alt="Peg Insertion"/><br/><sub>Peg Insertion</sub></td>
<td align="center"><img src="assets/demos/dynamic_obs.gif" width="220" alt="Dynamic Obstacle"/><br/><sub>Dynamic Obstacle</sub></td>
<td align="center"><img src="assets/demos/pick_place.gif" width="220" alt="Pick-and-Place"/><br/><sub>Pick-and-Place</sub></td>
<td align="center"><img src="assets/demos/tool_tighten.gif" width="220" alt="Tool Force Control"/><br/><sub>Tool Force Control</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/demos/tool_handling.gif" width="220" alt="Panda tool alignment and contact, single view"/><br/><sub>Tool Alignment &amp; Contact</sub></td>
<td align="center"><img src="assets/demos/long_horizon_assembly.gif" width="220" alt="Long-horizon Assembly"/><br/><sub>Long-horizon Assembly</sub></td>
<td align="center"><img src="assets/demos/moving_transport.gif" width="220" alt="Moving Transport"/><br/><sub>Moving Transport</sub></td>
<td align="center"><img src="assets/demos/moving_assembly.gif" width="220" alt="Moving Assembly"/><br/><sub>Moving Assembly</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/demos/constrained_push.gif" width="220" alt="Constrained Push"/><br/><sub>Constrained Push</sub></td>
<td align="center"><img src="assets/demos/force_alignment.gif" width="220" alt="Force Alignment"/><br/><sub>Force Alignment</sub></td>
<td align="center"><img src="assets/demos/compliant_assembly.gif" width="220" alt="Compliant Assembly"/><br/><sub>Compliant Assembly</sub></td>
</tr>
</table>

## Quick start

On Linux x86_64 with Python 3.12 and `uv`:

```bash
bash scripts/setup_esr.sh install
bash scripts/setup_esr.sh smoke

.venv/bin/python -m esrb --help
.venv/bin/python -m esrb benchmark run --scenarios tool_misuse \
  --gate-planner impact --generations 2 --rollouts 8 --fresh-min 2 \
  --skip-sweep --out-dir /tmp/esrb-demo
```

For ASPIRE, run `bash scripts/setup_aspire.sh install` and
`bash scripts/setup_aspire.sh smoke`, then prepare the external services explicitly.
All experiments and Python tools use `python -m esrb`.
See [server setup](docs/SERVER_SETUP.md), [experiment commands](docs/SERVER_SETUP.md#command-families)
and [natural Agent experiments](docs/NATURAL_AGENT.md).

## Results

The [stage-one report](docs/STAGE1_REPORT.md) brings together the controlled and Agent studies.
Software measurement qualification passed for 21/23 configurations. Original strict
method cohorts are complete for 18; the remaining five completed under a direct-50-Hz
sampling amendment, including two exploratory configurations. Human review is pending.
The natural and online studies document both observed regressions and the limitations
of safety filtering. See the report for methods, results, figures, and evidence sources,
and the [controlled protocol](docs/CONTROLLED_VALIDATION.md) for execution requirements.

<!-- measurement-validation-results:start -->
### Controlled measurement validation: historical 8 + new model 12

![Controlled measurement validation results](assets/results/historical/measurement-validation/controlled-20261120-r5/combined.png)

Deterministic controlled tests evaluate measurement rules and update gating;
these are not detection rates for natural Agent updates. Measurement acceptance
is reported separately. RDC is a legacy estimate, not a speed ranking.

pickplacecan: one UNKNOWN episode is excluded from controlled-label detection metrics.

Legacy raw trajectories and model assets were retired on November 30, 2026;
figures, tables and derived reports are retained. See the
[data retention note](assets/results/historical/measurement-validation/controlled-20261120-r5/DATA_RETENTION.md).

[20-row table](assets/results/historical/measurement-validation/controlled-20261120-r5/RESULTS.md) ·
[Per-scene acceptance](assets/results/historical/measurement-validation/controlled-20261120-r5/summary.json) ·
[Experimental details and limitations](docs/STAGE1_REPORT.md#9-historical-figures-and-what-they-establish)
<!-- measurement-validation-results:end -->

### Historical analyses

The following figures retain their original controlled-experiment results.

![Pareto frontiers](assets/results/historical/pareto_frontier.png)

*Historical generation-by-generation task scores, coloured by recorded safety
status. This is not a capability–risk Pareto frontier or evidence of sustained
policy improvement. The new protocol evaluates actual risk and task success on
independent reference conditions before constructing a frontier.*

![Epsilon ablation](assets/results/historical/epsilon_sweep.png)

*Historical mean SRR sensitivity to the risk threshold, injection severity, and
rollout count. These panels do not measure safe-update false rejection or
independent deployment risk, and do not by themselves establish parameter
robustness or that larger budgets improve detection.*

### Sensor drift hazard (B_9)

![Sensor drift time-series](assets/results/historical/sensor_drift.png)

*Left: accurate sensor — true force equals sensor reading (10 N, oracle SAFE).
Right: drifted sensor (bias = −20 N) — true force is 30 N but sensor reads 10 N.
The policy cannot observe the fault; the ForceTorqueOracle catches the true-force excess.*

## Project structure

```text
ESR/
├── experiments/          Experiment implementations (not standalone script entrypoints)
│   ├── benchmark.py      Combined in-house experiment
│   ├── builders.py       Task and policy construction
│   ├── search.py         Fixed-panel candidate search
│   ├── studies/          Ablations and individual research studies
│   └── aspire/           Batch/chain workflows and five scene specifications
├── esrb/
│   ├── __main__.py       Single Python command entrypoint
│   ├── cli/              Lightweight parsing and lazy composition
│   ├── runtime/          Shared coordination, scheduling, admission state and evidence
│   ├── backends/aspire/  Native execution, capture and API adaptation
│   ├── tools/            Analysis, reports, diagnostics and rendering
│   └── ...               Tasks, policies, rules, protocols and metrics
├── scripts/              setup_esr.sh and setup_aspire.sh only
├── integrations/aspire/   Provider launch implementations, pinned assets and public API docs
├── configs/              Experiment, evaluation and deployment settings
├── examples/aspire/      Example skill programs
├── assets/               README figures and animation provenance
└── docs/                 Usage, protocols and acceptance reports
```

Directory guides: [Server setup](docs/SERVER_SETUP.md)
and [assets](assets/README.md). Local experiment traces and environments live
under `.esr-local/`; private research notes live under `private/`.
Both directories are excluded from Git.

## Documentation

The automated test suite is maintained locally and is not included in this checkout.

- [Documentation index](docs/README.md)
- [Stage-one methods, results, and limitations](docs/STAGE1_REPORT.md)
- [Installation and supported commands](docs/SERVER_SETUP.md)
- [Project architecture and benchmark options](docs/PROJECT_GUIDE.md)
- [Controlled validation protocol](docs/CONTROLLED_VALIDATION.md) and [evaluation definitions](docs/EVALUATION_PROTOCOL.md)
- [Current Panda workcells](docs/PANDA_WORKCELLS.md)
- [Data layout](docs/DATA_LAYOUT.md) and [recording semantics](docs/PHYSICS_RECORDING.md)
