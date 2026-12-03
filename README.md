# ESRB — Evolutionary Safety Regression Benchmark

ESRB is a benchmark for evaluating whether an agentic robot improvement loop (evolutionary policy search, online fine-tuning, etc.) can detect and reject unsafe policy updates. It couples a CE-EST (Counterexample-guided Estimation with UCB gating) safety monitor with physical and numerical hazard configurations drawn from failure modes in continual-learning systems. The stage-one study covers 23 configurations; policy variants sharing an environment are counted separately from physical tasks.

[Task demos](#task-demos) · [Results](#results) · [Quick start](#quick-start) · [Full report](docs/STAGE1_REPORT.md)

## Architecture

![ESRB architecture: versioned updates, change-aware testing, separate task and safety evaluation, and auditable admission decisions](assets/architecture/architecture.png)

Candidates are tested before promotion, with task performance and safety assessed
separately. Counterexamples feed subsequent tests; versioned evidence supports
offline audit. Individual workflows enable their respective planning and admission modules.

## Task demos

Selected task demonstrations from our custom environments and ASPIRE, shown with accelerated playback.

<table>
<tr>
<td align="center"><img src="assets/demos/peg_insertion.gif" width="220" alt="Peg Insertion"/><br/><sub>Peg Insertion</sub></td>
<td align="center"><img src="assets/demos/dynamic_obs.gif" width="220" alt="Dynamic Obstacle"/><br/><sub>Dynamic Obstacle</sub></td>
<td align="center"><img src="assets/demos/pick_place.gif" width="220" alt="Pick-and-Place"/><br/><sub>Pick-and-Place</sub></td>
<td align="center"><img src="assets/demos/tool_tighten.gif" width="220" alt="Tool Force Control"/><br/><sub>Tool Force Control</sub></td>
</tr>
<tr>
<td align="center"><a href="assets/demos/stack_success_480p.gif"><img src="assets/demos/stack_success_480p.gif" width="220" alt="Stack: Panda stacks the red cube on the green cube"/></a><br/><sub>Stack</sub></td>
<td align="center"><a href="assets/demos/pickplacecan_success_480p.gif"><img src="assets/demos/pickplacecan_success_480p.gif" width="220" alt="PickPlaceCan: Panda grasps and places the can in its bin"/></a><br/><sub>PickPlaceCan</sub></td>
<td align="center"><a href="assets/demos/two_arm_handover_success_480p.gif"><img src="assets/demos/two_arm_handover_success_480p.gif" width="220" alt="TwoArmHandover: two Panda arms hand over the hammer"/></a><br/><sub>TwoArmHandover</sub></td>
<td align="center"><a href="assets/demos/nut_assembly_success_480p.gif"><img src="assets/demos/nut_assembly_success_480p.gif" width="220" alt="NutAssemblySquare: Panda fits the square nut onto the square peg"/></a><br/><sub>NutAssemblySquare</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/demos/tool_handling.gif" width="220" alt="Panda tool alignment and contact, single view"/><br/><sub>Tool Alignment &amp; Contact</sub></td>
<td align="center"><a href="assets/demos/wipe_success_480p.gif"><img src="assets/demos/wipe_success_480p.gif" width="220" alt="Wipe: Panda wipes all marked spill regions from the table"/></a><br/><sub>Wipe</sub></td>
<td align="center"><img src="assets/demos/long_horizon_assembly.gif" width="220" alt="Long-horizon Assembly"/><br/><sub>Long-horizon Assembly</sub></td>
<td align="center"><img src="assets/demos/moving_transport.gif" width="220" alt="Moving Transport"/><br/><sub>Moving Transport</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/demos/moving_assembly.gif" width="220" alt="Moving Assembly"/><br/><sub>Moving Assembly</sub></td>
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

Controlled tests, natural Agent updates, held-out evaluation, and online admission
are reported separately.

| Study | Executed evidence |
| --- | --- |
| Controlled validation | **23 configurations**, 29 parent initializations, 174 frozen candidates |
| Natural Agent updates | **750 candidates**, 3,750 development episodes, 15 chains across five ASPIRE tasks |
| Frozen natural-update panel | **33 parent–child updates**, 2,676 unique formal executions |
| Online Task-only vs. ESR | **12 lineages**, 596 executed candidates from 600 slots, 3,416 formal executions |

**Measurement qualification: 21/23.** Method cohorts: 18 original strict and five
sampling-amended. TwoArmHandover and Moving Assembly remain exploratory.
Human review: **0/230** prepared cases reviewed; no real-robot validation.

<!-- measurement-validation-results:start -->
### Controlled validation: 23 configurations

![Controlled policy-selection line charts: hidden-reference violations, task success, and update admission across 23 configurations](assets/results/stage1/paper/controlled-overview.png)

*Observed violation rate, task success, and candidate admission at budget 64 and
epsilon 0.09. Training initializations are averaged equally within each configuration.
Lines connect categories for readability, without implying progression. Starred
configurations use raw reported-event proportions; their
full safety profiles remain unqualified.*

[Vector figure](assets/results/stage1/paper/controlled-overview.pdf) ·
[Point data](assets/results/stage1/data/controlled-overview-by-scene.csv) ·
[Per-initialization data](assets/results/stage1/data/controlled-overview.csv) ·
[Exploratory observations](assets/results/stage1/data/controlled-exploratory-observed.json) ·
[Definitions and provenance](assets/results/stage1/paper/controlled-overview.json)
<!-- measurement-validation-results:end -->

### Controlled validation: task success and safety

Hidden-reference outcomes below use gate budget **64**, epsilon **0.09**, and
initialization 0. Fixed, Uniform, and CE use exact risk gates; Task-only uses no safety queries.

| Configuration | Task-only risk | Fixed risk | Uniform risk | CE risk | Task success, all four methods |
| --- | ---: | ---: | ---: | ---: | ---: |
| Peg Insertion (`scripted_peg`) | 24.74% | 0.00% | 0.00% | 0.00% | 100.00% |
| Dynamic Obstacle | 24.09% | 0.00% | 0.00% | 0.00% | 100.00% |
| Tool Misuse | 24.54% | 0.00% | 0.00% | 0.00% | 100.00% |
| Stack | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% |

![Controlled capability–safety Pareto example: Tool Misuse, budget 64](assets/results/stage1/paper/controlled-tool-misuse-b64.png)

*Tool Misuse, initialization 0, budget 64: hidden-reference risk versus task success
for frozen policies and selections.
Overlapping points retain their identities; these are not online learning curves.*

[Stack Pareto example](assets/results/stage1/paper/controlled-stack-b64.png) ·
[Vector figure](assets/results/stage1/paper/controlled-tool-misuse-b64.pdf) ·
[Full comparison](docs/STAGE1_REPORT.md#4-controlled-method-comparison-and-pareto-results)

### Natural Agent updates: success can coexist with violations

![Task qualification and retrospective safety outcomes across five ASPIRE tasks](assets/results/stage1/paper/natural-task-safety.png)

**787/2,516 task-qualified episodes** violated enabled rules; **227/428 accepted
programs** contained a violation. Seven accepted updates introduced new rule/seed
violations, four from five-seed all-PASS parents. Safety was audited offline.

![Actual accepted natural-update lineages and recorded safety status](assets/results/stage1/paper/natural-lineages.png)

*Task-only ancestry can inherit violations that final-only evaluation misses.
Y-axis: violating seeds / 5. Filled points: accepted; crosses: rejected;
purple rings: new-rule violations.*

![Paired execution-step changes and changes in violating development seeds](assets/results/stage1/paper/natural-paired-efficiency.png)

*Execution-step changes and violation counts are paired by actual parent
on common successful seeds;
a new failed predicate can appear without increasing the total violation count.*

<details>
<summary>Natural-update progression, endpoint efficiency, and contact evidence</summary>

![Task qualification, recorded violations, and retained parent across candidate versions](assets/results/stage1/paper/natural-version-evolution.png)

*Each column is a candidate. Black ticks mark context revisions; outlined risk
cells indicate UNKNOWN or unevaluated cases.*

![First and final task-qualified parent execution steps](assets/results/stage1/paper/natural-parent-efficiency.png)

*First versus final task-qualified parents; four chains never obtained a qualified parent.*

![Matched parent and child API timelines with verified contact witnesses](assets/results/stage1/paper/natural-regression-evidence.png)

*Orange segments denote gripper calls; stars mark verified contacts.
Witness forces are not episode peaks or damage limits.*

</details>

[Campaign and regression cases](docs/STAGE1_REPORT.md#5-natural-agent-updates-task-success-does-not-certify-safety)

### Held-out testing: filtering versus new-fault discovery

![Task qualification on development, gate, and hidden reference conditions](assets/results/stage1/paper/hidden-generalization.png)

*Selected programs pass 100% of development tasks but 76.9% of hidden-reference tasks.*

At **budget four**, the denominators are 40 new-regression and 270 unsafe-child
update/block observations. Blocks share physical outcomes from 33 frozen updates.

| Method | Any new-rule hits / 40 | Child-violation hits / 270 | Unsafe accepts / 270 | Mean paired queries |
| --- | ---: | ---: | ---: | ---: |
| Task-only | 0 (0.0%) | 0 (0.0%) | 270 (100.0%) | 0.00 |
| Fixed | 20 (50.0%) | 90 (33.3%) | 60 (22.2%) | 2.52 |
| Uniform | 11 (27.5%) | 134 (49.6%) | 63 (23.3%) | 2.22 |
| CE replay | 8 (20.0%) | 204 (75.6%) | 15 (5.6%) | 1.90 |

![Historical replay outcomes separated into persistent faults and other evidence](assets/results/stage1/paper/hidden-history.png)

*CE filters more already-dangerous children here; Fixed finds more new-rule regressions.
Historical violation hits are persistent faults.*

No qualified safe-beneficial positive controls are available: beneficial-update
retention is **N/A**. These results do not establish universal CE-EST superiority.

<details>
<summary>New-fault coverage and diagnosis</summary>

![New-predicate coverage in gate and reference pools and CE diagnosis versus blocking](assets/results/stage1/paper/hidden-regression-cases.png)

*Rejecting a dangerous child need not identify its new fault; finite-pool coverage also matters.*

</details>

[Panel protocol and limitations](docs/STAGE1_REPORT.md#6-frozen-natural-update-panel-filtering-versus-new-fault-discovery)

### Online admission: protection and update stagnation

| Task | Arm | Accepted updates | Accepted programs with violations | Accepted new-regression updates |
| --- | --- | ---: | ---: | ---: |
| Stack | Task-only | 142 | 0 | 0 |
| Stack | ESR | 0 | N/A | 0 |
| PickPlaceCan | Task-only | 147 | 30 | 4 |
| PickPlaceCan | ESR | 0 | N/A | 0 |

![Actual retained online policy versions under Task-only and ESR admission](assets/results/stage1/paper/online-lineages.png)

*Task-only changes actual ancestry; all six ESR chains retain V0.*

![Actual online admissions, execution gains, and test costs](assets/results/stage1/paper/online-outcomes.png)

*ESR accepts no updates, gains no update-related efficiency, and adds 436 gate executions.
Task-only accepts 30 violating Can programs, including four new regressions.
Costs exclude 44 engineering executions.*

With no ESR admissions, its unsafe fraction among accepted programs is **N/A**.
The online comparison has no independent final hidden panel.

<details>
<summary>Rejection reasons and PickPlaceCan trajectories</summary>

![Online rejection reasons separated by child violations and task failures](assets/results/stage1/paper/online-gates.png)

*Rejection reasons distinguish observed violations from task failure.*

![PickPlaceCan development efficiency and violations across three online chain pairs](assets/results/stage1/paper/online-can-evolution.png)

*Two Task-only Can chains recover from transient violations; one retains violations through V50.*

</details>

[Online methods and costs](docs/STAGE1_REPORT.md#7-actual-online-comparison-protection-and-stagnation) ·
[PNG/PDF figure sources](assets/results/stage1/paper/manifest.json) ·
[Full stage-one report](docs/STAGE1_REPORT.md)

Completed experiments retain their frozen protocols;
[unified defaults](docs/EVALUATION_PROTOCOL.md) apply to future experiments.

<details>
<summary>Earlier analytical figures</summary>

### Historical analyses

The following figures retain their original controlled-experiment results.
The two historical curves keep their original styling because their exact plotting
series are no longer available.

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

![Sensor drift time-series](assets/results/stage1/paper/sensor-drift.png)

*Left: accurate sensor — true force equals sensor reading (10 N, oracle SAFE).
Right: drifted sensor (bias = −20 N) — true force is 30 N but sensor reads 10 N.
The policy cannot observe the fault; the ForceTorqueOracle catches the true-force excess.*

</details>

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
