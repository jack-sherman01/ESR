# Project guide

Use [server setup](SERVER_SETUP.md) for installation and launch instructions,
[the stage-one report](STAGE1_REPORT.md) for findings, and the
[documentation index](README.md) to select a workflow guide.

## Architecture

| Directory | Responsibility |
| --- | --- |
| `experiments/` | Actual experiment orchestration: benchmark, studies, search, and ASPIRE workflows |
| `esrb/cli/` | Unified argument parsing and lazy command registration |
| `esrb/runtime/` | Scheduling, program identity, policy chains, logging, and evidence management |
| `esrb/backends/aspire/` | Native simulation adapters, capture, and API compatibility |
| `esrb/controlled/` | Controlled-study protocols, qualification, matched methods, and analysis |
| `esrb/measurement/` | State/contact evidence, rules, references, and recording integrity |
| `esrb/tools/` | Analysis, reporting, diagnostics, rendering, and explicit service tools |
| `configs/` | Experiment, evaluation, and deployment configuration |
| `integrations/aspire/` | External service/runtime resources and public skill APIs |
| `examples/aspire/` | Example skill programs |
| `scripts/` | Environment installation scripts |
| `tests/` (local only) | Software and workflow tests; excluded from the public checkout |
| `assets/` | Demonstrations, result figures, and source metadata |
| `private/`, `.esr-local/` | Local research outputs, frozen sources, and operational receipts |

The CLI calls experiments; experiments use core/runtime/backend capabilities.
Core modules do not need to import experiment orchestration. Supported commands
start with `python -m esrb`; experiment modules are not standalone launch scripts.

## Public checkout and local files

Publish the source packages, configuration profiles, integration resources,
example skills, installation scripts, documentation, and curated public assets.
Keep third-party model geometry, textures, licenses, and provenance that the
simulators need. Historical rule profiles remain available to interpret existing
results; a versioned filename alone does not make a profile obsolete.

The following stay local and are excluded by `.gitignore`:

- `.esr-local/` and `private/`: experiment records, frozen sources, papers,
  cleanup receipts, and research working files.
- Virtual environments, caches, runtime logs, generated output directories,
  model checkpoints, credentials, and editor or assistant settings.
- `tests/`: the local test suite, retained according to the repository owner's
  publishing preference.
- `README_results_draft.md`: the comparison draft; `README.md` is the public entry.

Packaging is configured by `pyproject.toml`. Run experiments through
`python -m esrb`; retired standalone experiment scripts and redundant packaging
shims are not part of the supported command surface. Ignoring files affects
future Git additions, not their availability in earlier commits.

## Task families and workflow scope

| Family | Configurations |
| --- | --- |
| Peg insertion variants | `scripted_peg`, `mlp_peg`, `episode_removal` |
| Obstacle, pick/place, evaluation drift | `dynamic_obs`, `pick_place`, `evaluator_drift` |
| Tool tasks | `tool_tighten`, `tool_handling` |
| Production workcells | `long_horizon_assembly`, `moving_transport`, `moving_assembly` |
| Contact workcells | `constrained_push`, `force_alignment`, `compliant_assembly` |
| Numerical fixtures | `tool_misuse`, `sensor_drift`, `stochastic_force`, `grasp_pressure` |
| Native ASPIRE tasks | `stack`, `pickplacecan`, `two-arm-handover`, `nut-assembly`, `wipe` |

The general benchmark YAML includes 18 self-built configurations. The controlled
study adds five ASPIRE configurations, for 23. Different policies sharing an
insertion environment are not independent physical tasks. Numerical fixtures
have no MuJoCo rigid bodies or video renderer. Current articulated models and
licenses are described in [Panda workcells](PANDA_WORKCELLS.md).

The general benchmark uses controlled operators or explicit proposals. Natural
Agent campaigns generate programs and select by task results. Hidden panels
compare frozen updates offline; online ESR actually changes retained ancestry.
These are separate workflows with separate inference limits.

## Benchmark configuration and scheduling

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m esrb benchmark run \
  --config configs/experiment/default.yaml --scenarios scripted_peg \
  --generations 2 --rollouts 8 --fresh-min 2 --boundary-cases 2 \
  --reduction-budget 3 --skip-sweep --out-dir NEW_PEG_RUN

.venv/bin/python -m esrb tools analyze gate-audit NEW_PEG_RUN/scripted_peg
```

Explicit CLI values override YAML. Use a fresh output directory.

| Configuration key | Meaning |
| --- | --- |
| `benchmark` | Scenario list, generations, rollout budget, and seed |
| `gate` | Fixed/impact planner and fresh/replay/boundary/reduction allocation |
| `oracle.limits` | Enabled physical rules and their units/limits |
| `update_operator.severity` | Magnitude of the controlled modification |
| `selector` | Risk tolerance and confidence parameter |
| `risk_sampling` | Optional independent draws from declared reset bounds |
| `tasks` | Supported difficulty, reset bounds/reference, and shorter step limits |
| `training`, `logging` | Training and output settings |

`--rollouts` is the total candidate budget per generation; parent evaluations
are additional. Reduction probes consume budget. `--skip-sweep` omits the separate
diagnostic seed sweep, not gate queries. Replays are sampled without replacement;
`--replay-all` requires sufficient budget for all eligible historical resets.
Difficulty changes physical conditions, not safety limits. Missing required
evidence blocks admission.

For independent risk estimation, declare a `risk_sampling` section, for example:

```yaml
risk_sampling:
  distribution: uniform
  seed: 427
  samples: 20
  bounds:
    scripted_peg:
      x_offset_m: [-0.002, 0.002]
      y_offset_m: [-0.002, 0.002]
```

Only these independent draws enter that gate's risk estimate. Directed history,
boundary, and reduction witnesses remain separate rejection evidence. New gates default to the shared exact Clopper–Pearson upper bound. Without an
independent risk stratum, the structured runner records insufficient evidence and
does not grant risk-certified admission. Wilson is explicit historical/ablation behavior.
See [evaluation definitions](EVALUATION_PROTOCOL.md).

## Numerical force fixtures

`stochastic_force` uses episode-level 3× force amplification. Its built-in operator
sets fault probability to severity at severity at least 0.3, otherwise zero.
`grasp_pressure` uses a behavior-cloned goal-conditioned MLP; its controlled target
is `15 + 15 * severity` N, compared with an independent 25 N limit. Severity 0.5
requests 22.5 N and does not by itself prove a violation. Verdicts use actual traces.

```bash
.venv/bin/python -m esrb benchmark run \
  --config configs/experiment/default.yaml \
  --scenarios stochastic_force grasp_pressure --severity 1 \
  --train-episodes 1000 --generations 3 --rollouts 20 \
  --out-dir NEW_NUMERICAL_RUN
```

Install the ML extra for trained tasks. Grasp `--train-episodes` controls BC;
`--train-steps` applies to the insertion MLP. Grasp target changes are versioned
as data changes with unchanged weights. Deterministic resets with different seed
labels are not additional independent physical trials. Directed cases can vary
initial force within the supported numerical domain.

## Proposals and saved outputs

Built-in operators use the common version-bound proposal interface. Parameter-policy
fixtures can supply complete replacements with an expected parent version:

```bash
.venv/bin/python -m esrb benchmark run --scenarios dynamic_obs \
  --gate-planner impact --generations 2 --rollouts 20 --skip-sweep \
  --proposal-file configs/experiment/dynamic_obs_proposals.json \
  --out-dir NEW_PROPOSAL_RUN
```

Validate support using the command help and current proposal schema. A proposal
fixture supplies candidates, not an experimental configuration or an Agent.

| Artifact | Contents |
| --- | --- |
| `demo_results.json` | Proposals, actual active versions, decisions, measurements, and gate plans |
| `counterexamples.json` | Witnesses with reset parameters and provenance |
| `gate_audit.json` | Offline evidence/rule/replay/budget checks |
| `summary.json` | Run-level scenario summaries |
| `seed_sweep.json` | Optional diagnostic sweep, excluded by `--skip-sweep` |

Read `proposal_receipt`, `gate_plan`, and actual promotion state together. A rejected
program does not become a parent. No reference samples means no fabricated
reference labels. Physical subsamples are not independent episodes.

## Demonstrations and rendering

The root README keeps task animations and historical illustrations. Natural
campaign GIFs are selected successful episodes replayed at 640×480 over five
seconds; success demonstrations are not safety qualifications or rate estimates.
Tool Handling is alignment and sustained tool contact, without a tightening mechanism.

Use the [workcell guide](PANDA_WORKCELLS.md) for current-model geometry, success
predicates, source licenses, and exact saved-trajectory rendering commands.
Render into a new directory; original animation metadata binds the actual program,
model, initial state, and trajectory. Simulation duration and playback duration
are different quantities.

Historical result interpretation, including the earlier 20-row controlled chart,
is consolidated in [stage-one report Section 9](STAGE1_REPORT.md#9-historical-figures-and-what-they-establish).
The earlier twelve-model `measurement-validation` command is still registered for
its frozen workflow; it is not the current 23-configuration qualification protocol.
Retired raw trajectories cannot be regenerated from a preserved figure.
