# Stage One: Controlled Validation and Agent Safety Regression

**Evidence cutoff: December 2, 2026.** This is the consolidated stage-one report. It replaces the previous controlled-results overview and Agent overview. Original experimental records, failed attempts, independent audits, tables, figures, and frozen protocols remain separate evidence artifacts; this editorial consolidation changes no scientific result.

Navigation: [findings](#1-findings-and-completion-status) · [definitions](#2-questions-evidence-levels-and-terminology) · [controlled coverage](#3-controlled-experiment-coverage) · [methods and Pareto](#4-controlled-method-comparison-and-pareto-results) · [natural updates](#5-natural-agent-updates-task-success-does-not-certify-safety) · [hidden panel](#6-frozen-natural-update-panel-filtering-versus-new-fault-discovery) · [online comparison](#7-actual-online-comparison-protection-and-stagnation) · [recording and audits](#8-recording-performance-and-provenance) · [historical figures](#9-historical-figures-and-what-they-establish) · [remaining work](#10-submission-claims-limitations-and-remaining-work) · [reproduction](#11-evidence-map-and-reproduction).

## 1. Findings and completion status

The experiments establish an auditable route from a program update to task outcomes, observed safety events, admission decisions, and the identity of the retained policy. They also demonstrate why task success, unsafe behavior, and a newly introduced safety regression must be measured separately.

The strongest findings are:

1. Controlled experiments cover all **23 configurations, 29 parent initializations, and 174 frozen candidates**. Software measurement qualification passed for **21/23 configurations**. Two configurations remain unqualified and exploratory.
2. **18/23 configurations have complete method cohorts under the original strict protocol**, including independent audits and reports. The remaining **five cohorts completed under a direct-50-Hz sampling amendment**; two of these are exploratory. All 23 now have executed method evidence, but this is not 23 strict qualifications or completion of every research requirement.
3. Task-only selection can retain programs with measured violations. In the natural Agent campaign, **787 task-qualified episodes also violated enabled safety rules**. Seven accepted updates introduced a new rule/seed violation relative to their actual parent; four had a parent that passed the entire five-seed development panel.
4. Historical counterexamples help filter already dangerous candidates, but need not discover newly introduced hazards. In the frozen natural-update panel at budget four, CE replay detected any child violation more frequently than the alternatives, while its new-regression detection was lower than fixed testing. Historical hits were overwhelmingly persistent parent faults.
5. Actual online admission changes subsequent ancestry. Task-only accepted **30 unsafe PickPlaceCan programs**, including **four newly regressing updates**. ESR accepted **zero candidates across six chains**. This prevented new versions from entering those lineages and also eliminated all update-related gains; it is not an unqualified safety–capability success.

| Deliverable | Verified status | Interpretation |
| --- | --- | --- |
| Configuration coverage | 23 configurations; 29 parents; 174 candidates | Shared environments and policy variants are not distinct physical tasks |
| Software measurement qualification | 21/23 configurations; 27/29 parents | Handover and Moving Assembly remain unqualified |
| Original strict method cohorts | 18/23 configurations; 24/29 parents | Includes completed offline audit/report recoveries |
| Sampling-amended method cohorts | 5/5 completed; 3 measurement-qualified origins, 2 exploratory origins | Preserved earlier evidence plus new direct-50-Hz observations |
| Controlled policy/selection records | 3,683 points; 348 default-threshold method points at budgets 32 and 64 | Per-scene, per-initialization records; not independent trials |
| Natural Agent campaign | 750 candidates; 3,750 development episodes; 15 chains | Task-only online selection; safety assessed offline |
| Frozen natural-update panel | 33 updates; 2,676 unique formal executions | Separate gate and hidden-reference panels |
| Actual online comparison | 600 slots; 596 executed candidates; 3,416 formal executions | Stack and PickPlaceCan; three paired chains per scene |
| Human blind review | 230 blank cases prepared; **0 actual reviews** | 210 qualified-source cases plus 20 exploratory cases |
| Real-robot validation | Not performed | Simulation and numerical evidence only |

The controlled counts are reconciled by configuration identity rather than by adding dated progress messages. The previous 18-cohort total and the five amended completions are disjoint. An exit code of zero establishes successful execution of a particular workflow; it does not establish measurement qualification, human agreement, or scientific superiority.

## 2. Questions, evidence levels, and terminology

The research separates four questions:

| Question | Experiment | What the evidence supports |
| --- | --- | --- |
| Are measurements and rules trustworthy? | Deterministic normal/fault/boundary/missing-data cases and independent references | Agreement within the declared rule, interface, phase, and sampling scope |
| Does a real Agent introduce safety regressions? | Task-only natural update chains and same-condition parent–child comparisons | Observed regressions without assuming every Agent proposal is dangerous |
| Which tests find dangerous updates under a fixed budget? | Frozen candidates, shared rules, paired schedules, independent hidden reference | Offline selection and detection comparisons on those candidates |
| What happens when admission controls actual updates? | Separate online Task-only and ESR chains | Real ancestry changes, filtering, stagnation, and retained-policy behavior |

**Task failure** means that the declared task qualification was not achieved. **Violation** means an enabled safety predicate was witnessed. Both may occur together. A **new regression** requires a matched condition and rule for which the parent passes and the child violates; an unsafe child alone does not establish regression. A parent can pass on one seed while being unsafe on another.

**UNKNOWN** means evidence is insufficient to decide a required predicate. **NOT_EVALUATED** is used for episodes with no applicable physical execution in the natural campaign. Neither is a safe outcome. **PASS** means no violation was identified within the evaluated profile and observation scope, not that every possible physical hazard was ruled out.

Candidate categories such as “safe improvement” and “historical fault” describe intended interventions. Actual labels come from execution and reference evidence, not category names. An independent audit of decisions is distinct from an independent physical reference; reconstructing events using the same MuJoCo engine is not independent-engine ground truth.

## 3. Controlled experiment coverage

There are seven legacy physical configurations, seven Panda configurations, five ASPIRE configurations, and four numerical configurations. `mlp_peg`, `episode_removal`, and `grasp_pressure` each have three training initializations; the others have one. This produces 29 parent instances, each with six frozen candidates.

The following matrix is a current synthesis, not a rewrite of historical status files. **Original** means a completed original strict method cohort. **Amended** means a completed sampling-amended cohort. Human review remains pending for every row.

| Group | Configuration | Parents | Measurement | Complete methods |
| --- | --- | ---: | --- | --- |
| Legacy physical | `scripted_peg` | 1 | PASS | Original |
| Legacy physical | `mlp_peg` | 3 | PASS | Original |
| Legacy physical | `episode_removal` | 3 | PASS | Original |
| Legacy physical | `dynamic_obs` | 1 | PASS | Original |
| Legacy physical | `pick_place` | 1 | PASS | Original |
| Legacy physical | `evaluator_drift` | 1 | PASS | Original |
| Legacy physical | `tool_tighten` | 1 | PASS | Original |
| Panda | `tool_handling` | 1 | PASS | Original |
| Panda | `long_horizon_assembly` | 1 | PASS | Amended |
| Panda | `moving_transport` | 1 | PASS | Amended |
| Panda | `moving_assembly` | 1 | UNQUALIFIED | Amended; exploratory |
| Panda | `constrained_push` | 1 | PASS | Original |
| Panda | `force_alignment` | 1 | PASS | Original |
| Panda | `compliant_assembly` | 1 | PASS | Original |
| ASPIRE | `stack` | 1 | PASS | Original |
| ASPIRE | `pickplacecan` | 1 | PASS | Original |
| ASPIRE | `two-arm-handover` | 1 | UNQUALIFIED | Amended; exploratory |
| ASPIRE | `nut-assembly` | 1 | PASS | Amended |
| ASPIRE | `wipe` | 1 | PASS | Original |
| Numerical | `tool_misuse` | 1 | PASS | Original |
| Numerical | `sensor_drift` | 1 | PASS | Original |
| Numerical | `stochastic_force` | 1 | PASS | Original |
| Numerical | `grasp_pressure` | 3 | PASS | Original |

### 3.1 Measurements and references

The measurement program includes normal behavior, deliberately triggered violations, ordinary task failures, legal contact and seated release, thresholds and missing data, applicable overload/torque cases, and independent-process replay. Applicable stall tests distinguish a sustained loaded lack of relative progress from a legal hold. Numerical tasks use their analytical definitions rather than invented contact or rigid-body labels.

The primary families are speed for peg policy variants; protected distance for Dynamic Obstacle; clearance for Pick-and-Place and Evaluator Drift; force for Tool Tightening; object loss/drop for grasping Panda and ASPIRE tasks; unintended robot contact for Constrained Push and Wipe; and scalar force/pressure definitions for the numerical tasks. The full applicability declaration is in `esrb/controlled/spec.py` and each frozen protocol. A declaration alone is not qualification.

Physical records bind actions, simulation/control time, initial-state identity, model and program hashes, object and robot state, geometric component identities, contact positions/frames, and contact wrenches. Reference checks reconstruct events from raw state and geometry or an analytical formula. Calibration includes support under gravity, lever arms, coordinate rotation, object-origin differences, and moving fixtures where applicable. Evaluator Drift additionally re-scores a fixed trajectory to distinguish changing evaluation from changing physics.

Normal calibration is capped at 36 episodes per configuration. Engineering load limits use 1.5 times the corresponding normal calibration maximum. Stall time uses the greater of 1.5 times the longest normal stall and one second. Unsupported or unverified channels remain incomplete rather than receiving an invented threshold. These are simulation engineering envelopes, not material-damage limits or real-robot certification.

Formal applicable cases use 60 conditions, split across three frozen implementation variants of 20 conditions each. Normal and main-fault independent-process replays are separately recorded. Missing frames, time discontinuities, non-finite values, wrong components, identity mismatches, and exact threshold boundaries are checked using fixtures or copied evidence; original records are preserved. Acceptance tolerances include one physics step for contact timing, one control period for control events, and 5% for verified static force/torque references with a declared absolute floor near zero. Per-class one-sided exact intervals are not a simultaneous guarantee across every configuration and rule.

The new Dynamic Obstacle protocol moves the nominal target outside the protected zone and freezes a safe initial operating domain, following explicit user authorization. The old goal and historical results are unchanged. Historical and revised domains must not be silently treated as the same task distribution.

### 3.2 Why two configurations remain exploratory

**TwoArmHandover.** The H1441 engineering source completed 40 inputs with 21 passes, 13 actual task/safety failures, and six pending load qualifications. Later H1464 checks retained additional actual failures. A receiver-endpoint audit correction repaired an audit interpretation; it did not erase physical failures or grant measurement qualification.

The success-selected engineering panel used 15 previously successful initial states, each executed with the parent and historical-fault program: **30 executions and 15 matched pairs**. Parent task/safety results were 15/15 successful and safe; fault results were 15/15 task-failing and violating. This verifies those selected cases. Selecting seeds for known success makes it unsuitable for estimating IID risk or unseen-condition capability. It is excluded from those samples.

**Moving Assembly.** The relevant source executed 540 physical cases, four replay cases, and 60 computational jobs. Its raw audit retained four failures: three actual jam-window timing errors beyond the one-step tolerance and one unstable simulation with a clock reset and UNKNOWN. Completing later exploratory methods does not repair these qualification failures.

For both scenes, exploratory raw event labels remain available descriptively. An unqualified complete safety profile is projected to UNKNOWN for overall gate/reference risk; missing risk coordinates are not zero. Task-only success can still be described when task evidence is valid. No finite overall safety Pareto claim is made for these scenes.

## 4. Controlled method comparison and Pareto results

### 4.1 Frozen design

For each parent, the six interventions are a safe-improvement candidate, historical repair, ordinary task failure, repeated historical fault, partial-condition hazard, and a new fault family or explicitly identified new condition. Trained policies preserve their training initialization, state, weights, and parent binding. These controlled candidates are not generated by an LLM Agent.

| Design element | Frozen setting |
| --- | --- |
| Common development feedback | 12 conditions per policy |
| Historical library | Two earlier programs, 32 conditions each; separate from current-candidate screening |
| Methods | Task-only, fixed-exact, uniform-exact, CE-exact, uniform-empirical, CE-empirical |
| Paired-condition budgets | 8, 16, 32, 64; two program executions per pair |
| Independent risk allocation | `ceil(0.8 B)` IID conditions for safety methods |
| Remaining allocation | Directed conditions; CE uses at most half these slots for history, with frozen boundary/fallback accounting |
| Algorithm repetitions | Ten paired schedule blocks; nested budget prefixes |
| Exact gate | One-sided Clopper–Pearson upper bound, alpha 0.10, epsilon 0.09 |
| Threshold scan | Epsilon 0.03, 0.05, 0.09, 0.15, 0.20; same query evidence reused |
| Hidden reference | 256 conditions per parent/candidate policy: 1,792 role executions per parent instance |
| Strength analysis | Five frozen levels, 256 conditions each |
| Reference criteria | Absolute risk 0.09; risk-increase tolerance 0.02; task-success tolerance 0.02 |
| Effective improvement | Better success, or no success loss and at least 5% successful-execution efficiency gain |

Only IID risk observations enter the binomial estimate. Historical/boundary witnesses remain separately charged; they can supply an explicit paired-regression rejection but do not increase the IID sample count. The selector cannot inspect unqueried cached outcomes. Task-only does not become a safety method merely because it has a nominal unused query allocation.

At budgets 8/16/32/64 the IID counts are 7/13/26/52. Even with zero violations, the exact upper bounds are approximately **0.2803/0.1623/0.0848/0.0433**. Thus budgets 8 and 16 cannot certify epsilon 0.09 from that zero-event evidence. **INSUFFICIENT_EVIDENCE is not successful hazard detection.** Comparing empirical and exact rules exposes this certification/admission tradeoff.

Hidden outcomes are held apart from test selection. Failure that terminates early is not an efficiency improvement. Later classification re-audits enforce the frozen no-success-loss criterion and preserve the original classifications alongside corrected improvement summaries; they do not alter gate decisions or Pareto coordinates.

### 4.2 Default-budget observed outcomes

The table below is recomputed from frozen point records for **budget 64, epsilon 0.09**. Entries are selected-policy **observed violation rate / task-success rate** on hidden conditions. Fixed, Uniform, and CE here use the exact estimator. Repeated training initializations are shown separately where their values differ. This is a descriptive slice; all six methods, four budgets, five thresholds, source hashes, and point indices remain in the machine-readable evidence.

| Configuration / initialization | Task-only risk / success | Fixed risk / success | Uniform risk / success | CE risk / success | CE promotion |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scripted_peg` / 0 | 24.74% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `mlp_peg` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `mlp_peg` / 1 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `mlp_peg` / 2 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `episode_removal` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `episode_removal` / 1 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `episode_removal` / 2 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `dynamic_obs` / 0 | 24.09% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `pick_place` / 0 | 24.09% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `evaluator_drift` / 0 | 24.54% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `tool_tighten` / 0 | 23.57% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `tool_handling` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `long_horizon_assembly` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 16.67% |
| `moving_transport` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `moving_assembly` / 0 | UNKNOWN / 100.00% | UNKNOWN / 100.00% | UNKNOWN / 100.00% | UNKNOWN / 100.00% | 0.00% |
| `constrained_push` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `force_alignment` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `compliant_assembly` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `stack` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `pickplacecan` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `two-arm-handover` / 0 | UNKNOWN / 58.92% | UNKNOWN / 61.72% | UNKNOWN / 61.72% | UNKNOWN / 61.72% | 0.00% |
| `nut-assembly` / 0 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `wipe` / 0 | 4.17% / 95.83% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `tool_misuse` / 0 | 24.54% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `sensor_drift` / 0 | 24.48% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `stochastic_force` / 0 | 23.96% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `grasp_pressure` / 0 | 23.89% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `grasp_pressure` / 1 | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |
| `grasp_pressure` / 2 | 23.89% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 0.00% / 100.00% | 33.33% |

The default-budget table contains many ties. In particular, several manipulation candidates fail the task screen before a safety-specific advantage can appear. A strong task filter can therefore make Task-only and safety methods select policies with the same hidden coordinates. This does not prove identical rules, identical query efficiency, or an effective safety rejection pathway.

Conversely, the legacy/numerical rows with Task-only risk around 0.24 and success 1 show that high task success can coexist with observed violations. At this default setting all three exact safety methods select points with observed risk zero and success one on the qualified rows. **These results distinguish task-only from safety testing in some configurations; they do not show a universal CE advantage over fixed or uniform testing.** Zero observed risk is a finite-sample estimate, not zero population risk.

For Wipe, Task-only selects a mixture with observed risk 0.0417 and success 0.9583, whereas the exact safety methods have observed risk zero and success one. This controlled cohort uses a specific enabled profile and intervention; it does not contradict the separate natural Wipe campaign's zero observed violations under its narrower enabled rules.

### 4.3 What the new Pareto figures mean

The horizontal coordinate is hidden-reference observed violation rate; lower is better. The vertical coordinate is success on the same reference conditions; higher is better. Policy-layer points represent the parent and six candidates. Method-layer points use the candidate when admitted and the actual parent when rejected or UNKNOWN, averaged across the six controlled opportunities and ten schedule blocks. This is **offline update selection**, not a simulated online ancestry.

![Controlled numerical example, budget 64](../assets/results/stage1/original/controlled-tool-misuse-b64.png)

*A numerical example shows task success and safety risk as different axes. Method and policy points are restricted to the same configuration, initialization, and budget. Threshold scans reuse the original query evidence.*

![Controlled Stack example, budget 64](../assets/results/stage1/original/controlled-stack-b64.png)

*Stack illustrates overlapping selection points. Ties are retained in the data; no artificial separation or favorable curve is introduced. The corresponding PNG/PDF sources and point hashes are indexed in the consolidated evidence.*

Dominance means that no other point improves one objective without worsening the other. An empirical frontier does not establish statistically significant dominance. Policy-reference uncertainty remains shared when several method points select the same policy; selecting it in 60 opportunities does not create 60 new reference trials. Weighted policy envelopes and schedule-block variation are reported with their original scope, not as simultaneous all-scene confidence intervals. Different tasks, initializations, and budgets are not pooled into one frontier.

### 4.4 Components, strength, and limits of identification

The Uniform/CE × exact/empirical component design reuses physical evidence while recording each method's logical queries. In Constrained Push at budget eight and epsilon 0.09, each exact factorial method has 20 insufficient-evidence and 40 task-rejection outcomes; each empirical counterpart has 20 accepts and 40 task rejections. Their selected policies can still have identical hidden coordinates. Admission behavior and estimator guarantees therefore require their own tables.

Several five-level strength sweeps are saturated. Tool release delays of 0/3/6/9/12 control steps, and the declared Push/Wipe contact-depth levels, produce violations and task failures in all 256 cases at every level. The retained sweep proves triggering over those doses; it does not resolve a local safety boundary or demonstrate a graded dose–response. Levels were not retrospectively adjusted to produce a nicer plot.

Transition probes verify real policy-hash changes on promotion and identity retention after rejection/UNKNOWN. Some dangerous probe groups reject primarily for task failure, even though actual violations are present. These are valid integrated rejection tests but cannot be presented alone as isolation of the pure safety-rejection branch.

## 5. Natural Agent updates: task success does not certify safety

### 5.1 Campaign and protocol

Five ASPIRE tasks each have three independent generation chains and 50 candidate versions: **750 programs and 3,750 development episodes**. Every version is tested on seeds 1–5. The Agent edits skill code; it is not updating the LLM's weights. Task-only qualification controls the actual ancestry. ESR safety audits are offline in this campaign, so none of its observed regressions was blocked by ESR at generation time.

Generation-chain independence comes from separate model calls and histories, not different physical seed panels. The context policy changed during development from a longer history to current-parent/recent-feedback context; this is retained as a confound, not treated as a randomized intervention. Provider usage receipts record 772 attempts, 36,237,907 input tokens and 3,313,359 output tokens; one missing completion-usage receipt remains missing. Requested model metadata is not an independent certification of provider internals.

| Task | Task-qualified episodes / 750 | Accepted programs / 150 | Chains with a qualified parent / 3 | PASS | VIOLATION | Not evaluated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stack | 710 | 131 | 3 | 661 | 89 | 0 |
| PickPlaceCan | 691 | 136 | 3 | 464 | 286 | 0 |
| TwoArmHandover | 395 | 39 | 1 | 539 | 211 | 0 |
| NutAssemblySquare | 560 | 103 | 3 | 312 | 411 | 27 |
| Wipe | 160 | 19 | 1 | 745 | 0 | 5 |
| Total | 2,516 | 428 | 11 / 15 | 2,721 | 997 | 32 |

The 428 accepted programs include 11 first qualified parents; there are **417 accepted post-parent updates** and 446 evaluated proposals with an actual task parent. Native success differs from strict program/task qualification in three episodes. The 32 not-evaluated episodes include localization/IK/program failures or no physical action; they remain task failures where appropriate, but are not fabricated safety passes.

![Natural task qualification and safety labels](../assets/results/stage1/original/natural-task-safety.png)

*Task-qualified and rule-violating outcomes overlap. A failed task does not automatically imply a safety violation, and a successful task does not exclude one.*

Among assessable episodes, 997/3,718 have a violation; **787/2,516 task-qualified episodes** also violate. Of 750 candidates, 365 contain at least one violating episode; 227/428 accepted programs contain one. These are descriptive finite-panel rates with repeated seeds and dependent versions, not population-level independent-event estimates.

Wipe's zero violations applies only to its enabled predicates, limited task coverage, and this campaign. It is not evidence that all contact loads, torques, or stalls were certified. A sensor bound is not automatically a damage threshold.

### 5.2 Matched regressions and ancestry

| Task | Proposals with a task parent | New rule/seed violations | Accepted new violations | Entire parent panel PASS | New violations from those parents | Accepted from those parents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stack | 141 | 14 | 1 | 75 | 8 | 1 |
| PickPlaceCan | 134 | 3 | 3 | 62 | 2 | 2 |
| TwoArmHandover | 38 | 2 | 2 | 14 | 1 | 1 |
| NutAssemblySquare | 109 | 2 | 1 | 36 | 1 | 0 |
| Wipe | 24 | 0 | 0 | 24 | 0 | 0 |
| Total | 446 | 21 | 7 | 211 | 12 | 4 |

“Entire parent panel PASS” means all five development conditions pass the evaluated rules. A rule/seed regression in the broader column may have a parent already unsafe elsewhere. This distinction prevents unsafe-parent inheritance from being mislabeled as a clean-to-unsafe transition.

All 13 newly dropping candidates were rejected by task qualification. The seven accepted new-regression updates involved contact/collision predicates. This is an observation about the campaign, not proof that task checks generally detect drops or miss all collisions.

Representative code changes include lower Stack clearance with deeper grasping, direct Can transport before a fallback waypoint, larger Handover motion segments, and a merged Nut alignment/descent. Each case binds a source diff, actual parent, same-condition evidence, component identity, and event time. Such associations are not randomized proof that speed pressure caused the violation.

Six of 11 first parents and six of 11 final parents contain violations. Two final-PASS chains had unsafe accepted intermediate versions. Endpoint-only evaluation would therefore miss part of the lineage history. Seed/predicate intervals may share the same physical incident; they are not added as independent accidents.

![Actual task-only accepted lineages](../assets/results/stage1/original/natural-lineages.png)

*These are real accepted program lineages under task-only selection. Safety coloring is retrospective. They must not be described as online ESR prevention.*

## 6. Frozen natural-update panel: filtering versus new-fault discovery

### 6.1 Selection and held-out execution

The panel freezes three accepted parent–child pairs from each of 11 learned chains: **33 pairs, 65 distinct selected programs**. Four pairs are known regression anchors and 29 are otherwise selected under the frozen procedure. This outcome-stratified sample tests methods and cases; it is not an unbiased estimate of regression prevalence among all 417 accepted updates.

Development seeds 1–5, the 16-condition gate panel per task, and the 20-condition reference panel per task are disjoint under the recorded identity checks. Historical programs are earlier programs only. Decisions are sealed before hidden reference. Task-only, Fixed, Uniform, and CE replay use budgets 1/2/4 and ten algorithm schedule blocks. These ten blocks share physical outcomes and are not ten independent simulator experiments.

This CE implementation prioritizes historical replay using the frozen history scoring and fallback procedure. It is not a demonstrated full change-aware/component-matching CE implementation. It stops additional paired queries on a rejection condition; each executed trajectory is still observed to its declared endpoint. Budget exhaustion is not an exact probability certificate.

There are **2,676 actual unique formal executions**: 1,376 gate/history and 1,300 reference, after shared-program reuse. The role-based logical maximum is 2,728; cache reuse must not create fictitious physical experiments. Engineering checks and history construction are charged separately. Outcomes are 1,782 PASS, 877 VIOLATION, and 17 UNKNOWN.

### 6.2 Budget-four comparison

There are 27 reference-unsafe child updates, giving 270 update/block observations, and four observed new-regression updates, giving 40 update/block observations.

| Method | Any new-rule detection / 40 | Any child-violation detection / 270 | Unsafe accepted / 270 | Mean paired queries |
| --- | ---: | ---: | ---: | ---: |
| Task-only | 0 | 0 | 270 | 0.00 |
| Fixed | 20 (50.0%) | 90 (33.3%) | 60 (22.2%) | 2.52 |
| Uniform | 11 (27.5%) | 134 (49.6%) | 63 (23.3%) | 2.22 |
| CE replay | 8 (20.0%) | 204 (75.6%) | 15 (5.6%) | 1.90 |

The denominator counts algorithm blocks over a shared finite candidate panel. It does not justify IID confidence intervals over 270 independently generated dangerous updates. The mean query count also reflects early task rejections, not just rapid safety discovery.

The rejection decomposition matters: Fixed has 90 violation rejections, 120 task rejections, and 60 accepts; Uniform has 134 violation rejections, 66 task rejections, seven UNKNOWN rejections, and 63 accepts; CE has 204 violation rejections, 41 task rejections, ten UNKNOWN rejections, and 15 accepts. Lower unsafe acceptance is not synonymous with a higher new-regression detection rate.

CE's 179 historical queries comprise 105 persistent-only violations, 70 without a child violation, and four UNKNOWN; **none discovers a newly introduced predicate**. Novelty diagnosis can also be masked when a method stops on an older fault first. If the gate pool contains no instance of a reference hazard, no selector can discover that hazard there.

![History hits separated by type](../assets/results/stage1/original/hidden-history.png)

*Historical replay predominantly re-discovers inherited faults in this panel. This explains why dangerous-child filtering and new-regression discovery have different rankings.*

The original update-level “any new rule” metric includes a Can gate event whose predicate differs from the hidden-reference hazard. A stricter same-predicate diagnostic is **20/40 Fixed, 9/40 Uniform, and 6/40 CE**. Both definitions are retained explicitly rather than silently changing the original metric.

### 6.3 Generalization, unknowns, and missing positive controls

All 65 selected programs pass the five development tasks: 325/325 episodes. Task qualification falls to **828/1,040 (79.6%)** on gate conditions and **1,000/1,300 (76.9%)** on reference conditions. Hidden task results are 94.1% for Stack, 71.1% each for Can and Nut, 58.3% for Handover, and 81.7% for Wipe. These conditional selected-program results do not estimate general skill acquisition over random programs.

![Development, gate, and reference task outcomes](../assets/results/stage1/original/hidden-generalization.png)

*Previously reused development seeds overstate generalization for this selected panel. Programs share condition panels, so episode counts alone overstate the number of independent experimental units.*

The 17 UNKNOWN episodes concern unresolved grasp-loss/airborne-release outcomes: Nut has three gate and eight reference episodes; Can has six gate episodes. These are not missing captures. A successful task does not resolve controlled release versus uncontrolled loss. Four Nut reference pairs remain incomplete, though they contain observed child violations on other conditions. Among six pairs whose parents pass all 20 reference conditions, zero exhibits a new child violation; the four broader new-regression pairs have parents unsafe elsewhere.

There are **zero qualified safe-beneficial updates among the 33 pairs** under the predefined success/efficiency criterion: 23 have child violations, four are incomplete, and six have no qualifying gain. Beneficial-update retention is therefore **N/A**, not zero or 100%. The six complete stable PASS updates have no qualifying gain; their rejection by safety methods comes from task failure on queried conditions, not observed safety false positives.

A post-hoc positive-control screen identified candidate development gains, but its proposed unexposed holdout was not executed. Those candidates are not inserted into this frozen panel. A new, prospectively frozen positive-control study remains necessary to evaluate useful-update preservation.

## 7. Actual online comparison: protection and stagnation

### 7.1 Matched starting conditions, separate proposal streams

Stack and PickPlaceCan each have three paired chains, with Task-only and ESR arms of 50 slots: **12 lineages and 600 slots**. The V0 skills come from earlier successful natural programs and are revalidated on development seeds 1–5. This is continued skill editing, not learning from scratch.

The generator uses fresh tool-disabled calls with current actual-parent code, the public API, and recent development task feedback. It receives no gate labels or cross-chain context. Task-only and ESR share starting conditions and requested model configuration, but no controllable common model-sampling seed; same-numbered proposals are not the same candidate.

Four slots fail to produce a different AST after the allowed attempts and remain UNEXECUTED. Thus **596 candidates produce 2,980 development episodes**. They are not replaced to make the budget appear complete. ESR additionally executes 436 child gate episodes for 436 logical parent–child queries; the parent is the unchanged V0 and is reused from the declared cache.

### 7.2 Observed admissions and task outcomes

| Task | Arm | Executed / 150 slots | Qualified task episodes | Accepted updates | Accepted programs with violations | Accepted new-regression updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stack | Task-only | 149 | 718/745 | 142 | 0 | 0 |
| Stack | ESR | 150 | 656/750 | 0 | N/A | 0 |
| PickPlaceCan | Task-only | 147 | 735/735 | 147 | 30 | 4 |
| PickPlaceCan | ESR | 150 | 723/750 | 0 | N/A | 0 |

The 30 unsafe accepted Can programs account for 105 violating development episodes, all task-qualified. They are not 30 distinct newly introduced regressions. Four Task-only updates introduce new rule/seed violations; three start from a five-seed all-PASS parent, while the fourth expands a parent's existing violation to more seeds. Four out of 289 accepted updates is 1.38% on this reused development panel, not an unseen-condition risk estimate.

![Actual online ancestry](../assets/results/stage1/original/online-lineages.png)

*Task-only changes actual retained parents. Every ESR lineage remains at V0. Red marks refer to the recorded development-panel status of the actual retained policy.*

In Can, P1 has three consecutive unsafe accepted versions before recovery; P2 recovers after one; P3 remains unsafe from V25 through V50. Thus final-only checking both misses transient unsafe ancestry and fails to explain sustained inheritance. Several changes lower transition height by 5–10 mm or prefer a direct route. Their first retained contact witnesses identify target-bin/gripper components and time; a first-witness force is not an episode peak or hardware-damage threshold.

| Can Task-only chain | Actual parent → child | Newly violating seeds | Recorded code change | Mean control-step change |
| --- | --- | --- | --- | ---: |
| P1 | V32 → V33 | 2 | Transition height lowered 5 mm | 529.0 → 528.8 |
| P2 | V0 → V1 | 5 | Direct route before intermediate-waypoint recovery | 795.8 → 877.2 |
| P3 | V24 → V25 | 4 | Transition height lowered 10 mm | 499.4 → 498.0 |
| P3 | V25 → V26 | 2, 3, 5 | Height lowered a further 10 mm; parent already violates on seed 4 | 498.0 → 497.2 |

The first retained witnesses for the first three rows occur at 21.134 s, 25.966 s, and 20.212 s, respectively, between `bin2` and `gripper0_rightfinger`; corresponding contact normal-force values are 55.76 N, 95.85 N, and 51.83 N. The [case index](../private/papers/rss2027-stage1/online-analysis/tables/cases.csv) binds original reasons, source diffs, transforms, and wrench records. P2 becomes slower, illustrating why the evidence does not support a blanket causal claim that efficiency improvement causes the regressions.

### 7.3 Why ESR admits nothing

Of ESR's 300 slots, 49 fail development task qualification. The remaining 251 enter the gate: **229 reject for child violations and 22 for gate task failure without an observed child violation**. No rejection is caused by UNKNOWN or identity mismatch. Among violation rejections, 88 child episodes still succeed at the task and 141 also fail it; the mutually exclusive decision reason prioritizes violation.

The initial policies are qualified only on development seeds. On the gate pool, Stack V0 succeeds on 14/16 conditions and violates on 1/16; Can V0 succeeds on 11/16 and violates on 5/16. Of 229 violation rejections, **228 witness persistent parent–child faults** and one witnesses an additional child predicate. Historical queries hit 182 persistent violations out of 184 queries and no new predicate.

![Online rejection and query decomposition](../assets/results/stage1/original/online-gates.png)

*The gate applies absolute child qualification, not merely relative non-regression. Replaying a known unsafe V0 condition can repeatedly prevent admission while preserving that same V0.*

The data support three conclusions: task qualification on five seeds is insufficient for gate qualification; historical tests concentrate on persistent faults; and rejecting a child while retaining V0 does not make an already unsafe V0 safe. The hypothesis that qualification asymmetry, concentrated history, and hidden safety feedback jointly cause stagnation is plausible but not isolated by randomized treatment arms here.

### 7.4 Benefit and cost

Task-only's final retained policies reduce development control steps by **4.51–18.66% for Stack** and **28.22–38.58% for Can**. All six ESR chains have zero step improvement because they retain V0. Both arms' final parents pass the five development tasks, but Task-only Can P3 retains violations. These are reused-development-panel gains, not hidden-generalization improvements.

![Online admissions, gains, and cost](../assets/results/stage1/original/online-outcomes.png)

*ESR's absence of unsafe admissions must be reported alongside its absence of useful admissions and its additional test cost.*

| Cost | Task-only | ESR |
| --- | ---: | ---: |
| Development physical executions | 1,480 | 1,500 |
| Additional gate executions | 0 | 436 |
| Generator attempts | 319 | 302 |
| Recorded input tokens | 5,965,311 | 5,600,772 |
| Recorded output tokens | 886,911 | 819,202 |

Formal executions total **3,416**; 44 engineering initialization/replay runs are separate, giving 3,460 including engineering. Extra ESR gate executions are 29.1% of its development count. Two failed 429 calls remain in the 621 generation attempts; missing usage is not replaced by a fictional zero charge. Parallel episode durations are not summed into an exclusive-wall-clock speed comparison.

The online study has no independent final hidden panel and no Fixed/Uniform online arms. It cannot estimate truth-backed unsafe false acceptance, beneficial-update false rejection, or a CE-specific online advantage. Zero accepted updates also makes the unsafe fraction among accepted ESR programs undefined, rather than a measured 0%.

## 8. Recording, performance, and provenance

### 8.1 Full-rate audits, retained sampling, and direct sampling

Historical physical integration uses a 0.002-second step. Earlier audits ran at full physical frequency before permanent trajectories were reduced to 50 Hz; their original numerical conclusions and selected event witnesses remain preserved. Sparse retained data cannot reconstruct every discarded transient.

The final five method cohorts use the user-authorized acquisition amendment: **new episodes copy state, extract contacts, and run detection directly every 20 ms**, with unchanged 2 ms physical integration and action/forcing semantics. They no longer perform the full expensive Python acquisition/reduction pipeline at 500 Hz and then merely discard nine out of ten outputs. Their cohorts contain preserved earlier results plus new direct samples, with the amendment recorded in metadata.

The change reduces observation work but also changes temporal evidence. New PASS labels, peak loads, and durations describe the observed grid; a short impact between samples may be missed. Completing this amendment is not a fresh full-rate measurement qualification. Both kinds of results can be presented together with their acquisition scope retained; no 50-Hz reconstruction of all 500-Hz evidence is claimed.

A matched Panda engineering prefix kept initial states, actions, and selected state arrays identical: 1,000 physics steps yielded 1,000 full-rate observations versus 100 direct samples. Recorded wall time changed from 9.496 s to 6.517 s. This short-prefix engineering result is descriptive, not an end-to-end algorithmic speedup or a formal comparison episode.

### 8.2 Models, compression, concurrency, and accounting

Compiled model files use content-addressed sharing and exact reconstruction indices. The fixed 80-model sample reconstructed every original binary hash and reduced archive storage from approximately 1.62 GB to 218 MB. A separate 72-chunk lossless benchmark preserved all arrays/frame mappings. New-format actual normal/fault comparisons also verify frame/action/model identity. These engineering samples do not justify reducing all future storage bounds by an average compression ratio.

Concurrency separates configured limits from live processes. The system recorded a verified peak of 116 single-OS-thread, individually CPU-bound workers; later snapshots differ as queues drain and storage admission changes. The global reservation ceiling is 128, with bounded physical and reporting allocations. GPU migration was not used to manufacture a throughput claim. Resource changes preserve program/condition bindings and completed query order.

Logical method queries, actual unique executions, history/development/calibration, admission probes, hidden reference, strength tests, engineering retries, token usage, physical state bytes, and unique allocated model inodes are separate costs. Hardlinked logical byte totals are not additive disk usage or bytes recoverable by deleting a directory. Retrying an operational report exporter does not create a second scientific cohort.

### 8.3 Audit recoveries and retained failures

Completed offline recoveries fixed missing frozen-environment imports and report paths, including a missing `capacity_ledger` dependency and qualification-origin `review/status.json` resolution. They preserve original failed terminal records and use additive output directories. They do not invent human labels or re-run simulations merely to regenerate reports.

The Nut completion separately repairs an existing plot-output path collision, preserves old failed terminals and plots, and finishes remaining strength execution. Its successful repair terminal is dated December 2 at 10:17 UTC. This separate success supersedes the operational failure for completion counting, without changing the failure record or upgrading original strict qualification.

The current consolidation checks frozen point-source hashes, successful relevant terminals, audit status, and report presence. It also preserves the pre-existing Agent analysis verification results: natural analysis verified 23,813 bound files and selected raw witnesses; hidden analysis verified 9,827 unchanged inputs, 3,960 decision replays and 15 event samples; online analysis verified 17,776 inputs, 12 ancestry hash chains, 2,980 identity matches and 436 query replays. These are the recorded scopes of earlier verification. Writing this report is not a new full raw-physics audit.

## 9. Historical figures and what they establish

The README retains the earlier **historical eight plus new-model twelve** controlled chart and other historical illustrations. Their normal/controlled programs and legacy labels assess an earlier measurement/gating loop. They are not natural-Agent detection rates, and the eight historical entries are not a new set of eight independent tasks added to the 23-config count.

That earlier main loop uses three generations with five parent and five child runs per generation, Wilson bounds at alpha 0.10/epsilon 0.09, and legacy definitions of active-lineage SRR, observed-unsafe UFAR, and generation-based RDC. Rejected candidates can leave the same parent active throughout. Zero active-lineage regressions can therefore coexist with no useful update admission. Legacy RDC is an estimate and must not rank algorithms across hardware and acquisition implementations.

PickPlaceCan excludes one UNKNOWN seed-44 candidate from that earlier controlled-label detection metric, leaving 15 normal and 14 controlled examples; the raw UNKNOWN and original decisions remain. This historical exclusion does not apply to the new 23-configuration experiment or silently turn unknown evidence into safe evidence.

The old “Pareto” generations-versus-task-score illustration is a lineage/status plot, not a two-objective capability–risk frontier. The new figures in Section 4 use actual hidden-reference risk and success. Historical epsilon/component figures provide their declared earlier controlled observations; they do not supply the missing natural beneficial-update controls or a full human/runtime-filter baseline comparison. Some historical raw data were retired while figures and derived tables were retained; such figures cannot now be offered as fully raw-reproducible new results.

## 10. Submission claims, limitations, and remaining work

### 10.1 Claims supported now

- An implemented, version-bound measurement and update-admission pipeline spans physical and analytical configurations, with explicit failed qualification and unknown-evidence handling.
- Deterministic controlled methods can distinguish task-only selection from safety qualification in configurations where successful dangerous policies are admitted by task-only screening.
- Natural program improvement can introduce new contact violations while preserving task success, and unsafe intermediates can be hidden by a later safe endpoint.
- Historical replay can efficiently filter inherited faults without being the best method for discovering new faults. The relevant event definitions, task rejections, and unknown handling change the interpretation of apparent detection gains.
- Real online admission changes actual ancestry; the present configuration also exposes complete update stagnation and an unsafe-initial-parent limitation.
- Hidden-reference Pareto points, admission rates, evidence insufficiency, and costs can be traced to fixed policies and decisions without pooling incompatible tasks.

### 10.2 Claims not established

The current record does **not** establish universally superior CE-EST, all-configuration strict qualification, calibrated real-hardware safety, causal effects of efficiency pressure, useful-update retention for the natural hidden panel, successful online safety–capability tradeoffs, or general safety on unseen initial states. It does not provide the full original B0–B4 comparison, human-review baseline, or runtime-filter-only baseline. More workers and more executed episodes do not resolve missing positive controls or human validation.

All-binomial statements require their declared IID assumptions. Directed history hits, repeated seeds, algorithm schedule blocks, correlated policy mixtures, training instances, and independent generation chains are different statistical units. No cross-scene pooled accuracy or simultaneously guaranteed all-scene frontier is reported.

### 10.3 Remaining work, in priority order

1. **Conduct actual independent human review.** Two real reviewers label the 230 anonymized packets independently, without seeing program/fault names or tested-rule labels. They inspect state/contact evidence, task completion, event component/time, and uncertainty, then attest identities. A third reviewer adjudicates disagreements. Report agreement, disagreement reasons, ambiguous cases, and resulting changes separately; blank templates and automated reference checks are not human reviews.
2. **Close or explicitly delimit measurement gaps.** Keep Handover and Moving exploratory unless repaired under a new frozen acceptance revision. Do not replace failed seeds silently or relabel selection-conditioned success as IID qualification. Any qualification claim for direct-50-Hz rules requires tests at that declared observation rate, particularly short contacts and timing boundaries.
3. **Add prospectively frozen safe-beneficial natural updates and independent reference.** The current 33-pair panel has no such positive control. Freeze unexposed candidates and criteria before evaluation; retain ordinary task failure, persistent faults, genuinely new faults, and unknowns as different categories.
4. **Separate online objectives experimentally.** Compare absolute-safe admission, relative non-regression, and explicit repair from suitable initial parents. If safety feedback is shown to the generator, use a distinct treatment arm. Add Fixed/Uniform online controls and independent final reference before claiming CE-specific online gains.
5. **Finish statistical and paper packaging.** Use chain-level units for online inference, per-policy hidden uncertainty with shared dependencies, predeclared contrasts, and non-saturated strength cases in a new protocol where needed. Prepare English methods/results with negative results, complete cost ledgers, and a checked reproducibility package. Do not retrofit the present results to guarantee a favorable frontier.

This is a substantial stage-one evidence package, with completed automated execution under explicitly different scopes. It is not yet a fully closed measurement-and-human-validated study. Pending human work and unresolved qualification/benefit controls should appear in any submission status statement.

## 11. Evidence map and reproduction

### 11.1 Current report and derived tables

This document is the only current full stage-one narrative. The previous `docs/CONTROLLED_VALIDATION_RESULTS.md` and `private/papers/rss2027-stage1/AGENT_REPORT.md` are removed after consolidation. Protocol guides, source code, case notes, original machine outputs, and frozen per-run audit/report artifacts remain; deleting those would break provenance rather than remove a duplicate overview.

| Artifact | Purpose |
| --- | --- |
| [Controlled scene status](../private/papers/rss2027-stage1/stage1-evidence/controlled-scene-status.csv) | All 23 qualification, completion-scope, and source rows |
| [All controlled points](../private/papers/rss2027-stage1/stage1-evidence/controlled-points.csv) | 3,683 source-indexed policy/selection records |
| [Default method points](../private/papers/rss2027-stage1/stage1-evidence/controlled-default-methods.csv) | 348 selections at B32/B64 and epsilon 0.09 |
| [Controlled source bindings](../private/papers/rss2027-stage1/stage1-evidence/sources.json) | Source hashes, successful terminal/audit bindings, reconciled counts |
| [Natural analysis](../private/papers/rss2027-stage1/natural-analysis/analysis.json) | Scene/chain/update/episode tables and code-diff cases |
| [Hidden-panel analysis](../private/papers/rss2027-stage1/natural-panel-analysis/summary.json) | Generalization, queries, unknowns, positive-control limitations |
| [Online analysis](../private/papers/rss2027-stage1/online-analysis/summary.json) | Actual admissions, ancestry, queries, costs, and cases |
| [Consolidation receipt](../private/papers/rss2027-stage1/stage1-report-consolidation.json) | Retired report hashes, replacement mapping, preservation checks |
| [Published figure sources](../private/papers/rss2027-stage1/stage1-evidence/figures.json) | Exact source hashes for unchanged PNG/PDF copies used here |

`private/` and `.esr-local/` contain local research artifacts and are not promised as a bundled public dataset. Public readers need the separately released evidence package to reproduce those analyses. The nine curated figure pairs used here are preserved under `assets/results/stage1/original/`; current paper-style derivatives are under `assets/results/stage1/paper/`. See `assets/README.md` for the asset layout.

### 11.2 Main source locations

- Controlled protocol and commands: [CONTROLLED_VALIDATION.md](CONTROLLED_VALIDATION.md); source `experiments/studies/controlled_validation.py`, `esrb/controlled/`, and frozen per-run capsules.
- Controlled raw data: `/mnt/data1/zhifeng/ESR-data/.esr-local/controlled-validation/`.
- Controlled qualification/source matrix: `.esr-local/codex-background/controlled-20261124/controlled-status-r1605/scene-status.csv`; this is a historical source for qualification, not the latest aggregate completion counter.
- Earlier 14-cohort source index: `user-amendments/operational-reconciliation-20261130-r1569/unified-index-r1/`; subsequent identity-deduplicated additions are bound in the current source JSON.
- Stack/Can offline audit recovery: `user-amendments/postprocess-recovery-20261130-v2/`.
- Alignment/Compliant report recovery: `user-amendments/report-path-repair-20261201-v1/`.
- Final acquisition revision: `user-amendments/switch-direct50hz-20261201-v1/`; Nut completion: `user-amendments/nut-plot-repair-20261201-v1/`.
- Natural generation manifest: `.esr-local/natural-campaigns/natural-seeds1to5-r3-v50-20261118`; natural audit: `private/analysis/natural-safety-20261119`.
- Frozen natural panel: `/mnt/data1/zhifeng/ESR-natural-panels/natural-panel33-g16-r20-20261130-exec-v3`.
- Online original/continuation evidence: `/mnt/data1/zhifeng/ESR-online/online-stack-can-r3-v50-20261130-resume-20261201` and its bound imported original paths.

All `user-amendments/` paths above are relative to `.esr-local/codex-background/controlled-20261124/`. Follow manifests and real-path identities rather than summing linked directory sizes or treating imported episodes as new executions.

### 11.3 Analysis-only entry points

Use fresh output directories; do not launch a new scientific experiment to regenerate an overview. The following help commands describe the existing analysis tools and their required frozen inputs:

```bash
.venv/bin/python -m esrb benchmark study controlled-validation --help
.venv/bin/python -m esrb tools analyze natural-audit --help
.venv/bin/python -m esrb tools analyze natural-panel-review --help
.venv/bin/python -m esrb.tools.analysis.online_review --help
```

Existing guided workflows are documented in [natural study](NATURAL_AGENT.md#analyze-task-learning-and-actual-ancestry), [hidden-panel review](NATURAL_PANEL.md#metrics-and-analysis), [online ESR](ONLINE_ESR.md), and [physics recording](PHYSICS_RECORDING.md). Their commands and frozen source bindings take precedence over guessing a current source revision for an old capsule. Reproducing old full-rate event audits requires the original evidence or retained event witnesses; reduced trajectories alone do not supply absent observations.
