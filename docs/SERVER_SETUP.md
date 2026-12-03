# Installation and supported launch workflows

Use `python -m esrb` from a source checkout; editable installation also provides
`esrb`. [The project guide](PROJECT_GUIDE.md) explains architecture/configuration;
[the documentation index](README.md) selects experiment-specific protocols.

## Environments and installation

Linux x86_64 / Python 3.12 deployment:

```bash
bash scripts/setup_esr.sh install
bash scripts/setup_esr.sh smoke
bash scripts/setup_aspire.sh install
bash scripts/setup_aspire.sh smoke

uv pip install --python .venv/bin/python -e '.[sim]'
.venv/bin/python -m esrb --help
```

The project `.venv` runs orchestration, studies and tools. ASPIRE's
`.venv-robosuite` runs native manipulation; `.venv-libero` serves its separate
LIBERO/perception diagnostics. Provider environments stay isolated. The CLI selects
the native interpreter and starts from checkout source; no second ESR installation
inside the simulator environment is needed. Install trained-task dependencies with
`bash scripts/setup_esr.sh ml`.

Constraints are in `configs/deployment/esr-constraints.txt`. Source and editable
usage are supported; standalone wheel deployment is not promised. Package-relative
resources resolve from the checkout, while user-relative outputs resolve from the
calling directory. `ESR_PROJECT_ROOT` can name a checkout containing `pyproject.toml`
and `configs/`. Never commit tokens, environments, weights or local research data.

## Command families

```text
python -m esrb benchmark run
python -m esrb benchmark study <name>
python -m esrb benchmark search
python -m esrb aspire <task> chain <action>
python -m esrb aspire <task> batch <action>
python -m esrb tools <category> <name>
```

Help uses lazy command loading. Natural campaigns and online comparisons have
additional workflow-specific commands in their guides.

| Task ID | ASPIRE suite | Native task |
| --- | --- | --- |
| `stack` | `cube_stack` | Stack |
| `pickplacecan` | `pickup_can` | PickPlaceCan |
| `two-arm-handover` | `two_arm_handover` | TwoArmHandover |
| `nut-assembly` | `nut_assembly` | NutAssemblySquare |
| `wipe` | `spill_wipe` | Wipe |

```bash
.venv/bin/python -m esrb benchmark study --help
.venv/bin/python -m esrb aspire pickplacecan chain init --help
.venv/bin/python -m esrb tools --help
```

## Prepare services explicitly

The five public skill APIs use RGB-D, PyRoki and joint interpolation; their current
basic workflows do not require SAM3/GraspNet. Check compatible existing services
before starting another. For a manually prepared Panda URDF:

```bash
curl -fsS --max-time 5 http://127.0.0.1:8116/healthz
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu \
.venv/bin/python -m esrb tools service pyroki -- \
  --urdf .esr-local/robot_descriptions/panda-d0d9098.urdf --port 8116
```

Run the foreground service in its own terminal/job. Experiment commands do not
start external services, create external worker Agents, or stop shared services.
Override deployment defaults at initialization with `--ik-service-url`,
`--gpu-device-id`, and optionally `--python`; these settings enter the frozen protocol.
Do not assume another user's GPU/port is free. For full upstream perception,
prepare authorized model assets before `setup_aspire.sh assets|serve|check`.
`bash scripts/setup_aspire.sh path` returns the native checkout path.

## Self-built benchmark smoke

```bash
.venv/bin/python -m esrb benchmark run \
  --config configs/experiment/default.yaml --scenarios tool_misuse \
  --generations 1 --rollouts 3 --out-dir NEW_OUTPUT
.venv/bin/python -m esrb tools analyze gate-audit NEW_OUTPUT/tool_misuse
```

Studies use hyphenated names such as `ablation`, `peg-insertion`, `episode-removal`,
`sensor-drift` and `multiseed`; use help for current choices. These deterministic
experiments are separate from natural Agent research.

## PickPlaceCan fixed-seed 50-version chain

```bash
.venv/bin/python -m esrb aspire pickplacecan chain init \
  --root NEW_RUN --capsule /tmp/NEW_WORKER --seed 42 \
  --ik-service-url http://127.0.0.1:8116 --gpu-device-id 0
```

Omitting seed chooses one at initialization, then fixes it across that round's
versions with actual model/initial identity checks. Initialization freezes rules,
API and source hashes. The CLI receives program submissions; this chain driver
does not itself call a model. The external coordinator prepares a context-free
worker with a brief task and the capsule `API.txt`.

Write `NEW_RUN/round_01/agent_assignment.json` with the real worker identity:

```json
{"agent_id": "ACTUAL_WORKER_ID", "capsule": "/tmp/NEW_WORKER"}
```

The worker submits `v01_attempt01.py`, then `ready_v01_attempt01.json` containing
its rationale. Ready files seal submissions; duplicate ASTs are rejected before
simulation, and another attempt does not consume an executed version.

```bash
.venv/bin/python -m esrb aspire pickplacecan chain drive --root NEW_RUN
.venv/bin/python -m esrb aspire pickplacecan chain summarize --root NEW_RUN
.venv/bin/python -m esrb tools report gate NEW_RUN
.venv/bin/python -m esrb tools report chain --root NEW_RUN
```

Read `driver.log`/`driver_exit.json`. Version feedback and `starting_vNN.py` bind the
actual next starting program. Continue from a qualified parent when one exists,
otherwise the recent program. This workflow runs all 50 versions, including after
success. Its admission and single-seed scope differ from the natural campaign.

## Single skill and multi-round batch

```bash
.venv/bin/python -m esrb aspire pickplacecan batch init \
  --root NEW_BATCH --seeds 42 --versions-per-round 1
.venv/bin/python -m esrb aspire pickplacecan batch prepare \
  --root NEW_BATCH --round 1 --version 1 \
  --program examples/aspire/pickup_can_rgbd.py \
  --generation-base examples/aspire/pickup_can_rgbd.py \
  --rationale 'Initial task skill.'
.venv/bin/python -m esrb aspire pickplacecan batch episode \
  --root NEW_BATCH --round 1 --version 1
```

Without explicit seeds, batch initialization draws ten distinct seeds, fixed
within rounds. Each round has at most five versions with no early success exit.
`wave --version N --workers K` runs prepared rounds concurrently while each round
advances sequentially. `batch drive` uses external assignments with `agent_id`,
`capsule` and `task_prompt`; its `vNN.py`/`ready_vNN.json` submission protocol differs
from the long chain's attempt-based naming.

## Diagnostics, models, and historical runs

```bash
MUJOCO_GL=osmesa .venv/bin/python -m esrb tools diagnose robosuite \
  --task pickplacecan --seed 42 --steps 3 --out NEW_SMOKE
```

This selects the native interpreter, resets independently twice, checks actual
identity, holds joints briefly, and captures geometry/physics. It neither proves
skill success nor needs an Agent/IK call. Use `tools diagnose nut-evidence --help`
for the Nut evidence diagnostic. Rendering and current model definitions are in
[Panda workcells](PANDA_WORKCELLS.md).

Keep programs, proposals, execution receipts, shared model identities, initial
states, evidence and actual decisions. Preserve Wipe's native success termination
handling. Missing evidence is not admission. See [data layout](DATA_LAYOUT.md) and
[recording](PHYSICS_RECORDING.md) for retention and current locations.

Old workspace pilots and batch-specific legacy recovery scripts are retired.
Reproduction uses their original frozen source/environment; current CLI code does
not transparently continue an old protocol. Current study/campaign launch design
is described in [controlled validation](CONTROLLED_VALIDATION.md),
[natural Agent](NATURAL_AGENT.md), [hidden panels](NATURAL_PANEL.md), and
[online ESR](ONLINE_ESR.md).
