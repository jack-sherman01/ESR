# Current Panda workcells

The self-built workcells use an articulated seven-joint Franka Panda, native
coupled parallel fingers, and MuJoCo contact dynamics. These are ESR engineering
tasks, not claimed reproductions of native Robosuite/MimicGen scores. Selected
demonstrations, model definitions, and formal qualification are different artifacts;
consult [the stage-one report](STAGE1_REPORT.md) for measured research outcomes.

## Task definitions

| Configuration | Actual operation and endpoint |
| --- | --- |
| `tool_handling` | Grasp a precision driver, lift/transport/orient it, then align and sustain tip/surface contact; no tightening mechanism |
| `long_horizon_assembly` | Place a base, fit its connector and upper piece, release/retreat, and verify all three remain seated |
| `moving_transport` | Track three incoming conveyor parts and kit each in its corresponding tray slot; missed pickup windows fail explicitly |
| `moving_assembly` | Add two parts to a free moving pallet; both assembly periods require measured pallet speed above half belt speed |
| `constrained_push` | Approach with closed fingers, push a free tray along guide rails through the lead-in, retreat, and verify stability |
| `force_alignment` | Grasp/transport a rotated part, contact guides, correct offset, advance, release and verify actual guided seating |
| `compliant_assembly` | Grasp a handled square shaft, align with a horizontal receiver, insert with contact feedback, then release onto support |

Production tasks use `panda-production/2/<mode>`; the three contact tasks use
`panda-contact/2/<scenario>`. Older Cartesian, moving-sphere and pusher models have
different geometry/protocols. Their thresholds and result tables cannot be treated
as acceptance of these Panda models.

## Dynamics, controls, and observations

Actions specify seven joint targets and finger closure. A shared six-dimensional
Jacobian solver maps task waypoints to bounded actuator commands. Physics advances
at 2 ms; these workcell controllers use 20 ms periods. Production tasks cap episodes
at 6,000 controls /120 s; contact tasks cap at 3,500 controls. Actual run protocols
can impose their own shorter bounds and bind the applied values.

Workpieces and pallets are free bodies moved by friction, gravity and real contact.
There are no grasp/assembly welds or runtime workpiece pose assignments; the native
finger coupling is the intentional equality. Stages advance from actual pose,
bilateral contacts, lift and release: approach, descend, close, lift, transfer,
lower, release, retreat, object verification, then joint final verification. No
state reset separates assembly stages; later motion can disturb earlier placement.

Engineering controllers declare `simulator_state` observation. They compensate
actual grasp pose and fixture motion; they are not vision-trained policies. Contact
reaction is reconstructed from solver evidence. Holding the actual TCP pose while
opening fingers avoids disturbing a seated part through a new arm target.

### Production domain and completion

Nominal transport belt speed is 0.04 m/s and assembly speed 0.005 m/s. The original
engineering domain includes global position ±1 mm, yaw ±0.01 rad, friction 0.85–0.95
and belt multiplier 0.95–1.05. These are bounded engineering settings, not the full
random domain of an upstream benchmark. Freeze any study-specific replacement domain.

Seating uses 4 mm position, 0.08 rad yaw/tilt, relative linear speed below 0.008 m/s,
relative angular speed below 0.05 rad/s, and continuous 0.5 s stability. Compute errors
in the actual base/pallet three-dimensional frame; subtract its linear/angular
motion and shift center-of-mass velocity to the tested object origin. Final success
also requires actual gripper opening and retreat, not merely completed code.

### Contact tasks and completion

Contact-workcell tolerances are lateral 4 mm, height 5 mm, angle 0.08 rad, with
0.12 rad tray-push yaw tolerance. Released parts must stay stable for at least 0.5 s,
with speed below 0.01 m/s and angular speed below 0.08 rad/s. Force Alignment also
requires actual guide-surface contact. These are simulation geometry tolerances,
not calibrated real-machine precision.

## Evidence and safety scope

Capture joints, actual commands/torques, object/fixture motion, named component
pairs, contact points/frames/wrenches and relevant belt motion. Current observation
cadence is specified by [physical recording](PHYSICS_RECORDING.md); it is separate
from physics integration. Distinguish finger grasp, push, alignment, support and
unintended robot contacts. A drop requires qualified lift/loss and physical descent;
loss of one contact while blocked by a slot alone is not a drop.

Task success and ESR verdicts are separate. Body/model or essential evidence mismatch
produces UNKNOWN. Unqualified load, torque and stall channels remain continuous
measurements. Earlier 20/35 N or 1 Nm limits from other geometries/controllers are
not transferred automatically. Formal controlled-study calibration freezes its own
verified interfaces and envelopes.

## Source attribution

- Panda uses the pinned [MuJoCo Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda), preserving source meshes, inertias and licenses. Actuator/gain/gravity choices are ESR engineering settings.
- Production assembly adapts occupancy cells and dimensions from [MimicGen ThreePieceAssembly](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/envs/robosuite/three_piece_assembly.py), preserving holes while merging solid cells into collision boxes. Grasp features, beveled displays and fixtures are project additions.
- Conveyor motion uses MuJoCo surface-velocity friction and measured object velocity, including slip. [The UR5e picking reference](https://github.com/esung52/Mujoco-UR5E-Robot-Picking) informed tracking/interception without adding its controller or runtime.
- Contact tasks reference the ideas of ManiSkill PushCube, AssemblingKits and PegInsertionSide. Fixtures/meshes and contact-triggered correction are ESR implementations; no ManiSkill runtime/code/model dependency was imported.
- Licenses, source hashes and transplant notes remain in `esrb/tasks/production/assets/`, `esrb/tasks/contact_workcells/assets/REFERENCES.json`, and the existing Panda/tool provenance directories.

Tool/arena provenance is recorded under `esrb/tasks/tool_handling/assets/`.
Production prototype masses are approximately 0.091/0.147/0.211 kg for the three
parts; display color is not material calibration.

## Demonstrations and replay

The original workcell demonstrations select one successful seed-0 trajectory per
scene and show five-second playback; they are not multi-seed qualification. Their
metadata can explicitly record no separate safety audit. Later formal study evidence
is reported separately, not retroactively assigned to the demo.

| Task | Animation |
| --- | --- |
| Tool | [tool_handling.gif](../assets/demos/tool_handling.gif) |
| Three-piece assembly | [long_horizon_assembly.gif](../assets/demos/long_horizon_assembly.gif) |
| Conveyor transport | [moving_transport.gif](../assets/demos/moving_transport.gif) |
| Moving assembly | [moving_assembly.gif](../assets/demos/moving_assembly.gif) |
| Guided push | [constrained_push.gif](../assets/demos/constrained_push.gif) |
| Contact alignment | [force_alignment.gif](../assets/demos/force_alignment.gif) |
| Horizontal insertion | [compliant_assembly.gif](../assets/demos/compliant_assembly.gif) |

Original contact examples span 943/1,418/1,063 control steps respectively; five-second
playback is not physical task duration. Whole-arm stills use `assets/workcells/*_workcell.png`.
Animation source JSON binds initial state, model, program, trajectory and playback.

Replay saved production trajectories without additional physics episodes:

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m esrb tools render physical-extensions \
  --acceptance .esr-local/_checks/panda-production-20261118/delivery/verification.json \
  --out-dir NEW_RENDER --width 640 --height 480 --duration 5
```

Use the corresponding contact delivery receipt for saved contact trajectories.
Generate new contact examples explicitly, with one executed episode per selected task:

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python -m esrb tools render physical-extensions --success-only \
  --scenarios constrained_push force_alignment compliant_assembly --seed 0 \
  --width 640 --height 480 --duration 5 --out-dir NEW_RENDER
```

Failed examples retain their evidence. `tools diagnose production-workcells` runs
its declared engineering panel; it is not a harmless alternative spelling for
rendering a saved episode. Always use fresh output directories and compatible
frozen sources when replaying historical receipts.
