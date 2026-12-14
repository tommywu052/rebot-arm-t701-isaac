# T701 MoveIt 2 / OMPL simulation skill

This workspace uses ROS 2 Humble in WSL2 Ubuntu 22.04 and the existing Windows
Isaac Sim **6.0.1**, white/lime USD, and WSL SDK service. It controls simulated
physics only. No CAN board, motors or physical robot are initialized.

## Packages

* `t701_interfaces`: the `DualPickPlace` action definition.
* `t701_moveit_config`: complete 14-axis `both_arms`, individual arm and gripper
  groups, TCP frames, SRDF collision exclusions, KDL configuration and OMPL.
* `t701_skills`: executable `skill_server`, action `/t701/dual_pick_place` and
  the loopback MoveIt transport gateway. Source: `../scripts/moveit_gateway.py`
  relative to the project root's `ros2_ws` directory.
* `t701_cumotion_moveit`: a project C++ MoveIt planner plugin that calls the
  **independent NVIDIA cuMotion 1.1.0 Windows CUDA 13.0 wheel**. It is not the
  NVIDIA Isaac ROS MoveIt plugin, and does not require installing Isaac ROS.

## Data flow

```text
ROS DualPickPlace action (one robot / one active goal)
  -> launches Windows Isaac Sim in a hidden process
  -> head RGB-D detection (no object ground truth in the planner)
  -> original T701 SDK FK / DLS-or-QP IK in its existing WSL venv
  -> MoveIt GetMotionPlan / OMPL RRTConnect, full 14-axis group
  -> SDK conservative collision preflight on the returned OMPL path
  -> physical finger contact execution in the white/lime USD scene
  -> actual joint state + 0.10 s lookahead guard
  -> measured lift/place checks, JSON report and H.264 video
```

The 24 Cartesian waypoint intervals in each moving phase are solved by SDK IK
and individually planned by native MoveIt OMPL. The returned joint polylines
are executed with the task's phase durations. There is no SciPy IK or local
planning fallback. Joint-goal planning of `both_arms` does not require a
14-axis chain IK solver. Per-arm KDL is available for other MoveIt clients.

MoveIt includes the actual table, robot collision meshes, target cubes and
attached payloads. Only the assigned finger links may touch their cube.
The independent SDK guard retains conservative convex hulls, 15 mm object
padding per side, 4 mm planning clearance and 2 mm runtime clearance. All
cross-arm collision pairs remain active. Fixed adjacent-link and inherent
wrist CAD overlap exclusions match the previously validated simulation.

The Windows/WSL boundary uses loopback TCP ports 18701 (SDK) and 18702
(MoveIt). Standard ROS services, joint states, TF and the custom action run
inside WSL in ROS domain 42. The simulation publishes measured URDF joint
values during execution via the gateway; no Windows ROS ABI is imported.
The driver owns simulation stepping, so the action uses wall-time feedback
while the recorded video follows physics simulation time.

## Setup

Keep SDK and ROS Python environments separate. The existing SDK uses its
native wheel venv; MoveIt uses system Python 3.10 plus apt ROS libraries.

In WSL, from the project root:

```bash
# Optional dependency preparation for this workstation. Downloads and extracts
# packages into ~/t701-moveit-deps; does not dpkg-install or repair host drivers.
sudo bash scripts/setup_moveit_wsl.sh
bash scripts/build_moveit_wsl.sh
```

The build generates a Linux file-URI URDF from the pinned original SDK, fixes
planning limits from SDK coordinate signs, and leaves the vendor model intact.
The generated URDF references the original STL files and must stay with them.
ROS dependencies are extracted into an isolated overlay because this host has
an unrelated, pre-existing broken NVIDIA apt dependency. Native package
versions are in `outputs/moveit-service/versions.txt` after validation.

From Windows PowerShell, from the project root:

```powershell
python scripts/start_sdk_service.py
python scripts/start_moveit_service.py
python scripts/run_moveit_trials.py --trials 3 --seed 20261208 --output outputs/dual-moveit-ompl-601
```

Choose a new output directory each run. Existing reports are not overwritten.
Every trial is invoked through the real ROS action, rather than directly
calling the simulation script. Logs, planning responses, measured joint
traces, camera data, per-trial movies and the concatenated movie are retained.

## Call the skill from ROS

With services already running, in WSL from the project root:

```bash
source scripts/moveit_env.sh
ros2 action send_goal /t701/dual_pick_place t701_interfaces/action/DualPickPlace \
  "{seed: 20261211, output_directory: 'outputs/skill-manual-20261211', planner_pipeline: 'ompl'}" --feedback
```

The goal selects a reproducible pair of random cubes; target areas and the
camera are currently the task's configured scene. Perception determines the
actual grasp positions. The result includes `success`, `report_json` and a
Windows `video_path`. Only one goal can own the simulated robot. Canceling a
goal writes a stop request, stops the simulation, and reports CANCELED without
homing. Cancellation is cooperative: simulator import or the current planning /
preflight preparation batch must finish before a physics step processes the
stop. This is not a real-time stop.

## Validation

Initial OMPL-only validation on this workstation on 2026-12-10: MoveIt 2.5.10, OMPL 1.7.0,
ROS 2 Humble and Python 3.10.12. All 19 unit / SDK / native MoveIt integration
tests passed. A separate public-action cancellation run returned CANCELED
without homing. The final action-driven trials (seeds 20261208–20261210)
passed 3/3 pairs and 6/6 physical contact grasps / placements, with 433 native
OMPL plans, 1,158 SDK IK requests and 3,009 runtime clearance checks. The
minimum reported guard clearance was 8.46 mm. The combined 60.9 s,
1600×656 / 30 fps movie passed a full FFmpeg decode.

Evidence: project `outputs/dual-moveit-ompl-601/validation.json`,
`summary.json`, each trial's `moveit_plans.json` and `skill_result.json`,
`outputs/moveit-service/cancel-validation.json`, and
`outputs/moveit-test-results-final.log`.

```powershell
$env:T701_TEST_SDK = '1'
$env:T701_TEST_MOVEIT = '1'
python -m pytest -q tests
Remove-Item Env:T701_TEST_SDK, Env:T701_TEST_MOVEIT
```

The integration test requires idle services and checks real native OMPL
success, rejection of a colliding goal and disabled-pipeline rejection. Run
it before, or after, the skill trials. It modifies the planning scene.

## Planner replacement / cuMotion

`t701_moveit_config/config/planners.yaml` is the registry shared by the
MoveIt launch, action server and gateway. The skill goal selects a pipeline;
the simulator and transport do not implement a planner. Both `ompl` and
`cumotion` are enabled; unknown pipelines fail closed. The SDK process stays
in its original WSL environment. cuMotion runs in a separate Windows venv;
only the WSL virtual host interface is bound by the native GPU service.

### Standalone distribution and setup

NVIDIA distributes the core C++ library and Python wheels separately from
Isaac ROS: https://github.com/nvidia-isaac/cumotion/releases/tag/v1.1.0
The workstation driver supports CUDA 13.0. We pin the official **1.1.0 /
CUDA 13.0 Windows** release instead of changing the existing driver to meet
the newer 2.0.0 CUDA 13.2 requirement. The release archive SHA-256 is checked
by `scripts/setup_cumotion.ps1` and recorded with the generated assets.

From Windows PowerShell:

```powershell
./scripts/setup_cumotion.ps1
python scripts/start_sdk_service.py
python scripts/start_cumotion_service.py
```

Then build the ROS workspace in WSL with `bash scripts/build_moveit_wsl.sh`.
Start/restart the MoveIt service using `python scripts/start_moveit_service.py`
from Windows. A running older gateway must be stopped before loading new
planner code/configuration. The adapter reads the WSL host IP from the shell
environment; restart both services if WSL networking changes.

```powershell
python scripts/run_moveit_trials.py --pipeline cumotion --trials 3 --seed 20261208 --output outputs/my-cumotion-run
python scripts/run_planner_comparison.py --output outputs/my-planner-comparison
```

ROS clients use the same action with `planner_pipeline: 'cumotion'`.

This project adapter currently supports complete 14-joint goals for
`both_arms`, cuboid world obstacles, and zero or two held objects. Other world
geometry types, arbitrary ROS Cartesian goal requests, independent single-arm
groups and ROS depth-mapping/segmentation pipelines require additional adapter
work. These are integration limits, not limits of the standalone core library.

### Model and common checks

The two T701 XRDF variants represent open grippers and dual held payloads.
408 spheres are fitted to all 19 original mesh links using NVIDIA's sphere
generator. The GPU self-collision geometry includes fingers and, when held,
payloads. GPU world checks use body/arm/wrist spheres. Moving fingers and
payload contact exceptions are resolved by **full-mesh MoveIt checks and the
independent SDK guard**; no collision guarantee is inferred from sphere fitting.
Native TCP FK is checked against SDK FK for both arms.

Both planners receive the same per-interval joint corridor with **0.02 rad**
slack. This numerical search box is separate from the unchanged physical
4 mm preflight and 2 mm runtime clearance checks. cuMotion uses native GPU
L-BFGS initialized from the SDK waypoint chord, with particle exploration
disabled for these short contact-task intervals. Joint-limit soft activation
is zero and collision soft activation is 4 mm; hard limits and both external
geometric validators remain enabled. Optimizer instances are constructed
and warmed once, then reused.

The adapter now forwards the exact MoveIt joint corridor intersected with
physical joint limits to the standalone service. If the cached native solve
leaves that box, a second native cuMotion solve uses a temporary robot model
with those bounds and the configured eight-iteration bounded retry. No OMPL
fallback or geometric path projection is used. The float32 model encloses
the exact limits by one representable step; only half-ULP output rounding
is restored to the exact boundary. All meaningful excursions are rejected
by the unchanged double-precision MoveIt and SDK validation. The bounded
model is discarded after the request, so constraints cannot leak to another
phase or seed.

The current `short_interval_geometry_v1` profile is defined in
`config/cumotion_optimizer.yaml`: 32 initial L-BFGS iterations, no native
retiming passes, and initial timestep scale 1.2. It retains four seeds,
32 knots, joint limits and collision costs. The common task executor already
provides phase timing, so native repeated time-optimal retiming was unused
work and could move a short path outside the external joint corridor.
The previous third-seed interval is retained as a regression fixture in
`tests/fixtures/cumotion_seed_20261210_interval22.json`.

The gateway republishes its most recent acknowledged state at 100 Hz rather
than 10 Hz. MoveGroup waits for a fresh publication before planning; the old
rate imposed an approximately 100 ms/query synchronization floor. During
execution, actual sample acquisition and SDK clearance checks keep their
existing frequency; physics stepping is unchanged. Both planners share the
same publication rate and the same original physical/path margins.

The native optimized geometric polyline is sampled and reparameterized by
joint-space arc length, then validated by the C++ plugin at <=0.003 rad steps
against the full MoveIt scene and corridor. The SDK validates again before
execution. Both planners use the same task phase durations. This benchmark
compares planning latency and grasp success, **not native time-optimal motion
duration**.

### Benchmark interpretation

The comparison script freezes the shared planner config hash, uses seeds
20261208–20261210, retains failures, and executes six complete ROS skill calls.
Each phase's input SDK waypoints, scene objects, planner response and timing
are retained. Reported MoveIt planning time and complete GetMotionPlan service
wall time are separate; the cuMotion adapter's time includes RPC and full-mesh
validation. Native GPU compute time is retained separately in
`cumotion_native_calls.json`. Service/model startup and warmup are excluded
from per-request planning times, while full skill wall time includes simulator
startup, SDK IK, perception, planning, collision checks and physics/rendering.

Same seeds fix cube spawns. Camera rendering and iterative IK can introduce
small target/call-count differences between runs; count-normalized timing is
reported alongside totals. Three pairs in separated left/right workspaces
are a functional test, not a general planner performance or crossing-arm
benchmark. GPU optimization need not beat CPU RRTConnect on short easy goals.

### Initial standalone comparison (2026-12-10, before short-interval fix)

20 SDK/MoveIt/standalone-cuMotion integration tests pass. The frozen six-run
comparison is retained in `outputs/ompl-cumotion-comparison-601/`:

| Planner | Successful pairs | Completed cube placements | Mean GetMotionPlan wall time / completed pair |
|---|---:|---:|---:|
| OMPL | 3/3 | 6/6 | 14.34 s |
| Standalone cuMotion 1.1.0 | 2/3 | 4/6 | 43.42 s |

Planning-time means cover completed successful pairs only (OMPL n=3,
cuMotion n=2); failed outcomes and partial native calls are retained. In this
short-interval workflow cuMotion is slower. Seed 20261210 was rejected during
approach planning by full MoveIt path validation, before task execution.
Diagnostic replay exceeded the common joint corridor by up to 0.0121 rad;
the independent SDK geometry check remained safe. This is a path-constraint
integration limitation, not evidence of a physical collision.

The default pipeline stays OMPL. In this initial run, cuMotion did not match
OMPL's reliability on the three-pair protocol. The historical
comparison video is synchronized per seed, with a clearly labeled actual
initial-camera still for the rejected trial. Original clips, CSV timings,
the diagnostic, source hashes and validation are retained alongside the HTML
report. No failed seed was resampled or replaced.

This first implementation executes through the skill's simulation executor;
`move_group` automatic controller execution / RViz Execute is disabled.
A physical `ros2_control` plugin and the vendor ROS driver adapter are future
work. That adapter must convert motor names and signs, support full 14-axis
trajectories, reconcile tolerances / accelerations, and replace the vendor's
cancel-to-home behavior. The current SDK FK/IK and guard are fully retained.

### Corridor fix and optimized comparison (2026-12-10)

The final frozen run is `outputs/ompl-cumotion-corridor-fixed-601/`, using the
same seeds 20261208–20261210, white/green USD, camera observations, SDK IK,
4 mm planning margin, 2 mm runtime margin and 100 ms lookahead. Both planners
completed 3/3 pairs and 6/6 placements, with 432 successful MoveIt calls each.

| Planner | Mean complete planning service time / pair | Mean full skill wall time / pair |
|---|---:|---:|
| OMPL | 7.175 s | 86.822 s |
| Standalone cuMotion 1.1.0 | 3.454 s | 78.948 s |

cuMotion used one bounded native retry across all 432 calls. Its matched
previously successful seeds improved by 12.46x in planning service latency;
the new three-seed mean is 2.08x faster than the current OMPL mean. These are
task integration measurements, including transport and validation, with
model warmup excluded. The six trials passed 6,018 runtime collision checks;
minimum measured clearance was 8.458 mm. The third seed completed actual
dual object lifting and placement. Twenty-one integration tests passed.

The 60.9-second synchronized comparison video shows OMPL above cuMotion,
each with overview and head camera views. Per-trial timings, native call
records, frozen source hashes and complete video decode validation are saved
with the HTML report. The intermediate short-profile-only attempt in
`outputs/ompl-cumotion-optimized-601/` remains a failed development record
(cuMotion 1/3); the final fix additionally transfers native joint bounds and
handles float32 boundary representation. No failed seed was replaced.

OMPL and the independent guard both use sampled collision checking. The
three-pair tabletop test is a functional simulation test, not a broad
workspace benchmark or a hardware safety certification.

### Twenty-seed obstacle protocol

`DualPickPlace` now accepts `obstacle_count` (default zero, maximum eight).
The Windows skill launcher forwards it to Isaac Sim. `tabletop_obstacles`
uses a separate deterministic RNG stream, leaving existing cube spawn
sequences unchanged. Each scene contains three axis-aligned static boxes
(35–65 mm in width/depth, 40–90 mm high), with grasp/drop access reserved.
Their complete poses and dimensions are identical for the two planners.
The sampler excludes object/zone overlap, not the robot's swept volume;
an obstructed arm corridor remains a failed outcome without resampling.

Obstacle poses are known simulation scene geometry, not inferred by the
camera. Cube localization still uses the head RGB-D image. Static obstacles
enter Isaac physics, the MoveIt full-mesh world/ACM, the native cuMotion
world, and SDK preflight/runtime/lookahead checks with no gripper exemptions.
Scene cleanup removes obsolete world IDs without double-removing objects
that MoveIt attaches to a gripper. It is covered by a regression test.

Run the same 20 seeds for both planners:

```powershell
python scripts/run_planner_comparison.py --trials 20 --seed 20261208 --obstacle-count 3 --output outputs/ompl-cumotion-obstacles-20-601
# In a second terminal, immediately after the batch starts:
python scripts/snapshot_planner_environment.py outputs/ompl-cumotion-obstacles-20-601/environment.json
# After both batches have finished:
python scripts/summarize_planner_comparison.py outputs/ompl-cumotion-obstacles-20-601
python scripts/validate_planner_comparison.py outputs/ompl-cumotion-obstacles-20-601
```

Freeze the environment snapshot at the beginning of the batch. Every trial
is retained, including partial failed MoveIt calls and native backend logs.
Reports separate successful-pair latency, all-attempt partial latency,
and timings on the intersection of successful seeds. The video includes
every seed, with labeled initial-camera stills for failures; original
failure clips and reasons remain alongside them. The protocol retains SDK
Cartesian waypoints and the local joint corridor, so it measures the current
skill's obstacle tolerance rather than unrestricted global detour planning.

### Twenty-seed obstacle results (2026-12-11)

The frozen comparison in `outputs/ompl-cumotion-obstacles-20-601/` completed
all 40 actual ROS skill calls. Each of the 20 scenes contained three random
static boxes and two camera-localized random cubes. No seed was replaced.

| Planner | Successful pairs | Placements | Mean complete planning service / pair | Mean full skill wall time / pair |
|---|---:|---:|---:|---:|
| OMPL | 20/20 | 40/40 | 7.434 s | 88.917 s |
| Standalone cuMotion 1.1.0 | 20/20 | 40/40 | 3.056 s | 78.723 s |

Both planners made 2,880 successful MoveIt calls. The common-seed planning
service speedup was 2.43x; this is not a 2.43x full-task execution speedup.
The independent SDK guard performed 40,120 runtime state checks across the
two batches. The minimum measured clearance was 8.413 mm, above the retained
2 mm runtime threshold. Twenty-four tests passed before and after the run.
All three static obstacles remained in the SDK scene through final settling,
and the same obstacles were included in every phase's MoveIt request.

These boxes reserve grasp/drop access and the scene is not an adversarial
maze, crossing-arm task, or obstacle-perception evaluation. A 20/20 result
therefore establishes this reproducible task baseline, not general clutter
robustness. Complete per-trial data, geometry, source hashes and the aligned
video are retained with the report.

### Isaac Sim in-process cuMotion backend

`scripts/run_dual_isaac.py --planner direct --planning-pipeline cumotion`
uses `t701_pick.direct_cumotion.DirectCuMotion` inside the Isaac process.
`t701_pick.cumotion_core.Planner` is the exact native solver factory shared
with the original Windows TCP service. The direct loader pins the original
release 1.1.0 binary before Kit starts: this Isaac 6.0.1 build bundles
1.1.0a2, which would otherwise confound a backend comparison. The release
package is copied without modifying the Isaac installation; NumPy remains
the Isaac-bundled version. Native DLL and Python extension hashes are checked.

The direct backend requires no ROS service or MoveIt runtime. It reuses the
prepared URDF/XRDF/configuration files and retains WSL SDK FK/IK, convex-hull
preflight, full cross-arm runtime guards and 100 ms lookahead. The SDK service
also exposes `mesh_collision`, using the original triangle meshes and Coal
BVH collision queries with the existing adjacent/CAD exclusions. Every SDK
endpoint and every densified returned path is checked; physical limits and
the common 0.02 rad corridor are enforced. Empty-motion close/release phases
retain two path states, so finger sweeps still receive dense SDK checking.

World cubes and attached payloads are mutually exclusive. Closing attaches
two virtual collision payloads for lift/transfer/lower/release; retreat
detaches them into the world at the designated drop positions. Payload
geometry follows wrist rotation and the existing MoveIt joint7 offset
`[0.188,0,0]`. Only assigned fingertips can touch their cube, and the same
held-payload/table contact exception is retained. These are collision-model
attachments: Isaac still grasps by physical contact, with no fixed-joint,
teleport, or artificial grasp attachment.

Run one direct trial without ROS:

```powershell
powershell -NoProfile -File scripts/invoke_direct_trial.ps1 -Seed 20261208 -ObstacleCount 3 -OutputDirectory outputs/my-direct-trial
```

The five-seed protocol uses 20261208–20261212 and the same three obstacles
per seed as the twenty-seed benchmark. `scripts/run_direct_comparison.py`
reruns five MoveIt/cuMotion skills and five direct/cuMotion physics trials;
it freezes source/configuration/model/native-binary hashes at the start.
The primary metric is complete **phase planner-call wall time**: scene and
attachment updates, native compute, transport and full-mesh validation.
This differs from the older interval-only GetMotionPlan metric. Model
warmup is excluded from planner calls and included in direct full skill
wall time; the native service is warmed before the MoveIt batch.

MoveIt uses FCL mesh checks and ROS PlanningScene/Action interfaces. Direct
uses phase-batched Coal mesh checks and local attachment state. A measured
speedup includes differences in validation and batching, not ROS transport
alone. WSL SDK and Coal validation still use local TCP in the direct mode.
Full task wall time also includes SDK IK, simulator startup, rendering and
physics; removing ROS does not eliminate those costs.

Five-seed results in `outputs/moveit-vs-direct-cumotion-5-601/`:

| Backend | Pairs / placements | Complete phase planning / pair | Native solve / pair | Full skill wall / pair |
|---|---:|---:|---:|---:|
| MoveIt + standalone cuMotion service | 5/5, 10/10 | 3.417 s | 1.517 s | 86.319 s |
| Isaac in-process cuMotion | 5/5, 10/10 | 2.875 s | 1.509 s | 80.349 s |

Planning wall time fell 15.9% (1.19x speedup); full skill wall time fell 6.9%.
Each backend made 720 native planning calls and 5,015 SDK runtime state
checks. MoveIt/gateway and native TCP services were shut down for direct
planning; the SDK service stayed available, with a timestamped listener
witness saved in the output. Original native DLL/Python-extension hashes
match. This measures this integration, not an intrinsic ROS-versus-no-ROS
performance ratio; the geometric validators and batching differ.
