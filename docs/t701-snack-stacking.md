# T701 carton stacking

## Measured demonstration

`outputs/snack-stacking/trial-02` physically placed Oreo on the chips carton,
released it, withdrew the gripper and parked the arm. All nine success checks
passed: XY center error **0.563 mm**, footprint overlap **97.27%**, relative yaw
error **2.05°**, support gap **-0.003 mm**, and measured maximum position drift
**0.000 mm** in the final 3 second window. The native planner completed **76/76**
calls, with **200** runtime full-mesh checks. The right arm's maximum planned
excursion was 4.86e-8 rad; its inactive payload geometry was absent.

There are **two development attempts, one success**. Trial-01 retained its IK
failure; trial-02 moved the top carton's initial Y from 0.18 to 0.21 m. This is a
successful simulation configuration, not an estimated general success rate.
The successful attempt archives all twelve source files with matching SHA256
digests under `trial-02/source_snapshot`.

Review `outputs/snack-stacking/review.html`, the 40.7 second
`T701_stacking_demo.mp4`, and `validation.csv` / `validation.json`. The original
unmodified recording remains in the attempt folder.

The stacking experiment reuses FoundationStereo, FoundationPose, GraspGen-X,
native cuMotion and PhysX from the sorting demo. No additional learned model is
required for this two-known-carton experiment. This is simulation with nominal
D435i/D405-like pinhole cameras, not hardware-calibrated RealSense deployment.

The first shared-middle-table workspace probe found no bounded SDK pregrasp
solution for either arm at x = 0.24–0.36 m, y = 0 with the tested placement
orientation. The first physical scene attempt at y = 0.18 m also failed the
model-candidate IK gate and was retained. The current experiment positions
both boxes in the left arm's reachable area, picks the top carton with the left
arm, and leaves the support carton physically free on the table.

## Perception and planning

1. Capture calibrated head stereo and both wrist RGB-D cameras.
2. Infer FoundationStereo depth, segment the two controlled package classes,
   infer their CAD poses with FoundationPose, and generate GraspGen-X candidates
   conditioned on the actual 75 mm T701 gripper.
3. Select a scored candidate with SDK bounded approach/contact IK and the
   existing projected-width and contact-center refinement checks.
4. Set the top box's desired XY to the measured bottom box center and align its
   long axis with the measured support. Compute support height from the entire
   rotated bottom-box extent and add a 2 mm release gap.
5. Preserve the selected object-to-TCP transform while moving the top carton.
   Plan approach, descend, close, lift, transfer, lower, release, retreat and park.
   The other arm's native trajectory bounds keep it within 0.1 mrad of its hold
   position. Free-space trajectories use cuMotion; contact moves use sampled
   Cartesian SDK IK followed by native planning and full-mesh validation.

cuMotion now optionally loads left-only and right-only payload geometry in
addition to the original open and two-payload models. This mode is opt-in;
sorting's default remains unchanged. The support carton stays a world
obstacle, including during lowering. No support collision exclusion is added.
Planning payload attachment is a geometric representation, not a physics weld.

## Physical success checks

Success requires an actual lift and an unsupported-by-gripper final stack:

- Top/bottom XY centers within 5 mm, yaw difference modulo 180° below 5°.
- At least 85% of the top footprint overlaps the lower footprint.
- Support-surface gap between -1 and +2 mm, with the lower box on the table.
- Both box tilts below 5°, lower-box XY displacement below 5 mm.
- Maximum position drift below 2 mm during a measured 3 second window after
  release, retreat and robot parking.

Ground-truth rigid-body poses are accessed only by lift/success evaluation.
Models and target generation use the camera-derived poses. All attempts,
including failures, are aggregated by `scripts/summarize_snack_stacking.py`.

## Run

Use a new output directory for every attempt. The workflow refuses overwrites.
Reuse the simulation-only SDK service on port 18712:

```powershell
python scripts/start_sdk_service.py --port 18712
$env:PYTHONNOUSERSITE='1'
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_snack_stacking.py --headless --top oreo --yaw 20 15 --output outputs/snack-stacking/new-attempt
python scripts/summarize_snack_stacking.py
```

`--top chips` swaps the physical order. `--top-xy` and `--bottom-xy` configure
initial scene positions, not perception outputs. The video starts with the
actual scene and uses overview as the main view, with head/left-wrist/right-wrist
small views. Depth and pose emphasis temporarily promote the head view.
Initial-pose boxes are removed from the moving carton after contact; the cyan
box indicates the measured-support-derived placement target, not tracking.

Each attempt includes `stacking_report.json`, model outputs, four camera phase
snapshots, wrist depths, native planner records, joint targets, the full MP4 and
the final USD when execution reaches evaluation.

## Randomized alternating rounds

`--random-layout` reproducibly samples both carton XY positions and both yaw
angles using `--seed`. The simulator positions the selected top carton in
x = 0.355–0.380 m, y = 0.205–0.235 m, and its support carton in x = 0.285–0.315 m,
y = 0.295–0.325 m. Both carton yaws range from 12° to 24°. A separating-axis test
rejects initially intersecting rectangles and requires 12 mm clearance. These
are initialization constraints, not pose detections or success-based resampling.

The two-case protocol is `config/snack_stack_alternating_random_cases.json`:

| Case | Seed | Top | Bottom |
|---|---:|---|---|
| random-oreo-on-chips | 2026121401 | Oreo | chips |
| random-chips-on-oreo | 2026121402 | chips | Oreo |

`scripts/run_stack_alternating_validation.py` stores the sampled layouts before
starting either simulation, reruns the complete perception/model pipeline for
each case, archives the exact source files and refuses output overwrites.
Success thresholds are unchanged from the fixed-layout demonstration.

To reproduce a case, select a fresh output directory:

```powershell
& 'C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat' -s scripts/run_snack_stacking.py --headless --random-layout --seed 2026121401 --top oreo --output outputs/snack-stacking/new-random-attempt
```

The dedicated review packager `scripts/package_stack_alternating_review.py`
requires successful physical results for both declared cases and verifies that
every retry preserves the originally sampled layout. It includes all matching
attempts in its CSV/JSON, and keeps the earlier fixed-scene demo unchanged.

### Alternating results, 2026-12-14

| Case | Successful attempt | Top / bottom | XY mm | Footprint overlap | Relative yaw | Stability |
|---|---|---|---:|---:|---:|---|
| 1 | trial-03 | Oreo / chips | 0.535 | 97.83% | 1.53° | 3 s passed |
| 2 | trial-05 | chips / Oreo | 0.837 | 98.89% | 0.17° | 3 s passed |

These are two independently initialized random scenes and three actual execution
attempts, not two first-attempt successes. Trial-04 lifted the chips carton but
failed to solve the above-placement IK from its lifted seed. A read-only SDK
probe found the identical placement target reachable by solving contact first
and then its upper pose. `StackMotion` now tries that seed recovery only if a
free-space placement IK fails. The 100 mm placement clearance, placement pose,
native joint bounds and full-mesh collision tests remain unchanged.

Trial-05 repeats trial-04's exact seed, sampled layout and physical initial
positions; its report records the successful `stack_transfer` contact-first
recovery. Each attempt archives its own source version, including the failed
one. No position/yaw resampling or threshold relaxation was used on retry.

The combined two-round movie and full attempted-run table are under
`outputs/snack-stacking/alternating-random-review/`. The earlier fixed-scene
attempts are separate from this random batch's two-case statistics.

To retry an existing frozen case under a fresh attempt ID:

```powershell
python scripts/run_stack_alternating_validation.py --retry-case random-chips-on-oreo --retry-trial trial-06
```

The retry command refuses to overwrite an earlier attempt and reuses the frozen
case seed. It does not create a new random sample.
