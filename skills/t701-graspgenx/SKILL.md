---
name: t701-graspgenx
description: Generate and select GraspGen-X candidates for the actual T701 parallel gripper using its CAD-derived swept-volume conditioning. Use for model grasp generation and TCP conversion, not fixed-pose heuristics.
---

Run commands from the root of the T701 repository. Prepare conditioning with `python scripts/prepare_t701_graspgenx.py`. Inspect `config/t701_graspgenx.json`, whose inner contact box comes from the distal 25 mm of the vendor gripper CAD and whose opening is 75 mm.

Run `scripts/run_t701_graspgenx.py` in the WSL vision runtime. Official source: `external/GraspGenX`; weights: `$HOME/t701-vision/graspgenx_checkpoints/release/{gen,dis}`. The raw sweep-volume API avoids substituting another robot's gripper. Canonical axes are X closing and Z approach; vendor TCP axes are X approach and Y closing, with TCP 180 mm along joint7 X. The conversion is stored in the conditioning JSON.

Model input is the segmented measured point cloud in world coordinates with world Z up. Do not use a geometrically symmetric FoundationPose object frame as the scene frame: its Z may point down, which inverts GraspMoE's OBB approach. Retain model scores and diffusion/OBB source tags. `t701_pick/snack_plan.py` selects scored candidates for near-vertical tabletop grasps, checks bounded SDK IK and refines the contact center using FoundationPose with a maximum 35 mm correction. A rejected candidate must remain in diagnostics. No valid candidate means a failed attempt, not permission to replace the model with TOOL_DOWN.

Passing a candidate to the robot requires SDK IK, original-mesh collision validation, cuMotion planning and physical grasp verification. Do not infer grasp success from discriminator confidence or planned TCP motion.

Check the full carton extent projected onto the candidate closing axis (maximum 65 mm for the configured 75 mm opening). An arbitrary angle threshold can reject physically valid offset grasps; preserve the 10 mm opening clearance and verify any object rotation during closure in physics.

If the current-ready seed fails, try the joint midpoint or stored reference with the vendor SDK: solve contact first and derive pregrasp from that solution. Preserve the accepted pregrasp joint configuration through planning; recomputing it from the ready seed can discard the valid branch. Free-space approach/transit may use full physical joint bounds in cuMotion, followed by dense original-mesh validation. Keep contact descent/lift constrained and retime large branch changes.
