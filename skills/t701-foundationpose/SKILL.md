---
name: t701-foundationpose
description: Estimate T701 snack-object 6D poses with real NVIDIA FoundationPose inference from aligned RGB, depth, camera calibration, object geometry and image masks. Use for pose estimation and camera-to-world transforms.
---

Run commands from the root of the T701 repository. Run `scripts/run_snack_foundation.py pose` using `$HOME/t701-vision/.venv/bin/python` in WSL Ubuntu-22.04 and repository `external/FoundationPose`.

Supply left-frame aligned RGB, optical Z depth in meters, K and two image masks (Oreo then chips) or an instance manifest. Use the Grounding DINO + SAM 2.1 adapter in `t701_pick/grounded.py`. See `docs/t701-grounded-sam2.md` for prompts and geometry. Do not use simulator IDs, object transforms or spawn coordinates for inference.

The two existing cartons have 90×37.4×32 mm solid geometry. The initial inference mesh is untextured and has geometric symmetries. Avoid claiming identification of the printed front face. Treat the output as `T_optical_object`; compose `T_world_optical @ T_optical_object` exactly once. Head/wrist transforms must correspond to image acquisition time.

Weights are located under `external/FoundationPose/learning/weights`. The native extension is in `external/FoundationPose/mycpp`. Inspect `report.json` for success or failure. `pose_candidates` is not a grasp success result. SDK IK, original-mesh collision validation and actual PhysX lifting/placement remain separate required stages.
