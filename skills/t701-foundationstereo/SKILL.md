---
name: t701-foundationstereo
description: Run and validate NVIDIA FoundationStereo depth for T701 head D435i stereo observations in the reBot-Arm-T701 project. Use for stereo inference and RGB-D comparisons, not pose estimation or motor control.
---

Use `scripts/run_snack_foundation.py stereo` from the T701 project. The Linux runtime is `$HOME/t701-vision/.venv/bin/python` in WSL Ubuntu-22.04.

Input `observation.npz` must contain rectified `rgb`, `right_rgb`, identical camera intrinsics `K`, positive `baseline_m` in meters, and `world_from_optical`. Compute optical Z depth as fx × baseline / disparity. Preserve invalid-depth pixels as zero. RGB is aligned to the left optical frame in this simulation prototype; actual D435i RGB needs its calibrated RGB-to-IR registration.

Repository: `external/FoundationStereo`. Checkpoint: `$HOME/t701-vision/stereo-weights/23-51-11/model_best_bp2.pth`. Run each upstream model in a separate process to avoid their same-named `Utils` modules. Use `XFORMERS_DISABLED=1` on the current PyTorch/Blackwell environment. Official release checkpoints require `torch.load(..., weights_only=False)`.

Inspect `report.json` and `depth_m.npy`. File creation alone does not establish valid inference. Report valid-depth fraction and foreground depth errors separately from grasp success. Never use USD ground truth as model input. Camera parameters in the current scene are nominal virtual parameters, not measured hardware calibration.
