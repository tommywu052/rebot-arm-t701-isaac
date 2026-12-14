"""Shared T701 GR00T observation, action and dataset contract."""

FPS = 15
HEIGHT, WIDTH = 240, 320
TASK = "Pick up the blue cube with the left gripper and the red cube with the right gripper, then place them on the yellow and green targets respectively."
SNACK_TASK = "Pick up the blue cookie carton with the left gripper and the red chip carton with the right gripper, then place them on the yellow and green targets respectively."
GROUPS = {"left_arm": (0, 7), "right_arm": (7, 14), "left_gripper": (14, 15), "right_gripper": (15, 16)}
JOINT_NAMES = [f"A_{side}_joint{i}_link" for side in ("l", "r") for i in range(1, 8)] + [
    "left_gripper_opening_m", "right_gripper_opening_m"]
CAMERA_KEY = "observation.images.head"
HEAD_CAMERAS = ("head",)
THREE_CAMERAS = (*HEAD_CAMERAS, "left_wrist", "right_wrist")
EVAL_SEED = 20361208
ACTION_HORIZON = 16
EXECUTION_HORIZON = 4
MAX_POLICY_STEPS = 312
