"""NVIDIA Isaac GR00T N1.7 modality config for the simulated dual-arm T701."""

import os
from pathlib import Path
import sys

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t701_pick.gr00t_spec import ACTION_HORIZON, GROUPS, HEAD_CAMERAS, THREE_CAMERAS

cameras = tuple(os.environ.get("T701_GR00T_CAMERAS", "head").split(","))
if cameras not in (HEAD_CAMERAS, THREE_CAMERAS):
    raise ValueError(f"Unsupported T701 camera layout: {cameras}")

register_modality_config({
    "video": ModalityConfig(delta_indices=[0], modality_keys=list(cameras)),
    "state": ModalityConfig(delta_indices=[0], modality_keys=list(GROUPS)),
    "action": ModalityConfig(delta_indices=list(range(ACTION_HORIZON)), modality_keys=list(GROUPS), action_configs=[
        ActionConfig(
            rep=ActionRepresentation.RELATIVE if key.endswith("_arm") else ActionRepresentation.ABSOLUTE,
            type=ActionType.NON_EEF,
            format=ActionFormat.DEFAULT,
        )
        for key in GROUPS
    ]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
