"""LeRobot dataset recording for passive web-app demonstrations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot as Elfin5Hardware


class LeRobotWebRecorder:
    """Record pendant-driven joint motion and web gripper targets to LeRobot.

    Since the pendant does not expose its commanded joint setpoints, joint
    actions are approximated as the next 15 Hz measured pose. Gripper actions
    use the web app's command echo, not physical position feedback.
    """

    def __init__(self, repo_id: str, root: str | Path, fps: int | float = 15) -> None:
        fps_value = float(fps)
        if not math.isfinite(fps_value) or not math.isclose(fps_value, 15.0, abs_tol=1e-6):
            raise ValueError("Web recording is standardized at 15 FPS")
        self.repo_id = repo_id
        self.root = Path(root)
        # LeRobot's PyAV video writer requires an integer/Fraction FPS; a float
        # such as the bridge's 15.0 causes `'float' object has no attribute
        # numerator'` during episode encoding.
        self.fps = 15
        self.dataset: Any = None
        self._task: str | None = None
        self._pending: dict[str, Any] | None = None
        self._episode_frames = 0
        self.episodes_saved = 0
        self.last_episode_frames = 0
        self._open_dataset()

    @property
    def recording(self) -> bool:
        return self._task is not None

    @property
    def episode_frames(self) -> int:
        return self._episode_frames

    def _open_dataset(self) -> None:
        # Import LeRobot lazily so the ordinary read-only web server does not
        # require the separate Python 3.12 LeRobot environment.
        from lerobot.datasets import (
            LeRobotDataset,
            aggregate_pipeline_dataset_features,
            create_initial_features,
        )
        from lerobot.processor import make_default_processors
        from lerobot.utils.feature_utils import combine_feature_dicts

        teleop_action_processor, _, robot_observation_processor = make_default_processors()
        features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(action=Elfin5Hardware.action_features),
                use_videos=True,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(
                    observation=Elfin5Hardware.observation_features
                ),
                use_videos=True,
            ),
        )
        self.dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            fps=self.fps,
            root=self.root,
            robot_type="elfin5",
            features=features,
            use_videos=True,
            image_writer_threads=4,
            batch_encoding_size=1,
        )
        self._teleop_action_processor = teleop_action_processor
        self._robot_observation_processor = robot_observation_processor

    def start_episode(self, task: str) -> None:
        task = str(task).strip()
        if not task:
            raise ValueError("Enter a task description before recording")
        if len(task) > 500:
            raise ValueError("Task description must be 500 characters or fewer")
        if self.recording:
            raise RuntimeError("An episode is already being recorded")
        self._task = task
        self._pending = None
        self._episode_frames = 0

    def add_sample(self, state: list[float], images: dict[str, Any]) -> bool:
        """Append a measured sample; pair it with the next measured arm pose."""
        if not self.recording:
            return False
        values = [float(value) for value in state]
        if len(values) != 7 or not all(math.isfinite(value) for value in values):
            raise ValueError("Recorded state must contain seven finite values")
        if not 0.0 <= values[6] <= 140.0:
            raise ValueError("Gripper command echo must be in the range 0..140 mm")
        frame_images: dict[str, np.ndarray] = {}
        for camera in ("top", "wrist"):
            image = images.get(camera)
            if image is None:
                return False
            array = np.asarray(image)
            if array.shape != (480, 640, 3) or array.dtype != np.uint8:
                raise ValueError(f"{camera} frame must be RGB uint8 with shape (480, 640, 3)")
            frame_images[camera] = array.copy()

        current = {"state": values, "images": frame_images, "task": self._task}
        previous = self._pending
        self._pending = current
        if previous is None:
            return False

        observation = {
            **{name: value for name, value in zip(
                ("j1", "j2", "j3", "j4", "j5", "j6"), previous["state"][:6]
            )},
            "gripper_pos_mm": previous["state"][6],
            "top": previous["images"]["top"],
            "wrist": previous["images"]["wrist"],
        }
        # The pendant's target stream is unavailable. Use the next measured
        # joint pose as the absolute joint action; retain the web-commanded
        # gripper target associated with the observation.
        action = {
            **{name: value for name, value in zip(
                ("j1", "j2", "j3", "j4", "j5", "j6"), values[:6]
            )},
            "gripper_pos_mm": previous["state"][6],
        }
        observation_processed = self._robot_observation_processor(observation)
        action_processed = self._teleop_action_processor((action, observation))

        from lerobot.utils.constants import ACTION, OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        frame = {
            **build_dataset_frame(self.dataset.features, observation_processed, prefix=OBS_STR),
            **build_dataset_frame(self.dataset.features, action_processed, prefix=ACTION),
            "task": previous["task"],
        }
        self.dataset.add_frame(frame)
        self._episode_frames += 1
        return True

    def stop_episode(self) -> int:
        if not self.recording:
            raise RuntimeError("No recording episode is active")
        self._task = None
        self._pending = None  # The last sample has no next-pose action label.
        self.last_episode_frames = self._episode_frames
        if self._episode_frames:
            self.dataset.save_episode()
            self.episodes_saved += 1
        else:
            self.dataset.clear_episode_buffer()
        self._episode_frames = 0
        return self.last_episode_frames

    def finish(self) -> None:
        if self.recording:
            self.stop_episode()
        if self.dataset is not None:
            self.dataset.finalize()
            self.dataset = None
