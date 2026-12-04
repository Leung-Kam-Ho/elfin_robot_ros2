"""Web-server-owned, asynchronous LeRobot SmolVLA inference controller."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


ACTION_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm")
CAMERA_RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def _mps_available(torch_module: Any) -> bool:
    backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    return bool(backend is not None and backend.is_available())


def resolve_policy_device(device: str, torch_module: Any) -> str:
    """Resolve a requested policy device and reject unavailable accelerators."""
    if device == "auto":
        if torch_module.cuda.is_available():
            return "cuda"
        if _mps_available(torch_module):
            return "mps"
        return "cpu"
    if device not in ("cuda", "mps", "cpu"):
        raise ValueError("device must be cuda, mps, cpu, or auto")
    if device == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was selected, but PyTorch reports CUDA is unavailable")
    if device == "mps" and not _mps_available(torch_module):
        raise RuntimeError("MPS was selected, but PyTorch's MPS backend is unavailable")
    return device


class SmolVLAPolicyRuntime:
    """One loaded policy whose worker predicts chunks from web-server camera/state frames."""

    def __init__(self) -> None:
        self.loaded = False
        self.active = False
        self.mode: str | None = None
        self.job_name: str | None = None
        self.checkpoint: str | None = None
        self.dataset_root: str | None = None
        self.dataset_repo_id: str | None = None
        self.task: str | None = None
        self.device: str | None = None
        self.chunk_actions = 16
        self.refill_actions = 6
        self.max_observation_age_sec = 2.0
        self.max_hold_sec = 3.0
        self.gripper_deadband_mm = 5.0
        self.gripper_min_interval_sec = 0.5

        self.metadata: Any = None
        self.features: dict[str, Any] | None = None
        self.policy: Any = None
        self.engine: Any = None
        self._request_queue: queue.Queue = queue.Queue(maxsize=1)
        self._result_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._inference_lock = threading.Lock()
        self._generation = 0
        self._pending = False
        self._current_chunk: deque[list[float]] = deque()
        self._next_chunk: deque[list[float]] | None = None
        self._last_prediction: list[float] | None = None
        self._last_prediction_at: float | None = None
        self._last_applied: list[float] | None = None
        self._last_gripper_target = 0.0
        self._last_gripper_command_at = 0.0
        self._preview_safety: Any = None
        self.last_error: str | None = None
        self.last_camera_status: dict[str, Any] = {}
        self._run_started_at: float | None = None

    def load(
        self,
        *,
        job_name: str,
        checkpoint: str | Path,
        dataset_root: str | Path,
        dataset_repo_id: str,
        task: str,
        device: str = "cuda",
        chunk_actions: int = 16,
        refill_actions: int = 6,
    ) -> None:
        """Load a trained checkpoint and its saved dataset processors."""
        if self.active:
            raise RuntimeError("Stop the active VLA run before loading another checkpoint")
        task = str(task).strip()
        if not task or len(task) > 500:
            raise ValueError("Enter a task instruction (1..500 characters)")
        if chunk_actions < 1 or not 0 <= refill_actions < chunk_actions:
            raise ValueError("Require chunk_actions >= 1 and 0 <= refill_actions < chunk_actions")

        import torch

        device = resolve_policy_device(device, torch)
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not (checkpoint_path / "config.json").is_file():
            raise FileNotFoundError(f"Checkpoint has no config.json: {checkpoint_path}")
        root = Path(dataset_root).expanduser().resolve()

        from lerobot.configs import PreTrainedConfig
        from lerobot.datasets import LeRobotDatasetMetadata
        from lerobot.inference.sync import SyncInferenceEngine
        from lerobot.policies import make_policy, make_pre_post_processors
        from lerobot.processor import rename_stats

        metadata = LeRobotDatasetMetadata(repo_id=dataset_repo_id, root=root)
        if metadata.fps != 15:
            raise ValueError(f"VLA dataset must be 15 FPS, found {metadata.fps}")
        for key in ("action", "observation.state"):
            feature = metadata.features.get(key, {})
            if feature.get("dtype") != "float32" or tuple(feature.get("shape", ())) != (7,):
                raise ValueError(f"Dataset {key} must be a seven-element float32 feature")
            if feature.get("names") != list(ACTION_NAMES):
                raise ValueError(f"Unexpected {key} component order: {feature.get('names')}")
        for key in CAMERA_RENAME_MAP:
            feature = metadata.features.get(key, {})
            if tuple(feature.get("shape", ())) != (480, 640, 3):
                raise ValueError(f"Dataset camera {key} must be RGB 640x480")

        config = PreTrainedConfig.from_pretrained(checkpoint_path)
        if config.type != "smolvla":
            raise ValueError(f"Selected checkpoint is {config.type!r}, not SmolVLA")
        config.device = device
        if device == "mps":
            # MPS support for bf16/autocast varies across macOS and PyTorch versions.
            config.dtype = torch.float32
            config.use_amp = False
        config.pretrained_path = checkpoint_path
        policy = make_policy(
            config,
            ds_meta=metadata,
            rename_map=CAMERA_RENAME_MAP,
            pretrained_path=checkpoint_path,
        )
        policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=checkpoint_path,
            pretrained_revision=config.pretrained_revision,
            dataset_stats=rename_stats(metadata.stats, CAMERA_RENAME_MAP),
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": CAMERA_RENAME_MAP},
            },
        )
        engine = SyncInferenceEngine(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            dataset_features=metadata.features,
            ordered_action_keys=list(metadata.features["action"]["names"]),
            task=task,
            device=device,
            robot_type="elfin5",
        )

        self.close_worker()
        self.metadata = metadata
        self.features = metadata.features
        self.policy = policy
        self.engine = engine
        self.job_name = job_name
        self.checkpoint = str(checkpoint_path)
        self.dataset_root = str(root)
        self.dataset_repo_id = dataset_repo_id
        self.task = task
        self.device = device
        self.chunk_actions = chunk_actions
        self.refill_actions = refill_actions
        self.loaded = True
        self.last_error = None
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="web-smolvla-inference", daemon=True)
        self._worker.start()

    def start_run(
        self,
        mode: str,
        initial_state: list[float],
        *,
        max_joint_step_deg: float,
        watchdog_sec: float,
    ) -> None:
        if not self.loaded or self.engine is None:
            raise RuntimeError("Load a SmolVLA checkpoint first")
        if mode not in ("dry-run", "live"):
            raise ValueError("VLA mode must be 'dry-run' or 'live'")
        if len(initial_state) != 7 or not all(math.isfinite(float(x)) for x in initial_state):
            raise ValueError("Initial state must contain seven finite values")
        self._generation += 1
        with self._inference_lock:
            self.engine.reset()
        self._drain(self._request_queue)
        self._drain(self._result_queue)
        self._pending = False
        self._current_chunk.clear()
        self._next_chunk = None
        self._last_prediction = None
        self._last_prediction_at = time.monotonic()
        self._run_started_at = self._last_prediction_at
        self._last_applied = [float(x) for x in initial_state]
        self._last_gripper_target = float(initial_state[6])
        self._last_gripper_command_at = time.monotonic() - self.gripper_min_interval_sec

        from elfin5_vla_bridge.robot.safety import SafetyController

        self._preview_safety = SafetyController(
            max_joint_step_deg=max_joint_step_deg,
            watchdog_sec=watchdog_sec,
        )
        self._preview_safety.initialize(initial_state[:6])
        self.mode = mode
        self.active = True
        self.last_error = None

    def stop_run(self) -> None:
        self.active = False
        self.mode = None
        self._generation += 1
        self._pending = False
        self._current_chunk.clear()
        self._next_chunk = None
        self._drain(self._request_queue)
        self._drain(self._result_queue)

    def close_worker(self) -> None:
        if self._worker is not None:
            self._stop_event.set()
            self._put_latest(self._request_queue, None)
            self._worker.join(timeout=30.0)
            if self._worker.is_alive():
                raise TimeoutError("SmolVLA inference worker did not stop in 30 seconds")
            self._worker = None

    def close(self) -> None:
        self.stop_run()
        self.close_worker()
        self.loaded = False

    def next_action(self, observation: dict[str, Any], camera_status: dict[str, Any]) -> list[float] | None:
        if not self.active or self.features is None:
            return None
        if not self._cameras_fresh(observation, camera_status):
            self.last_camera_status = camera_status
            self.last_error = "Waiting for fresh top/wrist camera frames"
            return None
        self.last_camera_status = camera_status
        if self.last_error == "Waiting for fresh top/wrist camera frames":
            self.last_error = None

        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        frame = build_dataset_frame(self.features, observation, prefix=OBS_STR)
        frame = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in frame.items()}
        now = time.monotonic()
        try:
            while True:
                generation, requested_at, _completed_at, actions, error = self._result_queue.get_nowait()
                if generation != self._generation:
                    continue
                self._pending = False
                if error is not None:
                    self.last_error = str(error)
                    raise RuntimeError(f"SmolVLA inference failed: {error}") from error
                if now - requested_at > self.max_observation_age_sec:
                    self.last_error = f"Dropped stale policy chunk ({now - requested_at:.2f}s old)"
                    continue
                if actions:
                    if self._current_chunk:
                        self._next_chunk = deque(actions)
                    else:
                        self._current_chunk = deque(actions)
                    self.last_error = None
                break
        except queue.Empty:
            pass

        if not self._current_chunk and self._next_chunk is not None:
            self._current_chunk, self._next_chunk = self._next_chunk, None
        if not self._pending and self._next_chunk is None and len(self._current_chunk) <= self.refill_actions:
            self._put_latest(self._request_queue, (self._generation, now, frame))
            self._pending = True

        if not self._current_chunk:
            return None
        action = self._current_chunk.popleft()
        self._last_prediction = action
        self._last_prediction_at = time.monotonic()
        return list(action)

    def rate_limit_gripper(self, action: list[float]) -> list[float]:
        target = list(action)
        requested = float(target[6])
        now = time.monotonic()
        if (
            abs(requested - self._last_gripper_target) >= self.gripper_deadband_mm
            and now - self._last_gripper_command_at >= self.gripper_min_interval_sec
        ):
            self._last_gripper_target = requested
            self._last_gripper_command_at = now
        target[6] = self._last_gripper_target
        return target

    def clamp_preview(self, action: list[float]) -> list[float]:
        if self._preview_safety is None:
            raise RuntimeError("Preview safety is not initialized")
        target = self.rate_limit_gripper(action)
        self._preview_safety.note_action(target)
        applied = self._preview_safety.step_toward(target)
        self._last_applied = list(applied)
        return list(applied)

    @property
    def hold_action(self) -> list[float] | None:
        return None if self._last_applied is None else list(self._last_applied)

    def note_applied(self, action: list[float]) -> None:
        self._last_applied = [float(x) for x in action]

    def check_live_freshness(self) -> None:
        reference = self._last_prediction_at or self._run_started_at or time.monotonic()
        age = time.monotonic() - reference
        if age > self.max_hold_sec:
            raise TimeoutError(f"No fresh policy action for {age:.2f}s")

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "active": self.active,
            "mode": self.mode,
            "job_name": self.job_name,
            "checkpoint": self.checkpoint,
            "dataset_root": self.dataset_root,
            "dataset_repo_id": self.dataset_repo_id,
            "task": self.task,
            "device": self.device,
            "chunk_actions": self.chunk_actions,
            "actions_buffered": len(self._current_chunk),
            "inference_pending": self._pending,
            "last_prediction": self._last_prediction,
            "last_applied": self._last_applied,
            "camera_status": self.last_camera_status,
            "last_error": self.last_error,
        }

    @staticmethod
    def _cameras_fresh(observation: dict[str, Any], camera_status: dict[str, Any]) -> bool:
        for name in ("top", "wrist"):
            camera = camera_status.get(name, {})
            image = observation.get(name)
            age = camera.get("last_frame_age_sec")
            if (
                image is None
                or not camera.get("running")
                or camera.get("frames", 0) < 1
                or age is None
                or float(age) > 1.0
                or camera.get("last_error")
            ):
                return False
            frame = np.asarray(image)
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                return False
        return True

    def _worker_loop(self) -> None:
        from lerobot.policies import make_robot_action

        assert self.engine is not None and self.features is not None and self.policy is not None
        while not self._stop_event.is_set():
            try:
                item = self._request_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                return
            generation, requested_at, frame = item
            if generation != self._generation or not self.active:
                continue
            try:
                actions: list[list[float]] = []
                with self._inference_lock:
                    for _ in range(self.chunk_actions):
                        if self._stop_event.is_set():
                            break
                        output = self.engine.get_action(frame)
                        if output is None:
                            break
                        if not hasattr(output, "unsqueeze"):
                            raise TypeError(f"Expected a tensor action, got {type(output).__name__}")
                        tensor = output.unsqueeze(0) if output.ndim == 1 else output
                        action_dict = make_robot_action(tensor, self.features)
                        values = [float(action_dict[name]) for name in ACTION_NAMES]
                        if not all(math.isfinite(value) for value in values):
                            raise ValueError("Policy returned a non-finite action")
                        actions.append(values)
                    self.policy.drop_queued_actions()
                result = (generation, requested_at, time.monotonic(), actions, None)
            except BaseException as exc:
                result = (generation, requested_at, time.monotonic(), [], exc)
            while not self._stop_event.is_set():
                try:
                    self._result_queue.put(result, timeout=0.1)
                    break
                except queue.Full:
                    continue

    @staticmethod
    def _put_latest(target: queue.Queue, item: Any) -> None:
        if target.full():
            try:
                target.get_nowait()
            except queue.Empty:
                pass
        try:
            target.put_nowait(item)
        except queue.Full:
            pass

    @staticmethod
    def _drain(target: queue.Queue) -> None:
        while True:
            try:
                target.get_nowait()
            except queue.Empty:
                return
