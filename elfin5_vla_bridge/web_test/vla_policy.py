"""Web-server-owned, asynchronous LeRobot SmolVLA inference controller."""

from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from elfin5_vla_bridge.rates import CONTROL_HZ
from elfin5_vla_bridge.robot.safety import GRIPPER_LIMITS_MM

LOGGER = logging.getLogger("uvicorn.error")


ACTION_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm")
CAMERA_RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
DEFAULT_JOINT_SMOOTHING_ALPHA = 0.40
DEFAULT_CHUNK_BLEND_TICKS = 5
DEFAULT_GRIPPER_DEADBAND_MM = 1.0
DEFAULT_GRIPPER_CLOSE_THRESHOLD_MM = 10.0
DEFAULT_GRIPPER_CLOSE_DWELL_SEC = 0.85
DEFAULT_CLOSE_SETTLE_DEG = 2.0
DEFAULT_CLOSE_SETTLE_MAX_SEC = 0.40
DEFAULT_CLOSE_COALESCE_LOOKAHEAD = 10


def _env_smoothing_alpha() -> float:
    raw = os.environ.get("ELFIN_VLA_SMOOTHING_ALPHA")
    if raw is None or raw == "":
        return DEFAULT_JOINT_SMOOTHING_ALPHA
    value = float(raw)
    if not math.isfinite(value) or not 0.05 <= value <= 1.0:
        raise ValueError("ELFIN_VLA_SMOOTHING_ALPHA must be a finite number in 0.05..1.0")
    return value


def _env_chunk_blend_ticks() -> int:
    raw = os.environ.get("ELFIN_VLA_CHUNK_BLEND_TICKS")
    if raw is None or raw == "":
        return DEFAULT_CHUNK_BLEND_TICKS
    value = int(raw)
    if not 0 <= value <= 15:
        raise ValueError("ELFIN_VLA_CHUNK_BLEND_TICKS must be an integer in 0..15")
    return value


def _env_gripper_deadband_mm() -> float:
    raw = os.environ.get("ELFIN_VLA_GRIPPER_DEADBAND_MM")
    if raw is None or raw == "":
        return DEFAULT_GRIPPER_DEADBAND_MM
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= 140.0:
        raise ValueError("ELFIN_VLA_GRIPPER_DEADBAND_MM must be a finite number in 0..140")
    return value


def _env_warmup_enabled() -> bool:
    return os.environ.get("ELFIN_VLA_WARMUP", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_nonneg_float(name: str, default: float, *, max_value: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= max_value:
        raise ValueError(f"{name} must be a finite number in 0..{max_value:g}")
    return value


@dataclass
class _ActionChunk:
    """Actions tied to the observation tick and time that produced them."""

    requested_at: float
    requested_tick: int
    actions: deque[list[float]]
    consumed: int = 0
    last_action: list[float] | None = None

    def elapsed_position(self, *, now: float, tick: int, playback_speed: float) -> float:
        # Account for both completed control ticks and a delayed control loop.
        # A queued action's index is relative to the observation that created it.
        elapsed_ticks = max(
            float(tick - self.requested_tick),
            max(0.0, now - self.requested_at) * CONTROL_HZ,
        )
        return elapsed_ticks * playback_speed

    def elapsed_index(self, *, now: float, tick: int, playback_speed: float) -> int:
        return int(self.elapsed_position(now=now, tick=tick, playback_speed=playback_speed) + 1e-9)

    def discard_elapsed(self, *, elapsed_index: int) -> int:
        skipped = 0
        while self.actions and self.consumed < elapsed_index:
            self.last_action = self.actions.popleft()
            self.consumed += 1
            skipped += 1
        return skipped

    def pop(self) -> list[float]:
        action = self.actions.popleft()
        self.consumed += 1
        self.last_action = action
        return action

    def interpolate(self, fraction: float) -> list[float]:
        """Linearly interpolate between last_action and the next queued action."""
        assert self.last_action is not None
        if not self.actions or fraction <= 1e-9:
            return list(self.last_action)
        weight = min(1.0, max(0.0, fraction))
        nxt = self.actions[0]
        return [
            float(lo) + weight * (float(hi) - float(lo))
            for lo, hi in zip(self.last_action, nxt)
        ]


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
        self.gripper_deadband_mm = _env_gripper_deadband_mm()
        self.gripper_min_interval_sec = 0.5
        self.gripper_close_threshold_mm = DEFAULT_GRIPPER_CLOSE_THRESHOLD_MM
        self.gripper_close_dwell_sec = _env_nonneg_float(
            "ELFIN_VLA_GRIPPER_CLOSE_DWELL_SEC",
            DEFAULT_GRIPPER_CLOSE_DWELL_SEC,
            max_value=3.0,
        )
        self.close_settle_deg = _env_nonneg_float(
            "ELFIN_VLA_CLOSE_SETTLE_DEG",
            DEFAULT_CLOSE_SETTLE_DEG,
            max_value=20.0,
        )
        self.close_settle_max_sec = _env_nonneg_float(
            "ELFIN_VLA_CLOSE_SETTLE_MAX_SEC",
            DEFAULT_CLOSE_SETTLE_MAX_SEC,
            max_value=2.0,
        )
        self.close_coalesce_lookahead = DEFAULT_CLOSE_COALESCE_LOOKAHEAD
        self.policy_speed = 1.0
        self.joint_speed = 1.0
        self._max_joint_step_deg = 0.0
        self.joint_smoothing_alpha = _env_smoothing_alpha()
        self.chunk_blend_ticks = _env_chunk_blend_ticks()
        self._handoff_remaining = 0
        self._handoff_from: list[float] | None = None
        self._chunk_switches = 0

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
        self._tick = 0
        self._current_chunk: _ActionChunk | None = None
        self._next_chunk: _ActionChunk | None = None
        self._skipped_actions = 0
        self._expired_chunks = 0
        self._last_prediction: list[float] | None = None
        self._last_prediction_at: float | None = None
        self._last_applied: list[float] | None = None
        self._last_gripper_target = 0.0
        self._last_gripper_command_at = 0.0
        self._gripper_close_started_at = 0.0
        self._gripper_close_hold_until = 0.0
        self._close_hold_joints: list[float] | None = None
        self._invalidate_chunks_after_dwell = False
        self._close_defer_started_at: float | None = None
        self._preview_safety: Any = None
        self.last_error: str | None = None
        self.last_camera_status: dict[str, Any] = {}
        self._run_started_at: float | None = None
        self._warmed_up = False
        self._warmup_duration_sec: float | None = None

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

        warmed_up = False
        warmup_duration_sec: float | None = None
        if _env_warmup_enabled():
            warmup_duration_sec = self._warmup_engine(
                engine=engine,
                policy=policy,
                features=metadata.features,
                device=device,
                torch_module=torch,
            )
            warmed_up = True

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
        self._warmed_up = warmed_up
        self._warmup_duration_sec = warmup_duration_sec
        self.loaded = True
        self.last_error = None
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="web-smolvla-inference", daemon=True)
        self._worker.start()

    @staticmethod
    def _warmup_engine(
        *,
        engine: Any,
        policy: Any,
        features: dict[str, Any],
        device: str,
        torch_module: Any,
    ) -> float:
        """Run one dummy inference pass so CUDA/model kernels are hot before live rollout."""
        from lerobot.utils.constants import OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        dummy_observation: dict[str, Any] = {
            "j1": 0.0,
            "j2": 0.0,
            "j3": 0.0,
            "j4": 0.0,
            "j5": 0.0,
            "j6": 0.0,
            "gripper_pos_mm": 80.0,
            "top": np.zeros((480, 640, 3), dtype=np.uint8),
            "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        }
        frame = build_dataset_frame(features, dummy_observation, prefix=OBS_STR)
        started = time.monotonic()
        engine.reset()
        engine.get_action(frame)
        if hasattr(policy, "drop_queued_actions"):
            policy.drop_queued_actions()
        engine.reset()
        if device == "cuda" and getattr(torch_module, "cuda", None) is not None:
            torch_module.cuda.synchronize()
        elapsed = time.monotonic() - started
        LOGGER.info("SmolVLA warmup pass completed on %s in %.2fs", device, elapsed)
        return elapsed

    def start_run(
        self,
        mode: str,
        initial_state: list[float],
        *,
        max_joint_step_deg: float,
        watchdog_sec: float,
        policy_speed: float = 1.0,
        joint_speed: float = 1.0,
    ) -> None:
        if not self.loaded or self.engine is None:
            raise RuntimeError("Load a SmolVLA checkpoint first")
        if mode not in ("dry-run", "live"):
            raise ValueError("VLA mode must be 'dry-run' or 'live'")
        if len(initial_state) != 7 or not all(math.isfinite(float(x)) for x in initial_state):
            raise ValueError("Initial state must contain seven finite values")
        for name, value in (("policy_speed", policy_speed), ("joint_speed", joint_speed)):
            if isinstance(value, bool) or not math.isfinite(float(value)) or not 0.25 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be a finite number in 0.25..1.0")
        self.policy_speed = float(policy_speed)
        self.joint_speed = float(joint_speed)
        self._max_joint_step_deg = float(max_joint_step_deg)
        self._generation += 1
        with self._inference_lock:
            self.engine.reset()
        self._drain(self._request_queue)
        self._drain(self._result_queue)
        self._pending = False
        self._tick = 0
        self._current_chunk = None
        self._next_chunk = None
        self._handoff_remaining = 0
        self._handoff_from = None
        self._chunk_switches = 0
        self._skipped_actions = 0
        self._expired_chunks = 0
        self._last_prediction = None
        self._last_prediction_at = time.monotonic()
        self._run_started_at = self._last_prediction_at
        self._last_applied = [float(x) for x in initial_state]
        self._last_gripper_target = float(initial_state[6])
        self._last_gripper_command_at = time.monotonic() - self.gripper_min_interval_sec
        self._gripper_close_started_at = 0.0
        self._gripper_close_hold_until = 0.0
        self._close_hold_joints = None
        self._invalidate_chunks_after_dwell = False
        self._close_defer_started_at = None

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
        self._current_chunk = None
        self._next_chunk = None
        self._handoff_remaining = 0
        self._handoff_from = None
        self._gripper_close_started_at = 0.0
        self._gripper_close_hold_until = 0.0
        self._close_hold_joints = None
        self._invalidate_chunks_after_dwell = False
        self._close_defer_started_at = None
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
        self._warmed_up = False
        self._warmup_duration_sec = None

    def next_action(self, observation: dict[str, Any], camera_status: dict[str, Any]) -> list[float] | None:
        if not self.active or self.features is None:
            return None
        self._tick += 1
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
        if self._close_hold_joints is not None and now < self._gripper_close_hold_until:
            # Hold the grasp pose while the physical Robotiq finishes closing;
            # do not advance chunk consumption into the lift trajectory yet.
            held = [*self._close_hold_joints, self._last_gripper_target]
            self._last_prediction = held
            self._last_prediction_at = now
            return list(held)
        if self._invalidate_chunks_after_dwell:
            self._invalidate_chunks_after_dwell = False
            self._close_hold_joints = None
            self._gripper_close_hold_until = 0.0
            self._current_chunk = None
            self._next_chunk = None
            if self._pending:
                self._generation += 1
                self._pending = False
            self._drain(self._request_queue)
            self._drain(self._result_queue)
        try:
            while True:
                generation, requested_at, requested_tick, _completed_at, actions, error = (
                    self._result_queue.get_nowait()
                )
                if generation != self._generation:
                    continue
                self._pending = False
                if error is not None:
                    self.last_error = str(error)
                    raise RuntimeError(f"SmolVLA inference failed: {error}") from error
                if now - requested_at > self.max_observation_age_sec:
                    self._expired_chunks += 1
                    self.last_error = f"Dropped stale policy chunk ({now - requested_at:.2f}s old)"
                    continue
                if actions:
                    chunk = _ActionChunk(requested_at, requested_tick, deque(actions))
                    if self._current_chunk is not None:
                        self._next_chunk = chunk
                    else:
                        self._current_chunk = chunk
                    self.last_error = None
                break
        except queue.Empty:
            pass

        # A prefetched chunk starts at its observation, not at the handoff.
        # Drop all steps that have already elapsed before applying it, including
        # steps lost to inference latency, camera outages or slow TCP calls.
        previous_chunk = self._current_chunk
        selected_action: list[float] | None = None
        buffered = 0
        if (
            self._current_chunk is not None
            and self._next_chunk is not None
            and now - self._current_chunk.requested_at
            >= self.max_observation_age_sec - 1.0 / CONTROL_HZ
        ):
            # At reduced playback speeds a chunk can reach its fixed age limit
            # before its actions are exhausted. Switch to the fresh prefetched
            # observation rather than extending or repeatedly expiring it.
            self._current_chunk, self._next_chunk = self._next_chunk, None
        while True:
            if self._current_chunk is None:
                self._current_chunk, self._next_chunk = self._next_chunk, None
            chunk = self._current_chunk
            if chunk is None:
                break
            elapsed_pos = chunk.elapsed_position(
                now=now, tick=self._tick, playback_speed=self.policy_speed
            )
            elapsed_index = int(elapsed_pos + 1e-9)
            frac = (
                max(0.0, min(1.0, elapsed_pos - elapsed_index))
                if self.policy_speed < 1.0
                else 0.0
            )
            if now - chunk.requested_at > self.max_observation_age_sec:
                self._expired_chunks += 1
                self.last_error = "Dropped expired policy chunk; waiting for fresh inference"
                self._current_chunk = None
                continue
            if chunk.last_action is not None and elapsed_index < chunk.consumed:
                if not chunk.actions and self._next_chunk is not None:
                    # On the final fractional sub-tick of a finished chunk,
                    # transition smoothly into the prefetched chunk instead of
                    # repeating the last waypoint.
                    self._current_chunk, self._next_chunk = self._next_chunk, None
                    continue
                # Linearly interpolate slower playback across 15 Hz servo ticks.
                buffered = len(chunk.actions)
                selected_action = chunk.interpolate(frac)
                break
            if not chunk.actions:
                self._current_chunk = None
                continue
            skipped = chunk.discard_elapsed(elapsed_index=elapsed_index)
            self._skipped_actions += skipped
            if chunk.actions:
                buffered = len(chunk.actions)
                chunk.pop()
                selected_action = chunk.interpolate(frac)
                break
            self._expired_chunks += 1
            self.last_error = "Dropped expired policy chunk; waiting for fresh inference"
            self._current_chunk = None

        if self._current_chunk is not None and self._current_chunk is not previous_chunk:
            if previous_chunk is not None or self._last_prediction is not None:
                self._chunk_switches += 1
            self._begin_chunk_blend()

        # Slower playback can hit the fixed observation-age limit before the
        # chunk empties. Prefetch early enough without relaxing the limit.
        nearing_age_limit = bool(
            self._current_chunk is not None
            and now - self._current_chunk.requested_at
            >= max(0.0, self.max_observation_age_sec - self.refill_actions / CONTROL_HZ)
        )
        if not self._pending and self._next_chunk is None and (
            buffered <= self.refill_actions or nearing_age_limit
        ):
            self._put_latest(self._request_queue, (self._generation, now, self._tick, frame))
            self._pending = True

        if self._current_chunk is None or selected_action is None:
            return None
        selected_action = self._coalesce_gripper_close(selected_action, self._current_chunk)
        self._last_prediction = selected_action
        self._last_prediction_at = time.monotonic()
        return list(selected_action)

    def _coalesce_gripper_close(
        self, action: list[float], chunk: _ActionChunk
    ) -> list[float]:
        """Collapse multi-step incremental closing bursts into one crisp target.

        Demonstrations often tap the gripper closed across 3-6 ticks (e.g.
        91 -> 71 -> 57 -> 47 -> 39 mm). Without coalescing, the 0.5 s gripper
        rate limiter sends only the first partial step (71 mm) and blocks the
        rest until the arm has already begun lifting.
        """
        if self.close_coalesce_lookahead <= 0 or not chunk.actions:
            return action
        current_g = float(action[6])
        if not math.isfinite(current_g):
            return action
        if current_g > self._last_gripper_target - self.gripper_deadband_mm:
            return action
        coalesced = current_g
        for future in list(chunk.actions)[: self.close_coalesce_lookahead]:
            fg = float(future[6])
            if not math.isfinite(fg):
                break
            if fg <= coalesced + 1.0:
                coalesced = min(coalesced, fg)
            else:
                break
        if coalesced < current_g:
            updated = list(action)
            updated[6] = coalesced
            return updated
        return action

    def coordinate_gripper_close(
        self,
        *,
        raw_target: list[float],
        limited_target: list[float],
        anchor: list[float] | None = None,
    ) -> list[float]:
        """Coordinate arm arrival and post-close dwell around major gripper closes.

        1. While in an active post-close dwell, hold arm joints steady so the
           physical Robotiq finishes clamping before lifting.
        2. When a major close is requested while EMA/step-clamping still lags
           behind the policy's target pose, defer closing briefly until the arm
           catches up (bounded by ``close_settle_max_sec``).
        3. Once a major close is dispatched, start ``gripper_close_dwell_sec``
           and invalidate pre-grasp chunks afterward so lifting uses a fresh
           post-close observation.
        """
        now = time.monotonic()
        if self._close_hold_joints is not None and now < self._gripper_close_hold_until:
            return [*self._close_hold_joints, self._last_gripper_target]

        requested = float(limited_target[6])
        if math.isfinite(requested):
            requested = max(GRIPPER_LIMITS_MM[0], min(GRIPPER_LIMITS_MM[1], requested))
        is_major_close = (
            math.isfinite(requested)
            and requested <= self._last_gripper_target - self.gripper_close_threshold_mm
        )
        if is_major_close and self.close_settle_deg > 0.0 and self.close_settle_max_sec > 0.0:
            joint_lag = max(
                abs(float(raw_target[i]) - float(limited_target[i])) for i in range(6)
            )
            if joint_lag > self.close_settle_deg:
                if self._close_defer_started_at is None:
                    self._close_defer_started_at = now
                if now - self._close_defer_started_at < self.close_settle_max_sec:
                    deferred = list(limited_target)
                    deferred[6] = self._last_gripper_target
                    return deferred

        self._close_defer_started_at = None
        prev_gripper = self._last_gripper_target
        applied = self.rate_limit_gripper(limited_target)
        if (
            self.gripper_close_dwell_sec > 0.0
            and self._last_gripper_target <= prev_gripper - self.gripper_close_threshold_mm
        ):
            hold_source = anchor[:6] if anchor is not None and len(anchor) >= 6 else applied[:6]
            self._gripper_close_started_at = now
            self._gripper_close_hold_until = now + self.gripper_close_dwell_sec
            self._close_hold_joints = [float(x) for x in hold_source]
            self._invalidate_chunks_after_dwell = True
            LOGGER.info(
                "Gripper close %.1f -> %.1f mm; holding arm steady for %.2fs",
                prev_gripper,
                self._last_gripper_target,
                self.gripper_close_dwell_sec,
            )
        return applied

    def rate_limit_gripper(self, action: list[float]) -> list[float]:
        target = list(action)
        requested = float(target[6])
        if math.isfinite(requested):
            requested = max(GRIPPER_LIMITS_MM[0], min(GRIPPER_LIMITS_MM[1], requested))
        now = time.monotonic()
        if (
            abs(requested - self._last_gripper_target) >= self.gripper_deadband_mm
            and now - self._last_gripper_command_at >= self.gripper_min_interval_sec
        ):
            self._last_gripper_target = requested
            self._last_gripper_command_at = now
        target[6] = self._last_gripper_target
        return target

    def _begin_chunk_blend(self) -> None:
        if self.chunk_blend_ticks > 0:
            self._handoff_remaining = self.chunk_blend_ticks
            self._handoff_from = None

    def smooth_joint_action(
        self, action: list[float], previous: list[float] | None = None
    ) -> list[float]:
        """Smooth joint targets with cosine chunk-handoff blending and EMA filtering.

        Gripper targets (index 6) pass through unchanged. Raw inputs are validated
        first so smoothing can never mask out-of-range or non-finite predictions.
        """
        if self._preview_safety is None:
            raise RuntimeError("Preview safety is not initialized")
        target = self._preview_safety.validate_target(action)
        anchor = previous if previous is not None else self._last_applied
        if anchor is None or len(anchor) != 7:
            raise RuntimeError("No previous safe joint command is available")

        blended = list(target)
        if self._handoff_remaining > 0 and self.chunk_blend_ticks > 0:
            if self._handoff_from is None:
                self._handoff_from = [float(anchor[index]) for index in range(6)]
            step_idx = self.chunk_blend_ticks - self._handoff_remaining + 1
            weight = 0.5 * (1.0 - math.cos(math.pi * step_idx / self.chunk_blend_ticks))
            for index in range(6):
                start = self._handoff_from[index]
                blended[index] = start + weight * (target[index] - start)
            self._handoff_remaining -= 1
            if self._handoff_remaining <= 0:
                self._handoff_from = None

        alpha = self.joint_smoothing_alpha
        if alpha < 1.0:
            for index in range(6):
                prev = float(anchor[index])
                blended[index] = prev + alpha * (blended[index] - prev)
        return blended

    def clamp_preview(self, action: list[float]) -> list[float]:
        if self._preview_safety is None:
            raise RuntimeError("Preview safety is not initialized")
        target = self.rate_limit_gripper(action)
        target = self.smooth_joint_action(target)
        target = self.limit_joint_action(target)
        self._preview_safety.note_action(target)
        applied = self._preview_safety.step_toward(target)
        self._last_applied = list(applied)
        return list(applied)

    def limit_joint_action(
        self, action: list[float], previous: list[float] | None = None
    ) -> list[float]:
        """Apply an additional reduction-only per-tick limit to joint targets."""
        if self._preview_safety is None:
            raise RuntimeError("Preview safety is not initialized")
        # Validate before limiting, so an invalid model target cannot be hidden
        # by a small step. The robot's own safety checks still run afterwards.
        target = self._preview_safety.validate_target(action)
        anchor = previous if previous is not None else self._last_applied
        if anchor is None or len(anchor) != 7:
            raise RuntimeError("No previous safe joint command is available")
        max_step = self._max_joint_step_deg * self.joint_speed
        for index in range(6):
            delta = target[index] - float(anchor[index])
            target[index] = float(anchor[index]) + max(-max_step, min(max_step, delta))
        return target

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
            "warmed_up": self._warmed_up,
            "warmup_duration_sec": self._warmup_duration_sec,
            "active": self.active,
            "mode": self.mode,
            "job_name": self.job_name,
            "checkpoint": self.checkpoint,
            "dataset_root": self.dataset_root,
            "dataset_repo_id": self.dataset_repo_id,
            "task": self.task,
            "device": self.device,
            "chunk_actions": self.chunk_actions,
            "policy_speed": self.policy_speed,
            "joint_speed": self.joint_speed,
            "joint_smoothing_alpha": self.joint_smoothing_alpha,
            "chunk_blend_ticks": self.chunk_blend_ticks,
            "chunk_switches": self._chunk_switches,
            "actions_buffered": len(self._current_chunk.actions) if self._current_chunk is not None else 0,
            "actions_skipped": self._skipped_actions,
            "chunks_expired": self._expired_chunks,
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

    @staticmethod
    def _smooth_chunk_joints(actions: list[list[float]]) -> list[list[float]]:
        """Zero-phase 5-tap smoothing of predicted j1..j6 within one chunk.

        Removes high-frequency flow-matching jitter (+/-1-2 deg tick-to-tick)
        without adding causal phase lag. Gripper targets (index 6) are untouched.
        """
        n = len(actions)
        if n < 3:
            return [list(step) for step in actions]
        weights = (0.1, 0.2, 0.4, 0.2, 0.1)
        smoothed: list[list[float]] = []
        for idx in range(n):
            row = list(actions[idx])
            for joint in range(6):
                acc = 0.0
                for offset, weight in zip((-2, -1, 0, 1, 2), weights):
                    clamped_idx = min(n - 1, max(0, idx + offset))
                    acc += weight * float(actions[clamped_idx][joint])
                row[joint] = acc
            smoothed.append(row)
        return smoothed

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
            generation, requested_at, requested_tick, frame = item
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
                actions = self._smooth_chunk_joints(actions)
                result = (generation, requested_at, requested_tick, time.monotonic(), actions, None)
            except BaseException as exc:
                result = (generation, requested_at, requested_tick, time.monotonic(), [], exc)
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
