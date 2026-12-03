#!/usr/bin/env python3
"""Dry-run or run SmolVLA on Elfin5 with a non-blocking 15 Hz safety loop.

Without ``--enable-motion`` this script connects read-only, predicts actions,
applies the local safety limiter in software, and logs predicted/clamped/actual
vectors without starting ServoJ. Live mode additionally requires the repository
ELFIN_SERVO_ALLOW_MOTION and ELFIN_SERVO_ALLOW_GRIPPER gates and an interactive
confirmation. Every live command is sent only through Elfin5Robot.send_action.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import select
import sys
import threading
import time
import tty
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


FPS = 15
ACTION_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm")
CAMERA_RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def _infer_repo_id(root: Path, supplied: str | None) -> str:
    if supplied:
        return supplied
    name = root.name
    if re.fullmatch(r"\d{8}_\d{6}_\d+", name):
        return f"local/elfin5-web-{name}"
    if name == "elfin5-yellow-merged":
        return "local/elfin5-yellow-merged"
    if name == "elfin5-pilot":
        return "local/elfin5-pilot"
    raise ValueError("Pass --dataset-repo-id for this dataset root")


def _validate_dataset_metadata(metadata: Any) -> dict:
    info = metadata.info
    if info.get("fps") != FPS:
        raise ValueError(f"This runner requires dataset metadata at {FPS} FPS, got {info.get('fps')}")
    features = metadata.features
    expected_names = list(ACTION_NAMES)
    for key in ("action", "observation.state"):
        feature = features.get(key, {})
        if feature.get("dtype") != "float32" or tuple(feature.get("shape", ())) != (7,):
            raise ValueError(f"{key} must have dtype float32 and shape [7]")
        if feature.get("names") != expected_names:
            raise ValueError(f"Unexpected {key} ordering: {feature.get('names')}")
    for key in ("observation.images.top", "observation.images.wrist"):
        feature = features.get(key, {})
        if tuple(feature.get("shape", ())) != (480, 640, 3):
            raise ValueError(f"{key} must be 640x480 RGB")
        if feature.get("info", {}).get("video.fps", FPS) != FPS:
            raise ValueError(f"{key} video metadata must be {FPS} FPS")
    return features


def _load_policy(checkpoint: str, dataset_root: Path, repo_id: str, device: str, task: str):
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.processor import rename_stats

    meta = LeRobotDatasetMetadata(repo_id=repo_id, root=dataset_root)
    dataset_features = _validate_dataset_metadata(meta)
    checkpoint_path = Path(checkpoint).expanduser()
    checkpoint_value: str | Path = checkpoint_path.resolve() if checkpoint_path.exists() else checkpoint

    policy_config = PreTrainedConfig.from_pretrained(checkpoint_value)
    if policy_config.type != "smolvla":
        raise ValueError(f"Expected a SmolVLA checkpoint, found policy type {policy_config.type!r}")
    policy_config.device = device
    policy_config.pretrained_path = checkpoint_value
    policy = make_policy(
        policy_config,
        ds_meta=meta,
        rename_map=CAMERA_RENAME_MAP,
        pretrained_path=checkpoint_value,
    )
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=checkpoint_value,
        pretrained_revision=policy_config.pretrained_revision,
        dataset_stats=rename_stats(meta.stats, CAMERA_RENAME_MAP),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": CAMERA_RENAME_MAP},
        },
    )
    ordered_action_keys = list(dataset_features["action"]["names"])
    engine = SyncInferenceEngine(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        dataset_features=dataset_features,
        ordered_action_keys=ordered_action_keys,
        task=task,
        device=device,
        robot_type="elfin5",
    )
    # Keep torch imported here to make the selected device visible to startup logs.
    print(f"Loaded {policy_config.type} on {device}; CUDA available={torch.cuda.is_available()}")
    return meta, dataset_features, policy, engine


def _make_observation_frame(observation: dict[str, Any], dataset_features: dict) -> dict:
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame

    for name in ("top", "wrist"):
        image = observation.get(name)
        if image is None:
            raise RuntimeError(f"Camera {name!r} has no frame")
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.shape != (480, 640, 3):
            raise RuntimeError(f"Camera {name!r} must be RGB uint8 (480, 640, 3)")
        observation[name] = array.copy()
    return build_dataset_frame(dataset_features, observation, prefix=OBS_STR)


def _action_vector(action_tensor: Any, dataset_features: dict) -> list[float]:
    import torch
    from lerobot.policies import make_robot_action

    if not isinstance(action_tensor, torch.Tensor):
        raise TypeError(f"Expected tensor action from LeRobot, got {type(action_tensor).__name__}")
    tensor = action_tensor.unsqueeze(0) if action_tensor.ndim == 1 else action_tensor
    action_dict = make_robot_action(tensor, dataset_features)
    if set(action_dict) != set(ACTION_NAMES):
        raise ValueError(f"Model output features mismatch: {sorted(action_dict)}")
    vector = [float(action_dict[name]) for name in ACTION_NAMES]
    if len(vector) != 7 or not all(math.isfinite(value) for value in vector):
        raise ValueError("Model produced an invalid 7-D action")
    return vector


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


def _inference_worker(
    requests: queue.Queue,
    results: queue.Queue,
    stop_event: threading.Event,
    engine: Any,
    policy: Any,
    features: dict,
    chunk_actions: int,
) -> None:
    """Produce a bounded chunk away from the 15 Hz robot-control thread."""
    while not stop_event.is_set():
        try:
            request = requests.get(timeout=0.1)
        except queue.Empty:
            continue
        if request is None:
            return
        requested_at, obs_frame = request
        try:
            actions = []
            for _ in range(chunk_actions):
                if stop_event.is_set():
                    break
                action = engine.get_action(obs_frame)
                if action is None:
                    break
                actions.append(_action_vector(action, features))
            # SmolVLA may have predicted a longer chunk. Drop its unused tail so
            # the next request is conditioned on a fresh camera/state snapshot.
            policy.drop_queued_actions()
            result = (requested_at, time.monotonic(), actions, None)
        except BaseException as exc:
            result = (requested_at, time.monotonic(), [], exc)
        while not stop_event.is_set():
            try:
                results.put(result, timeout=0.1)
                break
            except queue.Full:
                continue


@contextmanager
def _space_abort_key(enabled: bool):
    """Install a nonblocking TTY key check for Space/Esc and restore terminal state."""
    if not enabled:
        yield lambda: False
        return
    if not sys.stdin.isatty():
        raise RuntimeError("Live mode requires an interactive TTY for the Space/Esc abort key")

    import termios

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    def pressed() -> bool:
        ready, _, _ = select.select([fd], [], [], 0)
        if not ready:
            return False
        key = os.read(fd, 1)
        return key in (b" ", b"\x1b")

    try:
        yield pressed
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _log_row(stream, row: dict) -> None:
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    stream.flush()


def _run(args: argparse.Namespace) -> int:
    from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    repo_id = _infer_repo_id(dataset_root, args.dataset_repo_id)
    metadata, dataset_features, policy, engine = _load_policy(
        args.checkpoint, dataset_root, repo_id, args.device, args.task
    )
    del metadata

    robot = Elfin5Robot.from_env()
    if args.enable_motion:
        if not robot.motion_allowed:
            raise PermissionError("Live motion requires ELFIN_SERVO_ALLOW_MOTION=true in .env or the shell")
        if not robot.gripper.hardware_enabled:
            raise PermissionError("Live 7-D control requires ELFIN_SERVO_ALLOW_GRIPPER=true")
        if not sys.stdin.isatty():
            raise RuntimeError("Live mode requires an interactive terminal")
        print("LIVE MODE: verify the workcell and E-stop; type LIVE to start ServoJ.")
        if input("Confirm live motion: ").strip() != "LIVE":
            raise PermissionError("Live motion was not confirmed")

    requests: queue.Queue = queue.Queue(maxsize=1)
    results: queue.Queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_inference_worker,
        args=(requests, results, stop_event, engine, policy, dataset_features, args.chunk_actions),
        name="smolvla-inference",
        daemon=True,
    )
    worker.start()

    output_path = Path(args.log_file).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    live = bool(args.enable_motion)
    current_chunk: deque[list[float]] = deque()
    next_chunk: deque[list[float]] | None = None
    inference_pending = False
    last_applied: list[float] | None = None
    last_policy_action_at: float | None = None
    last_tick_at: float | None = None
    started_at = time.monotonic()
    live_started_at: float | None = None
    period = 1.0 / FPS
    driver_connected = False

    try:
        driver_connected = True
        robot.connect()
        camera_deadline = time.monotonic() + 5.0
        while time.monotonic() < camera_deadline:
            status = robot.get_camera_status()
            if all(status[name]["frames"] > 0 for name in ("top", "wrist")):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Both cameras must provide frames before rollout")

        initial = robot.state_vector(robot.get_observation())
        last_applied = list(initial)
        if live:
            robot.start_streaming(mode="joint")
            last_tick_at = time.monotonic()
            live_started_at = last_tick_at
            print("ServoJ active at 15 Hz. Press Space/Esc or Ctrl+C to stop; use the physical E-stop for emergencies.")
        else:
            print("DRY RUN: robot is connected read-only; no ServoJ or physical action commands will be sent.")
        print(f"JSONL action log: {output_path.resolve()}")

        with output_path.open("a", buffering=1) as log, _space_abort_key(live) as abort_pressed:
            while args.duration_sec <= 0 or time.monotonic() - started_at < args.duration_sec:
                cycle_started = time.monotonic()
                if abort_pressed():
                    print("Space/Esc abort requested")
                    break

                observation = robot.get_observation()
                actual = robot.state_vector(observation)
                obs_frame = _make_observation_frame(observation, dataset_features)

                try:
                    while True:
                        req_at, done_at, actions, error = results.get_nowait()
                        inference_pending = False
                        if error is not None:
                            raise RuntimeError(f"Inference worker failed: {error}") from error
                        if done_at - req_at > args.max_observation_age_sec:
                            print(f"Discarded stale action chunk ({done_at - req_at:.2f}s old)")
                            continue
                        if actions:
                            if current_chunk:
                                next_chunk = deque(actions)
                            else:
                                current_chunk = deque(actions)
                        break
                except queue.Empty:
                    pass

                if not current_chunk and next_chunk is not None:
                    current_chunk, next_chunk = next_chunk, None

                if (
                    not inference_pending
                    and next_chunk is None
                    and len(current_chunk) <= args.refill_actions
                ):
                    _put_latest(requests, (time.monotonic(), obs_frame))
                    inference_pending = True

                predicted = current_chunk.popleft() if current_chunk else None
                source = "policy" if predicted is not None else "hold"
                now = time.monotonic()
                if predicted is not None:
                    last_policy_action_at = now
                elif live:
                    reference = last_policy_action_at or live_started_at or now
                    if now - reference > args.max_hold_sec:
                        raise TimeoutError(
                            f"No fresh policy action for {now - reference:.2f}s; aborting live rollout"
                        )
                target = list(predicted) if predicted is not None else list(last_applied)

                if last_tick_at is not None and now - last_tick_at > robot.safety.watchdog_sec:
                    raise TimeoutError(
                        f"15 Hz loop missed the {robot.safety.watchdog_sec:.3f}s safety watchdog"
                    )
                if live:
                    applied = robot.send_action(target)
                else:
                    robot.safety.note_action(target)
                    applied = robot.safety.step_toward(target)
                last_applied = list(applied)
                last_tick_at = time.monotonic()

                row = {
                    "time_monotonic": last_tick_at,
                    "source": source,
                    "predicted": predicted,
                    "clamped": applied,
                    "actual_before_action": actual,
                    "units": "j1..j6 degrees; gripper mm",
                    "live": live,
                }
                _log_row(log, row)
                print(
                    f"{source:6s} predicted={predicted if predicted is not None else '-'} "
                    f"clamped={applied} actual={actual}"
                )

                if last_tick_at - cycle_started < period:
                    time.sleep(period - (last_tick_at - cycle_started))
    except KeyboardInterrupt:
        print("Ctrl+C abort requested")
    except Exception:
        if live and robot.streaming:
            try:
                robot.stop(latch=True)
            except Exception:
                pass
        raise
    finally:
        stop_event.set()
        _put_latest(requests, None)
        worker.join(timeout=1.0)
        if driver_connected:
            try:
                if live and robot.streaming:
                    robot.stop(latch=True)
            finally:
                robot.disconnect()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="SmolVLA pretrained_model checkpoint directory or Hub ID")
    parser.add_argument("--dataset-root", default=os.environ.get("DATASET_ROOT"), help="Local dataset root used for processor statistics")
    parser.add_argument("--dataset-repo-id", default=os.environ.get("DATASET_REPO_ID"))
    parser.add_argument("--task", required=True, help="Task instruction matching the training data")
    parser.add_argument("--device", default="cuda", help="Inference device (cuda or cpu)")
    parser.add_argument("--chunk-actions", type=int, default=16, help="How many cached actions to execute per inference request")
    parser.add_argument("--refill-actions", type=int, default=6, help="Request the next chunk when this many actions remain")
    parser.add_argument("--max-observation-age-sec", type=float, default=2.0)
    parser.add_argument("--max-hold-sec", type=float, default=3.0, help="Live-mode abort if fresh policy actions stop arriving")
    parser.add_argument("--duration-sec", type=float, default=30.0, help="Default bounded run; set 0 for unlimited")
    parser.add_argument("--log-file", default="outputs/rollout_logs/smolvla_elfin5.jsonl")
    parser.add_argument("--enable-motion", action="store_true", help="Allow physical ServoJ after env gates and LIVE confirmation")
    args = parser.parse_args()
    if not args.dataset_root:
        parser.error("--dataset-root (or DATASET_ROOT) is required for checkpoint statistics")
    if args.chunk_actions < 1 or args.refill_actions < 0 or args.refill_actions >= args.chunk_actions:
        parser.error("Require chunk-actions >= 1 and 0 <= refill-actions < chunk-actions")
    if args.duration_sec < 0 or args.max_observation_age_sec <= 0 or args.max_hold_sec <= 0:
        parser.error("durations and age limits must be positive (duration-sec may be 0 for unlimited)")
    try:
        return _run(args)
    except Exception as exc:
        print(f"Rollout aborted: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
