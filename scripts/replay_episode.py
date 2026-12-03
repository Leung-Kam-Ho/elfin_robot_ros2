#!/usr/bin/env python3
"""Safely replay one LeRobot pilot episode through Elfin5Robot at 15 Hz."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elfin5_vla_bridge.rates import CAMERA_HEIGHT, CAMERA_WIDTH, CONTROL_HZ, CONTROL_PERIOD_SEC
from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot


def _vector(value: Any, label: str) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    result = [float(item) for item in value]
    if len(result) != 7 or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} must be a seven-element finite vector")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="LeRobot dataset repo id")
    parser.add_argument("--root", type=Path, help="Local dataset root")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()

    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise SystemExit(
            "Install LeRobot in this environment (see the bridge README) to replay datasets"
        ) from exc

    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=args.root,
        episodes=[args.episode],
        return_uint8=True,
    )
    if dataset.fps != CONTROL_HZ:
        raise ValueError(f"Pilot dataset is {dataset.fps} FPS, expected {CONTROL_HZ:g} FPS")
    required_features = {
        "action",
        "observation.state",
        "observation.images.top",
        "observation.images.wrist",
    }
    missing = required_features - set(dataset.features)
    if missing:
        raise ValueError(f"Dataset is missing required features: {sorted(missing)}")
    for camera in ("top", "wrist"):
        shape = tuple(dataset.features[f"observation.images.{camera}"]["shape"])
        if shape != (CAMERA_HEIGHT, CAMERA_WIDTH, 3):
            raise ValueError(f"{camera} feature shape is {shape}, expected (480, 640, 3)")
    if len(dataset) == 0:
        raise ValueError("Selected pilot episode contains no frames")

    robot = Elfin5Robot.from_env()
    if not robot.motion_allowed:
        raise PermissionError("Set ELFIN_SERVO_ALLOW_MOTION=true before physical replay")
    try:
        robot.connect()
        robot.state_vector(robot.get_observation())
        print("Replay target is a real arm motion; verify the cell and E-stop.")
        if input("Type REPLAY to continue: ").strip() != "REPLAY":
            return 1
        robot.start_streaming()

        start = time.monotonic()
        next_tick = start
        overruns = 0
        max_safety_delta = 0.0
        previous_timestamp = None
        for index in range(len(dataset)):
            sample = dataset[index]
            # Validate both recorded proprioception and the frame images so
            # replay doubles as an observation/action alignment check.
            state = _vector(sample["observation.state"], "observation.state")
            action = _vector(sample["action"], "action")
            timestamp = sample.get("timestamp")
            if timestamp is not None:
                if hasattr(timestamp, "item"):
                    timestamp = timestamp.item()
                timestamp = float(timestamp)
                if previous_timestamp is not None:
                    delta = timestamp - previous_timestamp
                    if not math.isclose(delta, CONTROL_PERIOD_SEC, rel_tol=0.0, abs_tol=0.01):
                        raise ValueError(
                            f"Episode timestamp spacing {delta:.4f}s is not aligned to 15 Hz"
                        )
                previous_timestamp = timestamp
            for camera in ("top", "wrist"):
                image = sample[f"observation.images.{camera}"]
                shape = tuple(image.shape)
                if shape not in (
                    (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
                    (3, CAMERA_HEIGHT, CAMERA_WIDTH),
                ):
                    raise ValueError(f"Decoded {camera} frame has unexpected shape {shape}")
                if not str(image.dtype).lower().endswith("uint8"):
                    raise ValueError(f"Decoded {camera} frame dtype is {image.dtype}, expected uint8")

            applied = robot.send_action(action)
            max_safety_delta = max(
                max_safety_delta,
                *(abs(requested - sent) for requested, sent in zip(action, applied)),
            )
            next_tick += CONTROL_PERIOD_SEC
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                overruns += 1
                # Do not burst catch-up commands: retain the recorded order and
                # let safety.py clamp every command actually sent.
                next_tick = time.monotonic()

        elapsed = time.monotonic() - start
        replay_hz = len(dataset) / elapsed if elapsed > 0 else 0.0
        print(
            "episode={} frames={} requested_hz={} actual_hz={:.2f} overruns={} max_safety_clamp={:.3f}".format(
                args.episode,
                len(dataset),
                CONTROL_HZ,
                replay_hz,
                overruns,
                max_safety_delta,
            )
        )
        print("final_replayed_gripper_target_mm={:.1f}".format(action[6]))
        final_observation = robot.get_observation()
        print("final_robot_state={}".format(robot.state_vector(final_observation)))
        print("live_camera_status={}".format(robot.get_camera_status()))
        return 0
    finally:
        if robot.streaming:
            robot.stop(latch=True)
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
