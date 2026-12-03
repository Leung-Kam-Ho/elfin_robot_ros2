#!/usr/bin/env python3
"""Measure the 15 Hz Elfin5 observation/action loop and camera freshness.

Read-only observation and safety validation are the default. Use --hold-servo
to run actual (measured-pose hold) SendAction ticks, and --exercise-gripper to
explicitly open/close the physical gripper after the arm stream is stopped.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elfin5_vla_bridge.rates import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CONTROL_HZ,
    CONTROL_PERIOD_SEC,
)
from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import JOINT_NAMES
from elfin5_vla_bridge.robot.safety import JOINT_NAMES


def _confirm(prompt: str, expected: str) -> bool:
    return input(f"{prompt}\nType {expected!r} to continue: ").strip() == expected


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be positive and finite")
    return seconds


def _loop(robot: Elfin5Robot, duration_sec: float, hold_servo: bool) -> dict:
    period = CONTROL_PERIOD_SEC
    timestamps = []
    camera_start = robot.get_camera_status()
    start = time.monotonic()
    deadline = start
    shape_errors = []

    while time.monotonic() - start < duration_sec:
        now = time.monotonic()
        timestamps.append(now)
        observation = robot.get_observation()
        state = robot.state_vector(observation)
        if len(state) != 7 or not all(math.isfinite(value) for value in state):
            shape_errors.append("observation.state must contain seven finite values")
        safe_target = robot.safety.validate_target(state)

        for name in ("top", "wrist"):
            image = observation.get(name)
            if image is not None:
                if tuple(image.shape) != (CAMERA_HEIGHT, CAMERA_WIDTH, 3):
                    shape_errors.append(f"{name} shape={getattr(image, 'shape', None)}")
                if str(image.dtype) != "uint8":
                    shape_errors.append(f"{name} dtype={getattr(image, 'dtype', None)}")

        if hold_servo:
            robot.send_action(safe_target)
        else:
            # Exercise the same shared range/finite checks and per-tick clamp
            # calculations without sending physical motion commands.
            robot.safety.step_toward(safe_target)

        deadline += period
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        else:
            # Skip missed slots instead of issuing catch-up bursts.
            missed = int((-remaining) // period) + 1
            deadline += missed * period

    end = time.monotonic()
    camera_end = robot.get_camera_status()
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    hz = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    camera_rates = {}
    camera_freshness = {}
    camera_checks = {}
    elapsed = max(end - start, 1e-9)
    for name in ("top", "wrist"):
        before = camera_start[name]
        after = camera_end[name]
        camera_rates[name] = max(0, after["frames"] - before["frames"]) / elapsed
        camera_freshness[name] = {
            "running": after["running"],
            "last_frame_age_sec": after["last_frame_age_sec"],
            "last_error": after["last_error"],
        }
        camera_checks[name] = (
            after["running"]
            and camera_rates[name] >= CAMERA_FPS * 0.75
            and after["last_frame_age_sec"] is not None
            and after["last_frame_age_sec"] <= 3.0 / CAMERA_FPS
        )
    loop_ok = abs(hz - CONTROL_HZ) <= CONTROL_HZ * 0.2
    return {
        "samples": len(timestamps),
        "elapsed_sec": elapsed,
        "loop_hz": hz,
        "mean_period_ms": statistics.fmean(deltas) * 1000 if deltas else 0.0,
        "max_period_ms": max(deltas) * 1000 if deltas else 0.0,
        "camera_fps": camera_rates,
        "camera_status": camera_freshness,
        "camera_checks": camera_checks,
        "loop_ok": loop_ok,
        "shape_errors": shape_errors,
    }


def _exercise_gripper(robot: Elfin5Robot) -> None:
    if not robot.gripper_allowed:
        raise PermissionError(
            "Set ELFIN_SERVO_ALLOW_GRIPPER=true before --exercise-gripper"
        )
    if robot.streaming:
        robot.stop(latch=False)
    if not _confirm(
        "The gripper will open fully (140 mm) and then close (0 mm). Clear its workspace.",
        "OPEN-CLOSE",
    ):
        print("Skipped gripper exercise")
        return

    for target_mm in (140.0, 0.0):
        started = time.monotonic()
        robot.command_gripper_position_mm(target_mm)
        ack_sec = time.monotonic() - started
        deadline = time.monotonic() + 15.0
        moving = robot.read_gripper_moving()
        while moving and time.monotonic() < deadline:
            time.sleep(0.1)
            moving = robot.read_gripper_moving()
        print(
            "gripper target={:.0f} mm, TCP ack={:.3f}s, stopped={}, fake_feedback={:.3f}".format(
                target_mm,
                ack_sec,
                not moving,
                robot.gripper.get_state(),
            )
        )
        if moving:
            raise TimeoutError("Robotiq still reports moving after 15 seconds")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=_positive_seconds, default=10.0)
    parser.add_argument(
        "--hold-servo",
        action="store_true",
        help="send 15 Hz measured-pose hold targets through Elfin5Robot.send_action",
    )
    parser.add_argument(
        "--exercise-gripper",
        action="store_true",
        help="after the loop, explicitly test full-open/full-close TCP commands",
    )
    args = parser.parse_args()

    robot = Elfin5Robot.from_env()
    if args.hold_servo and not robot.motion_allowed:
        raise PermissionError("Set ELFIN_SERVO_ALLOW_MOTION=true before --hold-servo")
    if args.exercise_gripper and not robot.gripper_allowed:
        raise PermissionError(
            "Set ELFIN_SERVO_ALLOW_GRIPPER=true before --exercise-gripper"
        )
    try:
        robot.connect()
        if args.hold_servo:
            if not _confirm(
                "ServoJ will stream the currently measured pose as a hold target.",
                "HOLD",
            ):
                return 1
            robot.start_streaming()

        report = _loop(robot, args.seconds, args.hold_servo)
        print("requested_hz={:.1f} actual_hz={:.2f}".format(CONTROL_HZ, report["loop_hz"]))
        print("mean_period_ms={:.1f} max_period_ms={:.1f}".format(report["mean_period_ms"], report["max_period_ms"]))
        print("camera_fps={}".format(report["camera_fps"]))
        print("camera_target_fps={}".format(CAMERA_FPS))
        print("camera_status={}".format(report["camera_status"]))
        print("shape_errors={}".format(report["shape_errors"]))
        print("loop_ok={} camera_checks={}".format(report["loop_ok"], report["camera_checks"]))
        telemetry = robot.get_telemetry()
        print("observed_state={}".format(robot.state_vector({
            **{name: value for name, value in zip(JOINT_NAMES, telemetry["joints_deg"])},
            "gripper_pos_mm": telemetry["gripper_target_mm"][0],
        })))
        print("fake_gripper_feedback_normalized={:.3f}".format(telemetry["gripper_state"][0]))
        print("live_camera_status={}".format(robot.get_camera_status()))

        if args.exercise_gripper:
            _exercise_gripper(robot)
        return int(
            not report["loop_ok"]
            or bool(report["shape_errors"])
            or not all(report["camera_checks"].values())
        )
    finally:
        if robot.streaming:
            robot.stop(latch=True)
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
