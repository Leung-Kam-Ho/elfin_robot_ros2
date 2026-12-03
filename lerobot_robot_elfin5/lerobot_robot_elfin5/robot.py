"""LeRobot Robot adapter for the reusable Elfin5 bridge."""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from lerobot.robots import Robot

from elfin5_vla_bridge.rates import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CONTROL_HZ,
    DEFAULT_JOINT_STEP_DEG_AT_REFERENCE_HZ,
    DEFAULT_WATCHDOG_SEC,
    REFERENCE_CONTROL_HZ,
)
from elfin5_vla_bridge.robot.camera_stub import CameraStub
from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot as Elfin5Hardware
from elfin5_vla_bridge.robot.safety import JOINT_NAMES, SafetyController
from elfin5_vla_bridge.robot.transport import ElfinTcpTransport

from .config import Elfin5RobotConfig
from .runtime_state import set_latest_state


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "false").strip().lower() in ("1", "true", "yes", "on")


class Elfin5Robot(Robot):
    """LeRobot feature adapter; action units stay degrees and millimetres."""

    config_class = Elfin5RobotConfig
    name = "elfin5"
    control_hz = CONTROL_HZ

    def __init__(self, config: Elfin5RobotConfig):
        super().__init__(config)
        self.config = config
        repo_root = Path(__file__).resolve().parents[2]
        load_dotenv(repo_root / ".env", override=False)

        if not math.isclose(config.control_hz, CONTROL_HZ, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Elfin5 recording/teleop rate is fixed at {CONTROL_HZ:g} Hz")
        motion_allowed = config.allow_motion and _env_enabled("ELFIN_SERVO_ALLOW_MOTION")
        gripper_allowed = config.allow_gripper and _env_enabled("ELFIN_SERVO_ALLOW_GRIPPER")
        reference_step = float(
            os.environ.get(
                "ELFIN_SERVO_MAX_STEP_DEG",
                str(DEFAULT_JOINT_STEP_DEG_AT_REFERENCE_HZ),
            )
        )
        if not math.isfinite(reference_step) or reference_step <= 0:
            raise ValueError("ELFIN_SERVO_MAX_STEP_DEG must be positive and finite")

        self.driver = Elfin5Hardware(
            transport=ElfinTcpTransport(
                host=config.robot_ip,
                port=config.robot_port,
                robot_id=config.controller_robot_id,
                connect_timeout=float(os.environ.get("ELFIN_TCP_CONNECT_TIMEOUT_SEC", "3.0")),
                response_timeout=float(os.environ.get("ELFIN_TCP_RESPONSE_TIMEOUT_SEC", "0.25")),
            ),
            safety=SafetyController(
                max_joint_step_deg=reference_step * REFERENCE_CONTROL_HZ / CONTROL_HZ,
                watchdog_sec=float(
                    os.environ.get("ELFIN_SERVO_WATCHDOG_SEC", str(DEFAULT_WATCHDOG_SEC))
                ),
            ),
            camera=CameraStub(
                devices={
                    "top": config.top_camera_device,
                    "wrist": config.wrist_camera_device,
                },
                width=config.camera_width,
                height=config.camera_height,
                fps=config.camera_fps,
            ),
            motion_allowed=motion_allowed,
            gripper_allowed=gripper_allowed,
            stream_hz=CONTROL_HZ,
        )
        # LeRobot's recorder uses this mapping to allocate image writers.
        self.cameras = self.driver.camera.cameras

    @property
    def is_connected(self) -> bool:
        return self.driver.connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def observation_features(self) -> dict:
        # LeRobot combines the seven float features into observation.state and
        # prefixes the two image features as observation.images.{top,wrist}.
        return dict(self.driver.observation_features)

    @property
    def action_features(self) -> dict:
        # LeRobot combines these ordered float features into the 7-D action.
        return dict(self.driver.action_features)

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if not self.config.allow_motion or not _env_enabled("ELFIN_SERVO_ALLOW_MOTION"):
            raise PermissionError(
                "Enable both --robot.allow_motion=true and "
                "ELFIN_SERVO_ALLOW_MOTION=true before physical recording"
            )
        if not self.config.confirm_motion:
            raise PermissionError("Pass --robot.confirm_motion=true after safety checks")
        if not sys.stdin.isatty():
            raise RuntimeError("Recording requires an interactive terminal confirmation")

        self.driver.connect()
        try:
            observation = self.driver.get_observation()
            set_latest_state(self.driver.state_vector(observation))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                camera_status = self.driver.get_camera_status()
                if all(camera_status[name]["frames"] > 0 for name in ("top", "wrist")):
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(
                    "Both 640x480 RGB cameras must provide frames before recording"
                )

            answer = input(
                "ServoJ will hold the measured pose until teleop input. "
                "Check the cell/E-stop, then type RECORD: "
            )
            if answer.strip() != "RECORD":
                raise PermissionError("Recording motion was not confirmed")
            self.driver.start_streaming()
        except Exception:
            self.driver.disconnect()
            raise

    def calibrate(self) -> None:
        """The TCP position interface does not use a LeRobot calibration file."""

    def configure(self) -> None:
        """Controller setup remains on the pendant/TCP configuration."""

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise ConnectionError("Elfin5 is not connected")
        observation = self.driver.get_observation()
        set_latest_state(self.driver.state_vector(observation))
        return observation

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        if not self.is_connected:
            raise ConnectionError("Elfin5 is not connected")
        vector = [float(action[name]) for name in (*JOINT_NAMES, "gripper_pos_mm")]
        applied = self.driver.send_action(vector)
        return {
            **{name: float(value) for name, value in zip(JOINT_NAMES, applied[:6])},
            "gripper_pos_mm": float(applied[6]),
        }

    def disconnect(self) -> None:
        self.driver.disconnect()
