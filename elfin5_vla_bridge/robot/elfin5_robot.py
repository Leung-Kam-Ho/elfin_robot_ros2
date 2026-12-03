"""LeRobot-shaped Elfin5 driver, independent of any web framework."""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Optional, Sequence

from .camera_stub import CameraStub
from .gripper_stub import GripperStub
from .safety import JOINT_NAMES, SafetyController, SafetyError
from .transport import ElfinTcpTransport


class Elfin5Robot:
    """Robot API with absolute `[j1..j6, gripper]` targets.

    Joint units are degrees at this API. The absolute gripper command is in
    millimetres (0=closed, 140=fully open), while its fake feedback is binary
    (0=closed/not open, 1=fully open). The TCP driver also uses degrees; ROS
    JointState is converted to radians only when that existing adapter publishes
    it. `send_action` takes absolute targets, not deltas.
    """

    name = "elfin5"
    action_features = {
        "dtype": "float32",
        "shape": (7,),
        "names": [*JOINT_NAMES, "gripper_position_mm"],
    }
    observation_features = {
        "joints_deg": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        "gripper_state": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["gripper_open"],
        },
    }

    @classmethod
    def from_env(cls) -> "Elfin5Robot":
        """Build the TCP-backed driver from environment configuration.

        Kept in the robot layer so web routes do not need to know about the
        concrete transport or protocol configuration.
        """

        def positive_float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            value = default if raw is None or raw == "" else float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            return value

        def integer(name: str, default: int) -> int:
            raw = os.environ.get(name)
            return default if raw is None or raw == "" else int(raw)

        motion_allowed = os.environ.get("ELFIN_SERVO_ALLOW_MOTION", "false").lower() in (
            "1", "true", "yes", "on"
        )
        gripper_allowed = os.environ.get(
            "ELFIN_SERVO_ALLOW_GRIPPER", "false"
        ).lower() in ("1", "true", "yes", "on")
        return cls(
            transport=ElfinTcpTransport(
                host=os.environ.get("ELFIN_TCP_ROBOT_IP", "192.168.1.63"),
                port=integer("ELFIN_TCP_ROBOT_PORT", 10003),
                robot_id=integer("ELFIN_TCP_ROBOT_ID", 0),
                connect_timeout=positive_float("ELFIN_TCP_CONNECT_TIMEOUT_SEC", 3.0),
                response_timeout=positive_float("ELFIN_TCP_RESPONSE_TIMEOUT_SEC", 0.25),
            ),
            safety=SafetyController(
                max_joint_step_deg=positive_float("ELFIN_SERVO_MAX_STEP_DEG", 1.0),
                watchdog_sec=positive_float("ELFIN_SERVO_WATCHDOG_SEC", 0.15),
            ),
            camera=CameraStub.from_env(),
            gripper_allowed=gripper_allowed,
            motion_allowed=motion_allowed,
            stream_hz=positive_float("ELFIN_SERVO_HZ", 25.0),
        )

    def __init__(
        self,
        transport: Optional[ElfinTcpTransport] = None,
        safety: Optional[SafetyController] = None,
        camera: Optional[CameraStub] = None,
        gripper: Optional[GripperStub] = None,
        motion_allowed: bool = False,
        gripper_allowed: bool = False,
        stream_hz: float = 25.0,
    ) -> None:
        if not math.isfinite(float(stream_hz)) or not 20.0 <= float(stream_hz) <= 30.0:
            raise ValueError("stream_hz must be between 20 and 30 Hz")
        self.transport = transport or ElfinTcpTransport()
        self.safety = safety or SafetyController()
        self.camera = camera or CameraStub()
        self.gripper_allowed = bool(gripper_allowed)
        gripper_command = (
            self.transport.send_gripper_position_mm if self.gripper_allowed else None
        )
        self.gripper = gripper or GripperStub(command_callback=gripper_command)
        self.motion_allowed = bool(motion_allowed)
        self.stream_hz = float(stream_hz)
        self.connected = False
        self.streaming = False
        self._last_joint_deg: list[float] | None = None
        self._last_action: list[float] | None = None
        self._target_action: list[float] | None = None
        self._motion_lock = threading.RLock()

    def connect(self, calibrate: bool = False) -> dict[str, Any]:
        """Connect and read state only; this never starts motion or enables servos."""
        del calibrate  # LeRobot API compatibility; this driver has no calibration step.
        if self.connected:
            return self.get_observation()
        self.transport.connect()
        self.camera.connect()
        self.gripper.connect()
        self._last_joint_deg = self.transport.read_joint_positions_deg()
        self._last_action = self.safety.initialize(self._last_joint_deg)
        self._target_action = list(self._last_action)
        self.connected = True
        return self.get_observation()

    def get_observation(self) -> dict[str, Any]:
        self._require_connected()
        observation = self.get_telemetry()
        observation["cameras"] = {
            name: self.camera.read(name).rgb for name in self.camera.camera_names
        }
        return observation

    def get_telemetry(self) -> dict[str, Any]:
        """Return lightweight robot telemetry without copying camera images."""
        self._require_connected()
        self._last_joint_deg = self.transport.read_joint_positions_deg()
        return {
            "joints_deg": list(self._last_joint_deg),
            "gripper_state": [self.gripper.get_state()],
            "gripper_target_mm": [self.gripper.get_target_mm()],
            "joint_names": list(JOINT_NAMES),
            "units": {
                "joints": "degrees",
                "gripper_command": "millimetres (0=closed, 140=fully open)",
                "gripper_feedback": "binary (0=closed/not open, 1=fully open)",
            },
        }

    def get_camera_status(self) -> dict[str, dict]:
        return self.camera.status()

    def get_gripper_status(self) -> dict[str, Any]:
        return self.gripper.status()

    def camera_mjpeg_frames(self, name: str):
        """Yield encoded preview frames through the camera interface."""
        return self.camera.mjpeg_frames(name)

    def start_streaming(self) -> None:
        with self._motion_lock:
            self._require_connected()
            if not self.motion_allowed:
                raise PermissionError(
                    "Motion is disabled. Set ELFIN_SERVO_ALLOW_MOTION=true after "
                    "physical safety checks."
                )
            if self.safety.estop_latched:
                raise SafetyError("Software stop is latched")
            if self.streaming:
                return
            try:
                self.transport.start_servo(
                    period_sec=1.0 / self.stream_hz, lookahead_sec=0.1
                )
                # Seed the online controller with the measured current pose as a hold.
                assert self._last_action is not None
                self.transport.push_servo_j(self._last_action[:6])
                self.safety.note_action(self._last_action)
                self.streaming = True
            except Exception:
                self.stop(latch=True)
                raise

    def set_action_target(self, action: Sequence[float]) -> list[float]:
        """Set an absolute target and refresh the watchdog; send no packet yet."""
        with self._motion_lock:
            self._require_connected()
            if not self.streaming:
                raise RuntimeError("Streaming is not enabled")
            self._target_action = self.safety.note_action(action)
            return list(self._target_action)

    def stream_tick(self) -> list[float]:
        """Send one safety-limited tick toward the latest absolute target."""
        with self._motion_lock:
            self._require_connected()
            if not self.streaming:
                raise RuntimeError("Streaming is not enabled")
            if self.safety.watchdog_expired():
                self.stop(latch=True)
                raise SafetyError("Action watchdog expired; software stop was triggered")
            if self._target_action is None:
                raise SafetyError("No action target is available")
            limited = self.safety.step_toward(self._target_action)
            try:
                self.transport.push_servo_j(limited[:6])
            except Exception:
                self.stop(latch=True)
                raise
            # Stub remains deliberately isolated from physical gripper I/O.
            self.gripper.send_position_mm(limited[6])
            self._last_action = limited
            return list(limited)

    def send_action(self, action: Sequence[float]) -> list[float]:
        """Accept and immediately apply one absolute target `[j1..j6, gripper]`.

        This method does not accept a delta. Each invocation applies at most one
        shared safety-limited step, suitable for LeRobot's action call pattern.
        """
        self.set_action_target(action)
        return self.stream_tick()

    def stop(self, latch: bool = True) -> None:
        """Request a best-effort software stop; not a substitute for hardware E-stop."""
        with self._motion_lock:
            if latch:
                self.safety.latch_estop()
            if self.connected:
                try:
                    self.transport.stop()
                finally:
                    self.streaming = False

    def reset_stop(self) -> None:
        if self.streaming:
            raise RuntimeError("Stop/reset is only allowed when not streaming")
        self.safety.reset_estop()

    def disconnect(self) -> None:
        try:
            if self.streaming:
                self.stop(latch=True)
        finally:
            self.camera.disconnect()
            self.gripper.disconnect()
            self.transport.disconnect()
            self.connected = False
            self.streaming = False

    def _require_connected(self) -> None:
        if not self.connected:
            raise RuntimeError("Robot is not connected")
