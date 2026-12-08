"""LeRobot-shaped Elfin5 driver, independent of any web framework."""

from __future__ import annotations

import logging
import math
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from dotenv import load_dotenv

LOGGER = logging.getLogger("uvicorn.error")

from .camera_stub import CameraStub
from .gripper_stub import GripperStub
from .safety import JOINT_NAMES, SafetyController, SafetyError
from .transport import ElfinTcpTransport
from elfin5_vla_bridge.rates import (
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CONTROL_HZ,
    DEFAULT_JOINT_STEP_DEG_AT_REFERENCE_HZ,
    DEFAULT_SERVO_LOOKAHEAD_SEC,
    REFERENCE_CONTROL_HZ,
    DEFAULT_WATCHDOG_SEC,
)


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
        **{joint: float for joint in JOINT_NAMES},
        "gripper_pos_mm": float,
    }
    observation_features = {
        **{joint: float for joint in JOINT_NAMES},
        "gripper_pos_mm": float,
        "top": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
        "wrist": (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
    }

    @classmethod
    def from_env(cls) -> "Elfin5Robot":
        """Build the TCP-backed driver from environment configuration.

        Kept in the robot layer so web routes do not need to know about the
        concrete transport or protocol configuration.
        """

        # uv/ordinary Python processes do not source Compose's .env file. Load
        # this repo's config explicitly; real shell environment values win.
        repo_root = Path(__file__).resolve().parents[2]
        load_dotenv(repo_root / ".env", override=False)

        def positive_float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            value = default if raw is None or raw == "" else float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            return value

        def integer(name: str, default: int) -> int:
            raw = os.environ.get(name)
            return default if raw is None or raw == "" else int(raw)

        stream_hz = positive_float("ELFIN_SERVO_HZ", CONTROL_HZ)
        if not math.isclose(stream_hz, CONTROL_HZ, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"ELFIN_SERVO_HZ is standardized at {CONTROL_HZ:g} Hz")
        reference_step_deg = positive_float(
            "ELFIN_SERVO_MAX_STEP_DEG", DEFAULT_JOINT_STEP_DEG_AT_REFERENCE_HZ
        )
        scaled_step_deg = reference_step_deg * REFERENCE_CONTROL_HZ / CONTROL_HZ

        servo_lookahead_sec = positive_float(
            "ELFIN_SERVO_LOOKAHEAD_SEC", DEFAULT_SERVO_LOOKAHEAD_SEC
        )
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
                max_joint_step_deg=scaled_step_deg,
                watchdog_sec=positive_float("ELFIN_SERVO_WATCHDOG_SEC", DEFAULT_WATCHDOG_SEC),
            ),
            camera=CameraStub.from_env(),
            gripper_allowed=gripper_allowed,
            motion_allowed=motion_allowed,
            stream_hz=stream_hz,
            servo_lookahead_sec=servo_lookahead_sec,
        )

    def __init__(
        self,
        transport: Optional[ElfinTcpTransport] = None,
        safety: Optional[SafetyController] = None,
        camera: Optional[CameraStub] = None,
        gripper: Optional[GripperStub] = None,
        motion_allowed: bool = False,
        gripper_allowed: bool = False,
        stream_hz: float = CONTROL_HZ,
        servo_lookahead_sec: float = DEFAULT_SERVO_LOOKAHEAD_SEC,
    ) -> None:
        if not math.isfinite(float(stream_hz)) or not math.isclose(
            float(stream_hz), CONTROL_HZ, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(f"stream_hz is standardized at {CONTROL_HZ:g} Hz")
        if not math.isfinite(float(servo_lookahead_sec)) or not 0.05 <= float(servo_lookahead_sec) <= 0.2:
            raise ValueError("servo_lookahead_sec must be between 0.05 and 0.2 seconds")
        self.transport = transport or ElfinTcpTransport()
        self.servo_lookahead_sec = float(servo_lookahead_sec)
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
        self.stream_mode: str | None = None
        self._last_joint_deg: list[float] | None = None
        self._last_action: list[float] | None = None
        self._target_action: list[float] | None = None
        self._last_cartesian_action: list[float] | None = None
        self._target_cartesian_action: list[float] | None = None
        self.gripper_retry_cooldown_sec: float = 1.0
        self.gripper_retry_hold_max_sec: float = 2.5
        self._gripper_retry_after: float = 0.0
        self._gripper_retry_started_at: float = 0.0
        self._gripper_retry_target_mm: float | None = None
        self._last_gripper_tx_at: float = 0.0
        self._motion_lock = threading.RLock()

    @property
    def gripper_retry_pending(self) -> bool:
        """True while a timed-out streaming gripper command is awaiting retry."""
        if self._gripper_retry_target_mm is None:
            return False
        if self._gripper_retry_started_at <= 0.0:
            return False
        return (time.monotonic() - self._gripper_retry_started_at) < self.gripper_retry_hold_max_sec

    @property
    def pending_gripper_target_mm(self) -> float | None:
        return self._gripper_retry_target_mm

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
        telemetry = self.get_telemetry()
        observation = {
            joint: float(position)
            for joint, position in zip(JOINT_NAMES, telemetry["joints_deg"])
        }
        observation["gripper_pos_mm"] = float(telemetry["gripper_target_mm"][0])
        for name in self.camera.camera_names:
            observation[name] = self.camera.read(name).rgb
        return observation

    @staticmethod
    def state_vector(observation: dict[str, Any]) -> list[float]:
        """Return `[j1..j6, gripper_pos_mm]` in the documented raw units."""
        return [float(observation[name]) for name in (*JOINT_NAMES, "gripper_pos_mm")]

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
                "gripper_feedback": "normalized position [0, 1]",
            },
        }

    def get_cartesian_pose(self) -> list[float]:
        """Read controller TCP `[X,Y,Z,RX,RY,RZ]` (mm and controller degrees)."""
        self._require_connected()
        return self.transport.read_cartesian_pose_mm_deg()

    def get_camera_status(self) -> dict[str, dict]:
        return self.camera.status()

    def get_gripper_status(self) -> dict[str, Any]:
        return self.gripper.status()

    @property
    def commanded_action(self) -> list[float] | None:
        if self.stream_mode == "cartesian":
            return self.safety.commanded_cartesian_action
        return self.safety.commanded_action

    def command_gripper_position_mm(
        self,
        position_mm: float,
        wait_for_completion: bool = False,
    ) -> dict[str, Any]:
        """Set a gripper target independently of arm ServoJ streaming."""
        self._require_connected()
        if self.streaming and self.gripper.hardware_enabled:
            raise RuntimeError(
                "Stop ServoJ streaming before commanding the physical gripper"
            )
        if self._last_joint_deg is None:
            self._last_joint_deg = self.transport.read_joint_positions_deg()
        self.safety.validate_target([*self._last_joint_deg, float(position_mm)])
        if wait_for_completion and self.gripper.hardware_enabled:
            self.transport.move_gripper_position_mm(position_mm)
            self.gripper.set_command_echo_mm(position_mm)
        else:
            self.gripper.send_position_mm(position_mm)
        return self.gripper.status()

    def check_gripper_ready(self, allow_arm_motion: bool = False) -> None:
        self._require_connected()
        self.transport.check_gripper_ready(allow_arm_motion=allow_arm_motion)

    def read_gripper_moving(self) -> bool:
        """Read Robotiq busy status (not measured position)."""
        self._require_connected()
        return self.transport.read_gripper_moving()

    def camera_mjpeg_frames(self, name: str):
        """Yield encoded preview frames through the camera interface."""
        return self.camera.mjpeg_frames(name)

    def start_streaming(self, mode: str = "joint") -> None:
        with self._motion_lock:
            self._require_connected()
            if mode not in ("joint", "cartesian"):
                raise ValueError("stream mode must be 'joint' or 'cartesian'")
            if not self.motion_allowed:
                raise PermissionError(
                    "Motion is disabled. Set ELFIN_SERVO_ALLOW_MOTION=true after "
                    "physical safety checks."
                )
            if self.safety.estop_latched:
                raise SafetyError("Software stop is latched")
            if self.streaming:
                if self.stream_mode != mode:
                    raise RuntimeError("Stop the current stream before changing control mode")
                return
            try:
                if mode == "joint":
                    self._start_joint_stream()
                else:
                    self._start_cartesian_stream()
                self.streaming = True
                self.stream_mode = mode
            except Exception:
                self.stop(latch=True)
                raise

    def _start_joint_stream(self) -> None:
        self._last_joint_deg = self.transport.read_joint_positions_deg()
        hold_action = self.safety.initialize(self._last_joint_deg)
        hold_action[6] = self.gripper.get_target_mm()
        self.transport.start_servo(
            period_sec=1.0 / self.stream_hz, lookahead_sec=self.servo_lookahead_sec
        )
        self.transport.push_servo_j(hold_action[:6])
        self.safety.note_action(hold_action)
        self._target_action = list(hold_action)
        self._last_action = list(hold_action)

    def _start_cartesian_stream(self) -> None:
        pose = self.transport.read_cartesian_pose_mm_deg()
        gripper_mm = self.gripper.get_target_mm()
        hold_action = self.safety.initialize_cartesian(pose, gripper_mm)
        self.transport.start_servo(
            period_sec=1.0 / self.stream_hz,
            lookahead_sec=self.servo_lookahead_sec,
            mode="cartesian",
        )
        self.transport.push_servo_p(pose)
        self.safety.note_cartesian_action(hold_action)
        self._target_cartesian_action = list(hold_action)
        self._last_cartesian_action = list(hold_action)

    def set_action_target(self, action: Sequence[float]) -> list[float]:
        """Set an absolute target and refresh the watchdog; send no packet yet."""
        with self._motion_lock:
            self._require_connected()
            if not self.streaming:
                raise RuntimeError("Streaming is not enabled")
            if self.stream_mode != "joint":
                raise RuntimeError("Joint send_action requires joint-space streaming")
            target = self.safety.validate_target(action)
            self._target_action = self.safety.note_action(target)
            return list(self._target_action)

    def set_cartesian_action_target(self, action: Sequence[float]) -> list[float]:
        """Set absolute `[x,y,z,rx,ry,rz,gripper_mm]` TCP target values."""
        with self._motion_lock:
            self._require_connected()
            if not self.streaming or self.stream_mode != "cartesian":
                raise RuntimeError("Cartesian targets require Cartesian ServoP streaming")
            self._target_cartesian_action = self.safety.note_cartesian_action(action)
            return list(self._target_cartesian_action)

    def send_cartesian_action(self, action: Sequence[float]) -> list[float]:
        """Apply one Cartesian TCP target, clamped by the Cartesian safety envelope."""
        self.set_cartesian_action_target(action)
        return self.stream_tick()

    def stream_tick(self) -> list[float]:
        """Send one safety-limited tick toward the latest absolute target."""
        with self._motion_lock:
            self._require_connected()
            if not self.streaming:
                raise RuntimeError("Streaming is not enabled")
            if self.safety.watchdog_expired():
                self.stop(latch=True)
                raise SafetyError("Action watchdog expired; software stop was triggered")
            if self.stream_mode == "joint":
                if self._target_action is None:
                    raise SafetyError("No joint action target is available")
                limited = self.safety.step_toward(self._target_action)
                try:
                    self.transport.push_servo_j(limited[:6])
                except Exception as exc:
                    if self._can_recover_servo_1036(exc):
                        LOGGER.warning(
                            "PushServoJ returned 1036 after recent gripper command; "
                            "restarting ServoJ from measured pose"
                        )
                        try:
                            self._restart_servo_from_measured()
                        except Exception:
                            self.stop(latch=True)
                            raise
                        assert self._last_action is not None
                        return list(self._last_action)
                    self.stop(latch=True)
                    raise
                self._dispatch_gripper_in_stream(limited[6])
                self._last_action = limited
                return list(limited)
            if self.stream_mode == "cartesian":
                if self._target_cartesian_action is None:
                    raise SafetyError("No Cartesian action target is available")
                limited = self.safety.step_cartesian_toward(self._target_cartesian_action)
                try:
                    self.transport.push_servo_p(limited[:6])
                except Exception as exc:
                    if self._can_recover_servo_1036(exc):
                        LOGGER.warning(
                            "PushServoP returned 1036 after recent gripper command; "
                            "restarting ServoP from measured pose"
                        )
                        try:
                            self._restart_servo_from_measured()
                        except Exception:
                            self.stop(latch=True)
                            raise
                        assert self._last_cartesian_action is not None
                        return list(self._last_cartesian_action)
                    self.stop(latch=True)
                    raise
                self._dispatch_gripper_in_stream(limited[6])
                self._last_cartesian_action = limited
                return list(limited)
            raise RuntimeError("No active stream mode")

    @staticmethod
    def _is_timeout_error(exc: BaseException) -> bool:
        current: BaseException | None = exc
        while current is not None:
            if isinstance(current, (TimeoutError, socket.timeout)):
                return True
            if "timed out" in str(current).lower():
                return True
            current = current.__cause__ or current.__context__
        return False

    def _can_recover_servo_1036(self, exc: BaseException) -> bool:
        if "1036" not in str(exc):
            return False
        if self._last_gripper_tx_at <= 0.0:
            return False
        return (time.monotonic() - self._last_gripper_tx_at) <= 2.0

    def _restart_servo_from_measured(self) -> None:
        """Re-enter Servo mode safely from live measured pose after gripper stall."""
        self._last_gripper_tx_at = 0.0
        deadline = time.monotonic() + 1.5
        while True:
            try:
                if self.stream_mode == "joint":
                    self._start_joint_stream()
                elif self.stream_mode == "cartesian":
                    self._start_cartesian_stream()
                else:
                    raise RuntimeError("No active stream mode")
                return
            except Exception as exc:
                if "already moving" in str(exc).lower() and time.monotonic() < deadline:
                    time.sleep(0.05)
                    continue
                raise

    def _dispatch_gripper_in_stream(self, position_mm: float) -> None:
        now = time.monotonic()
        if now < self._gripper_retry_after:
            return
        if self.gripper.synced and position_mm == self.gripper.get_target_mm():
            self._gripper_retry_target_mm = None
            self._gripper_retry_started_at = 0.0
            return
        self._last_gripper_tx_at = now
        try:
            self.gripper.send_position_mm(position_mm)
        except Exception as exc:
            if self._is_timeout_error(exc):
                if self._gripper_retry_started_at <= 0.0:
                    self._gripper_retry_started_at = now
                self._gripper_retry_target_mm = float(position_mm)
                self._gripper_retry_after = now + self.gripper_retry_cooldown_sec
                LOGGER.warning(
                    "Gripper command %.1f mm timed out during streaming; "
                    "continuing arm stream and retrying in %.2fs: %s",
                    position_mm,
                    self.gripper_retry_cooldown_sec,
                    exc,
                )
                return
            self.stop(latch=True)
            raise
        self._gripper_retry_after = 0.0
        self._gripper_retry_started_at = 0.0
        self._gripper_retry_target_mm = None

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
                    self.stream_mode = None
                    self._gripper_retry_after = 0.0
                    self._gripper_retry_started_at = 0.0
                    self._gripper_retry_target_mm = None
                    self._last_gripper_tx_at = 0.0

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
            self.stream_mode = None

    def _require_connected(self) -> None:
        if not self.connected:
            raise RuntimeError("Robot is not connected")
