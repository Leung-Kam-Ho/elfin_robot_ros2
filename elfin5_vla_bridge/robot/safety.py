"""Shared joint-space bounds, per-tick rate limiting, and watchdog state."""

from __future__ import annotations

import math
import time
from typing import Sequence

from elfin5_vla_bridge.rates import DEFAULT_JOINT_STEP_DEG, DEFAULT_WATCHDOG_SEC


JOINT_NAMES = tuple(f"j{index}" for index in range(1, 7))
JOINT_LIMITS_DEG = (
    (-180.0, 180.0),
    (-134.6, 134.6),
    (-149.5, 149.5),
    (-180.0, 180.0),
    (-146.7, 146.7),
    (-180.0, 180.0),
)
GRIPPER_LIMITS_MM = (0.0, 140.0)
DEFAULT_CARTESIAN_STEP_MM = 1.0
DEFAULT_CARTESIAN_ROTATION_STEP_DEG = 1.0
DEFAULT_CARTESIAN_OFFSET_MM = 50.0
DEFAULT_CARTESIAN_ROTATION_OFFSET_DEG = 15.0


class SafetyError(ValueError):
    """An action or stream violates the configured safety policy."""


class SafetyController:
    """Limit each absolute target action relative to the prior commanded pose.

    Actions are `[j1..j6, gripper]`: joints are absolute angles in degrees;
    gripper is an absolute position in millimetres (0=closed, 140=fully open).
    Joint deltas are not accepted.
    """

    def __init__(
        self,
        max_joint_step_deg: float = DEFAULT_JOINT_STEP_DEG,
        watchdog_sec: float = DEFAULT_WATCHDOG_SEC,
    ) -> None:
        for name, value in (
            ("max_joint_step_deg", max_joint_step_deg),
            ("watchdog_sec", watchdog_sec),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        self.max_joint_step_deg = float(max_joint_step_deg)
        self.watchdog_sec = float(watchdog_sec)
        self._commanded: list[float] | None = None
        self._cartesian_commanded: list[float] | None = None
        self._cartesian_anchor: list[float] | None = None
        self._last_action_time: float | None = None
        self.estop_latched = False

    @property
    def commanded_action(self) -> list[float] | None:
        return None if self._commanded is None else list(self._commanded)

    @property
    def commanded_cartesian_action(self) -> list[float] | None:
        return None if self._cartesian_commanded is None else list(self._cartesian_commanded)

    def initialize(self, measured_joint_deg: Sequence[float]) -> list[float]:
        joints = self._finite_values(measured_joint_deg, 6, "measured joints")
        for name, value, bounds in zip(JOINT_NAMES, joints, JOINT_LIMITS_DEG):
            if not bounds[0] <= value <= bounds[1]:
                raise SafetyError(f"Measured {name} is outside software limits: {value}")
        self._commanded = joints + [0.0]
        self._last_action_time = time.monotonic()
        return list(self._commanded)

    def initialize_cartesian(
        self, measured_pose: Sequence[float], gripper_mm: float = 0.0
    ) -> list[float]:
        """Set a local Cartesian safety anchor from controller TCP pose (mm/deg)."""
        pose = self._finite_values(measured_pose, 6, "measured Cartesian pose")
        action = pose + [float(gripper_mm)]
        self._cartesian_anchor = None
        action = self.validate_cartesian_target(action, require_anchor=False)
        self._cartesian_anchor = list(pose)
        self._cartesian_commanded = list(action)
        self._last_action_time = time.monotonic()
        return list(action)

    def validate_target(self, action: Sequence[float]) -> list[float]:
        values = self._finite_values(action, 7, "action")
        for name, value, bounds in zip(JOINT_NAMES, values[:6], JOINT_LIMITS_DEG):
            if not bounds[0] <= value <= bounds[1]:
                raise SafetyError(
                    f"Target {name}={value:g}° is outside {bounds[0]}..{bounds[1]}°"
                )
        if not GRIPPER_LIMITS_MM[0] <= values[6] <= GRIPPER_LIMITS_MM[1]:
            raise SafetyError("Gripper target must be in the range 0..140 mm")
        return values

    def note_action(self, action: Sequence[float]) -> list[float]:
        if self.estop_latched:
            raise SafetyError("Software stop is latched; reset it before streaming")
        target = self.validate_target(action)
        if self._commanded is None:
            raise SafetyError("Safety controller has no measured starting position")
        self._last_action_time = time.monotonic()
        return target

    def note_cartesian_action(self, action: Sequence[float]) -> list[float]:
        if self.estop_latched:
            raise SafetyError("Software stop is latched; reset it before streaming")
        target = self.validate_cartesian_target(action)
        if self._cartesian_commanded is None:
            raise SafetyError("Safety controller has no Cartesian starting pose")
        self._last_action_time = time.monotonic()
        return target

    def step_toward(self, target: Sequence[float]) -> list[float]:
        if self.estop_latched:
            raise SafetyError("Software stop is latched")
        target = self.validate_target(target)
        if self._commanded is None:
            raise SafetyError("Safety controller has no measured starting position")
        result = []
        for index, (current, requested) in enumerate(zip(self._commanded, target)):
            # Joint steps are rate-limited per tick. The gripper receives its
            # validated absolute position target in mm; its driver owns motion.
            if index == 6:
                result.append(requested)
                continue
            max_step = self.max_joint_step_deg
            delta = max(-max_step, min(max_step, requested - current))
            result.append(current + delta)
        self._commanded = result
        return list(result)

    def validate_cartesian_target(
        self, action: Sequence[float], require_anchor: bool = True
    ) -> list[float]:
        values = self._finite_values(action, 7, "Cartesian action")
        if require_anchor and self._cartesian_anchor is None:
            raise SafetyError("Cartesian safety has not been anchored to a measured pose")
        if self._cartesian_anchor is not None:
            for index in range(3):
                anchor = self._cartesian_anchor[index]
                if abs(values[index] - anchor) > DEFAULT_CARTESIAN_OFFSET_MM:
                    raise SafetyError(
                        f"Cartesian axis {index} exceeds the local "
                        f"+/-{DEFAULT_CARTESIAN_OFFSET_MM:g} mm safety envelope"
                    )
            for index in range(3, 6):
                anchor = self._cartesian_anchor[index]
                if abs(values[index] - anchor) > DEFAULT_CARTESIAN_ROTATION_OFFSET_DEG:
                    raise SafetyError(
                        "Cartesian orientation exceeds the local +/-"
                        f"{DEFAULT_CARTESIAN_ROTATION_OFFSET_DEG:g} degree safety envelope"
                    )
        if not GRIPPER_LIMITS_MM[0] <= values[6] <= GRIPPER_LIMITS_MM[1]:
            raise SafetyError("Gripper target must be in the range 0..140 mm")
        return values

    def step_cartesian_toward(self, target: Sequence[float]) -> list[float]:
        if self.estop_latched:
            raise SafetyError("Software stop is latched")
        target = self.validate_cartesian_target(target)
        if self._cartesian_commanded is None:
            raise SafetyError("Safety controller has no Cartesian starting pose")
        result = []
        for index, (current, requested) in enumerate(zip(self._cartesian_commanded, target)):
            if index < 3:
                max_step = DEFAULT_CARTESIAN_STEP_MM
            elif index < 6:
                max_step = DEFAULT_CARTESIAN_ROTATION_STEP_DEG
            else:
                result.append(requested)
                continue
            delta = max(-max_step, min(max_step, requested - current))
            result.append(current + delta)
        self._cartesian_commanded = result
        return list(result)

    def watchdog_expired(self, now: float | None = None) -> bool:
        if self._last_action_time is None:
            return True
        return (time.monotonic() if now is None else now) - self._last_action_time > self.watchdog_sec

    def latch_estop(self) -> None:
        self.estop_latched = True

    def reset_estop(self) -> None:
        self.estop_latched = False

    @staticmethod
    def _finite_values(values: Sequence[float], count: int, label: str) -> list[float]:
        try:
            result = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise SafetyError(f"{label} must contain finite numbers") from exc
        if len(result) != count or not all(math.isfinite(value) for value in result):
            raise SafetyError(f"{label} must contain exactly {count} finite numbers")
        return result
