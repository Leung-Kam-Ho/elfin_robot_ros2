"""Millimetre gripper command with immediate normalized fake feedback.

Commands follow the Robotiq/TUI convention: 0 mm is closed and 140 mm is fully
open. Fake feedback immediately mirrors each accepted command as ``position_mm /
140``. An optional TCP callback is invoked synchronously, after the arm joint
command in a combined action, to preserve command order on the TCP session.
"""

from __future__ import annotations

import math
import threading
from typing import Callable, Optional


GRIPPER_CLOSED_MM = 0.0
GRIPPER_OPEN_MM = 140.0


class GripperStub:
    """Track a 0–140 mm target and normalized fake position feedback."""

    def __init__(
        self,
        command_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._command_lock = threading.Lock()
        self._command_callback = command_callback
        self._target_mm = GRIPPER_CLOSED_MM
        self._feedback_normalized = 0.0
        self._synced = False
        self._last_error: Optional[str] = None

    @property
    def hardware_enabled(self) -> bool:
        return self._command_callback is not None

    @property
    def synced(self) -> bool:
        """Whether at least one target has been applied/echoed since connect()."""
        with self._lock:
            return self._synced

    def connect(self) -> None:
        """Initialize closed fake feedback; no position sensor is required."""
        with self._command_lock, self._lock:
            self._target_mm = GRIPPER_CLOSED_MM
            self._feedback_normalized = 0.0
            self._synced = False
            self._last_error = None

    def get_state(self) -> float:
        """Return normalized fake feedback in the range [0, 1]."""
        with self._lock:
            return self._feedback_normalized

    def get_target_mm(self) -> float:
        """Return the last commanded position, not measured hardware feedback."""
        with self._lock:
            return self._target_mm

    def status(self) -> dict:
        with self._lock:
            return {
                "hardware_enabled": self.hardware_enabled,
                "synced": self._synced,
                "target_mm": self._target_mm,
                "fake_feedback_normalized": self._feedback_normalized,
                "last_error": self._last_error,
            }

    def send_position_mm(self, position_mm: float) -> None:
        """Accept an absolute target in mm and optionally invoke its TCP callback."""
        position_mm = self._validate_position(position_mm)
        with self._command_lock:
            with self._lock:
                if self._synced and position_mm == self._target_mm:
                    return
                self._last_error = None
            # Called only after PushServoJ by Elfin5Robot.stream_tick, so an
            # action is dispatched as one ordered joint-then-gripper pair.
            if self._command_callback is not None:
                try:
                    self._command_callback(position_mm)
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    raise

            with self._lock:
                self._target_mm = position_mm
                self._feedback_normalized = position_mm / GRIPPER_OPEN_MM
                self._synced = True
                self._last_error = None

    def set_command_echo_mm(self, position_mm: float) -> None:
        """Update fake command-state after an independently completed TCP move."""
        position_mm = self._validate_position(position_mm)
        with self._command_lock, self._lock:
            self._target_mm = position_mm
            self._feedback_normalized = position_mm / GRIPPER_OPEN_MM
            self._synced = True
            self._last_error = None

    def open(self) -> None:
        self.send_position_mm(GRIPPER_OPEN_MM)

    def close(self) -> None:
        self.send_position_mm(GRIPPER_CLOSED_MM)

    def disconnect(self) -> None:
        with self._command_lock, self._lock:
            self._target_mm = GRIPPER_CLOSED_MM
            self._feedback_normalized = 0.0
            self._synced = False
            self._last_error = None

    @staticmethod
    def _validate_position(position_mm: float) -> float:
        position_mm = float(position_mm)
        if not math.isfinite(position_mm) or not 0.0 <= position_mm <= GRIPPER_OPEN_MM:
            raise ValueError("Gripper target must be finite and in the range 0..140 mm")
        return position_mm
