"""Millimetre gripper command with delayed binary fake open-state feedback.

No physical gripper is read or commanded. The command convention follows the
Robotiq/TUI convention: 0 mm is fully closed and 140 mm is fully open. Feedback
is only an endpoint bit: 0=not open/closed, 1=fully open. A 140 mm command updates
that fake feedback after 0.2 seconds without blocking the joint stream.
"""

from __future__ import annotations

import math
import threading
from typing import Callable, Optional


GRIPPER_CLOSED_MM = 0.0
GRIPPER_OPEN_MM = 140.0
OPEN_FEEDBACK_DELAY_SEC = 0.2
COMMAND_DEBOUNCE_SEC = 0.15


class GripperStub:
    """Simulate a 0–140 mm target and binary fully-open feedback."""

    def __init__(
        self,
        command_callback: Optional[Callable[[float], None]] = None,
        command_debounce_sec: float = COMMAND_DEBOUNCE_SEC,
    ) -> None:
        if not math.isfinite(command_debounce_sec) or command_debounce_sec < 0:
            raise ValueError("command_debounce_sec must be finite and non-negative")
        self._lock = threading.Lock()
        self._command_callback = command_callback
        self._command_debounce_sec = float(command_debounce_sec)
        self._feedback_open = 0.0
        self._target_mm = GRIPPER_CLOSED_MM
        self._generation = 0
        self._open_timer: threading.Timer | None = None
        self._command_timer: threading.Timer | None = None
        self._last_error: Optional[str] = None

    @property
    def hardware_enabled(self) -> bool:
        return self._command_callback is not None

    def connect(self) -> None:
        """Initialize a fake closed state; no hardware is contacted."""
        with self._lock:
            self._cancel_open_timer()
            self._cancel_command_timer()
            self._generation += 1
            self._target_mm = GRIPPER_CLOSED_MM
            self._feedback_open = 0.0
            self._last_error = None

    def get_state(self) -> float:
        """Return binary fake feedback: 0=closed/not open, 1=fully open."""
        with self._lock:
            return self._feedback_open

    def get_target_mm(self) -> float:
        """Return the last commanded position, not measured hardware feedback."""
        with self._lock:
            return self._target_mm

    def status(self) -> dict:
        with self._lock:
            return {
                "hardware_enabled": self.hardware_enabled,
                "target_mm": self._target_mm,
                "fake_feedback": self._feedback_open,
                "last_error": self._last_error,
            }

    def send_position_mm(self, position_mm: float) -> None:
        """Accept an absolute target in mm; do not send physical I/O."""
        position_mm = float(position_mm)
        if not math.isfinite(position_mm) or not 0.0 <= position_mm <= 140.0:
            raise ValueError("Gripper target must be finite and in the range 0..140 mm")

        with self._lock:
            if position_mm == self._target_mm:
                return
            self._target_mm = position_mm
            self._generation += 1
            generation = self._generation
            self._cancel_open_timer()
            self._cancel_command_timer()

            if position_mm != GRIPPER_OPEN_MM:
                # Closing or requesting a partial opening clears the fake
                # fully-open indicator. Intermediate position is not measured.
                self._feedback_open = 0.0

            if self._command_callback is None:
                self._schedule_open_feedback(generation, position_mm)
            else:
                # Slider drags update the target frequently. Debounce so only
                # the settled position is sent to the physical Robotiq gripper.
                timer = threading.Timer(
                    self._command_debounce_sec,
                    self._dispatch_command,
                    args=(generation, position_mm),
                )
                timer.daemon = True
                self._command_timer = timer
                timer.start()

    def open(self) -> None:
        self.send_position_mm(GRIPPER_OPEN_MM)

    def close(self) -> None:
        self.send_position_mm(GRIPPER_CLOSED_MM)

    def disconnect(self) -> None:
        with self._lock:
            self._cancel_open_timer()
            self._cancel_command_timer()
            self._generation += 1
            self._target_mm = GRIPPER_CLOSED_MM
            self._feedback_open = 0.0

    def _finish_open(self, generation: int) -> None:
        with self._lock:
            if generation == self._generation and self._target_mm == GRIPPER_OPEN_MM:
                self._feedback_open = 1.0
                self._open_timer = None

    def _dispatch_command(self, generation: int, position_mm: float) -> None:
        callback = self._command_callback
        if callback is None:
            return
        try:
            callback(position_mm)
        except Exception as exc:
            with self._lock:
                if generation == self._generation:
                    self._last_error = str(exc)
                    self._command_timer = None
            return

        with self._lock:
            if generation != self._generation:
                return
            self._command_timer = None
            self._last_error = None
            self._schedule_open_feedback(generation, position_mm)

    def _schedule_open_feedback(self, generation: int, position_mm: float) -> None:
        if position_mm != GRIPPER_OPEN_MM:
            self._feedback_open = 0.0
            return
        timer = threading.Timer(
            OPEN_FEEDBACK_DELAY_SEC, self._finish_open, args=(generation,)
        )
        timer.daemon = True
        self._open_timer = timer
        timer.start()

    def _cancel_open_timer(self) -> None:
        if self._open_timer is not None:
            self._open_timer.cancel()
            self._open_timer = None

    def _cancel_command_timer(self) -> None:
        if self._command_timer is not None:
            self._command_timer.cancel()
            self._command_timer = None
