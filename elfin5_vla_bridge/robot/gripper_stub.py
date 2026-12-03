"""Placeholder 1-DoF gripper interface. No physical gripper is commanded."""

from __future__ import annotations


class GripperStub:
    """Gripper position convention: absolute opening in millimetres, 0..140."""

    def __init__(self) -> None:
        self._target_mm = 0.0

    def connect(self) -> None:
        pass

    def get_position_mm(self) -> float:
        # This is a placeholder command state, not measured physical feedback.
        return self._target_mm

    def send_position_mm(self, position_mm: float) -> None:
        self._target_mm = float(position_mm)

    def disconnect(self) -> None:
        pass
