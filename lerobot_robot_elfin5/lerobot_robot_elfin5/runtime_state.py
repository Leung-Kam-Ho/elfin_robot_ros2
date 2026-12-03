"""In-process initial-state handoff from the LeRobot robot to keyboard teleop."""

from __future__ import annotations

import threading
from typing import Optional, Sequence


_LOCK = threading.Lock()
_LATEST_STATE: Optional[list[float]] = None


def set_latest_state(state: Sequence[float]) -> None:
    global _LATEST_STATE
    with _LOCK:
        _LATEST_STATE = [float(value) for value in state]


def get_latest_state() -> Optional[list[float]]:
    with _LOCK:
        return None if _LATEST_STATE is None else list(_LATEST_STATE)
