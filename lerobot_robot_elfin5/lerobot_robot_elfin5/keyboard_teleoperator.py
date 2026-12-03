"""Keyboard LeRobot teleoperator for joint and gripper position targets."""

from __future__ import annotations

import queue
from typing import Any

from lerobot.teleoperators import Teleoperator
from lerobot.utils.keyboard_input import pynput_can_capture

from elfin5_vla_bridge.robot.safety import JOINT_NAMES
from elfin5_vla_bridge.teleop.keyboard import KeyboardTeleoperator

from .config import Elfin5KeyboardTeleoperatorConfig
from .runtime_state import get_latest_state


class Elfin5KeyboardTeleoperator(Teleoperator):
    config_class = Elfin5KeyboardTeleoperatorConfig
    name = "elfin5_keyboard"

    def __init__(self, config: Elfin5KeyboardTeleoperatorConfig):
        super().__init__(config)
        self.config = config
        self._connected = False
        self._listener = None
        # Bound keyboard backlog too: retain the newest discrete jog event so
        # recording never replays a stale burst of key repeats.
        self._keys: queue.Queue[str] = queue.Queue(maxsize=1)
        self._teleop: KeyboardTeleoperator | None = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def action_features(self) -> dict:
        return {**{joint: float for joint in JOINT_NAMES}, "gripper_pos_mm": float}

    @property
    def feedback_features(self) -> dict:
        return {}

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self._connected = True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        if not self._connected:
            raise ConnectionError("Keyboard teleoperator is not connected")
        if self._teleop is None:
            initial = get_latest_state()
            if initial is None:
                raise RuntimeError("Robot has not published an initial state yet")
            self._teleop = KeyboardTeleoperator(
                initial,
                joint_step_deg=self.config.joint_step_deg,
                gripper_step_mm=self.config.gripper_step_mm,
            )
            self._start_listener()

        while not self._keys.empty():
            key = self._keys.get_nowait()
            if key == "__stop__":
                raise KeyboardInterrupt("Keyboard teleop stop requested")
            if key == "0":
                measured = get_latest_state()
                if measured is not None:
                    self._teleop.hold(measured)
            else:
                self._teleop.handle_key(key)

        values = self._teleop.action
        return {
            **{name: float(value) for name, value in zip(JOINT_NAMES, values[:6])},
            "gripper_pos_mm": float(values[6]),
        }

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        del feedback

    def disconnect(self) -> None:
        self._connected = False
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _start_listener(self) -> None:
        if not pynput_can_capture():
            raise RuntimeError(
                "LeRobot keyboard teleop needs global keyboard capture (X11). "
                "Use the standalone curses teleop or web UI on Wayland/headless sessions."
            )
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError("Install lerobot[hardware] for keyboard teleop") from exc

        def on_press(key) -> bool | None:
            if key in (keyboard.Key.space, keyboard.Key.esc):
                self._put_latest("__stop__")
                return False
            char = getattr(key, "char", None)
            if char:
                self._put_latest(char.lower())

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.start()

    def _put_latest(self, key: str) -> None:
        if self._keys.full():
            try:
                self._keys.get_nowait()
            except queue.Empty:
                pass
        self._keys.put_nowait(key)
