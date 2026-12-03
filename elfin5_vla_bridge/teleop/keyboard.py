"""Keyboard teleoperation that emits absolute 7-D Elfin5 action targets."""

from __future__ import annotations

import curses
import math
import sys
import time
from typing import Optional, Sequence

from elfin5_vla_bridge.rates import CONTROL_HZ, CONTROL_PERIOD_SEC
from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import JOINT_LIMITS_DEG, JOINT_NAMES


KEY_JOGS = {
    "1": (0, 1.0),
    "q": (0, -1.0),
    "2": (1, 1.0),
    "w": (1, -1.0),
    "3": (2, 1.0),
    "e": (2, -1.0),
    "4": (3, 1.0),
    "r": (3, -1.0),
    "5": (4, 1.0),
    "t": (4, -1.0),
    "6": (5, 1.0),
    "y": (5, -1.0),
}
GRIPPER_JOG_MM = 5.0


class KeyboardTeleoperator:
    """Produce absolute `[j1..j6 degrees, gripper mm]` action targets."""

    def __init__(
        self,
        initial_action: Sequence[float],
        joint_step_deg: float = 1.0,
        gripper_step_mm: float = GRIPPER_JOG_MM,
    ) -> None:
        self._action = self._validate(initial_action)
        if not math.isfinite(joint_step_deg) or joint_step_deg <= 0:
            raise ValueError("joint_step_deg must be positive and finite")
        if not math.isfinite(gripper_step_mm) or gripper_step_mm <= 0:
            raise ValueError("gripper_step_mm must be positive and finite")
        self.joint_step_deg = float(joint_step_deg)
        self.gripper_step_mm = float(gripper_step_mm)

    @property
    def action(self) -> list[float]:
        return list(self._action)

    def hold(self, measured_action: Sequence[float]) -> list[float]:
        """Replace the target with a measured 7-D state snapshot."""
        self._action = self._validate(measured_action)
        return self.action

    def handle_key(self, key: str) -> Optional[list[float]]:
        """Apply one jog key; return the new absolute target or ``None``."""
        key = key.lower()
        if key in KEY_JOGS:
            joint, direction = KEY_JOGS[key]
            low, high = JOINT_LIMITS_DEG[joint]
            self._action[joint] = min(
                high,
                max(low, self._action[joint] + direction * self.joint_step_deg),
            )
            return self.action
        if key in ("[", "]"):
            delta = -self.gripper_step_mm if key == "[" else self.gripper_step_mm
            self._action[6] = min(140.0, max(0.0, self._action[6] + delta))
            return self.action
        return None

    @staticmethod
    def _validate(action: Sequence[float]) -> list[float]:
        values = [float(value) for value in action]
        if len(values) != 7 or not all(math.isfinite(value) for value in values):
            raise ValueError("Expected seven finite action values")
        for value, (low, high) in zip(values[:6], JOINT_LIMITS_DEG):
            if not low <= value <= high:
                raise ValueError("Initial joint action is outside Elfin5 software limits")
        if not 0.0 <= values[6] <= 140.0:
            raise ValueError("Initial gripper target must be in 0..140 mm")
        return values


def run_keyboard_teleop(robot: Elfin5Robot) -> None:
    """Run a 15 Hz curses keyboard loop through ``Elfin5Robot.send_action``."""
    if not sys.stdin.isatty():
        raise RuntimeError("Keyboard teleop requires an interactive terminal")
    if not robot.motion_allowed:
        raise PermissionError("Set ELFIN_SERVO_ALLOW_MOTION=true before teleoperation")

    observation = robot.connect()
    try:
        initial = robot.state_vector(observation)
        teleop = KeyboardTeleoperator(initial)
        print(
            "The arm will enter ServoJ hold. Check the workcell and physical E-stop; "
            "type HOLD to continue: ",
            end="",
            flush=True,
        )
        if input().strip() != "HOLD":
            return

        robot.start_streaming()

        def curses_loop(screen: "curses._CursesWindow") -> None:
            curses.curs_set(0)
            screen.nodelay(True)
            screen.keypad(True)
            next_tick = time.monotonic()
            while robot.streaming:
                key_code = screen.getch()
                while key_code != -1:
                    if key_code in (27, ord(" ")):
                        robot.stop(latch=True)
                        return
                    if key_code == ord("0"):
                        measured = robot.get_telemetry()
                        teleop.hold(
                            [
                                *measured["joints_deg"],
                                measured["gripper_target_mm"][0],
                            ]
                        )
                    elif 0 <= key_code <= 255:
                        teleop.handle_key(chr(key_code))
                    key_code = screen.getch()

                screen.erase()
                screen.addstr(0, 0, f"Elfin5 keyboard teleop · {CONTROL_HZ:g} Hz")
                screen.addstr(2, 0, "1/q J1   2/w J2   3/e J3   4/r J4   5/t J5   6/y J6 (+/- 1°)")
                screen.addstr(3, 0, "[/] gripper -/+ 5 mm   0 hold measured pose   SPACE/ESC software stop")
                action = teleop.action
                screen.addstr(5, 0, "action [j1..j6 deg, gripper mm]:")
                screen.addstr(6, 0, "[" + ", ".join(f"{value:.2f}" for value in action) + "]")
                screen.refresh()

                robot.send_action(action)
                next_tick += CONTROL_PERIOD_SEC
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    # Do not burst catch-up commands after a slow TCP cycle.
                    next_tick = time.monotonic()

        curses.wrapper(curses_loop)
    finally:
        if robot.connected:
            if robot.streaming:
                robot.stop(latch=True)
            robot.disconnect()


def main() -> int:
    robot = Elfin5Robot.from_env()
    try:
        run_keyboard_teleop(robot)
    except KeyboardInterrupt:
        if robot.connected:
            if robot.streaming:
                robot.stop(latch=True)
            robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
