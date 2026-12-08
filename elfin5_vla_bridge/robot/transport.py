"""Synchronous adapter over this repository's HansRobot TCP protocol client.

All joint values crossing this transport boundary are expressed in degrees.
The upstream ROS adapter's JointState boundary remains radians, as required by
ROS. Requests are serialized by HansRobotTcpClient; this is not hard real-time.
"""

from __future__ import annotations

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

# When run directly from a checkout, the ROS package's Python module is nested
# one directory deeper than its ROS package root. Installed deployments import
# it normally; this fallback makes `python -m ...` work from the repository.
try:
    from elfin_tcp_driver.protocol import (
        HansRobotTcpClient,
        ProtocolError,
        format_robotiq_command,
        parse_robotiq_moving,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("elfin_tcp_driver", "elfin_tcp_driver.protocol"):
        raise
    _repo_root = Path(__file__).resolve().parents[2]
    _driver_root = _repo_root / "elfin_tcp_driver"
    if (_driver_root / "elfin_tcp_driver" / "protocol.py").is_file():
        sys.path.insert(0, str(_driver_root))
        # If the checkout root was already on sys.path, Python may have cached
        # `elfin_tcp_driver` as a namespace package for the outer ROS directory.
        # Drop that incomplete package so the nested Python package is discovered
        # from `_driver_root` on this retry.
        existing = sys.modules.get("elfin_tcp_driver")
        if existing is not None and getattr(existing, "__file__", None) is None:
            sys.modules.pop("elfin_tcp_driver", None)
        importlib.invalidate_caches()
    from elfin_tcp_driver.protocol import (
        HansRobotTcpClient,
        ProtocolError,
        format_robotiq_command,
        parse_robotiq_moving,
    )


class ElfinTcpTransport:
    """Low-level Elfin5 TCP operations, without policy or web concerns."""

    def __init__(
        self,
        host: str = "192.168.1.63",
        port: int = 10003,
        robot_id: int = 0,
        connect_timeout: float = 3.0,
        response_timeout: float = 0.25,
        client: Optional[HansRobotTcpClient] = None,
    ) -> None:
        port = int(port)
        self.robot_id = int(robot_id)
        if self.robot_id < 0:
            raise ValueError("robot_id must be non-negative")
        if not 1 <= port <= 65535:
            raise ValueError("port must be in 1..65535")
        if not math.isfinite(connect_timeout) or connect_timeout <= 0:
            raise ValueError("connect_timeout must be positive and finite")
        if not math.isfinite(response_timeout) or response_timeout <= 0:
            raise ValueError("response_timeout must be positive and finite")
        self.client = client or HansRobotTcpClient(
            host,
            port,
            connect_timeout=connect_timeout,
            response_timeout=response_timeout,
        )
        self._connected = False
        self._servo_started = False
        self._servo_mode: str | None = None

    def connect(self) -> None:
        """Open/validate a protocol session without enabling or moving the arm."""
        dcs = self.client.request("ReadDCSStatus,;")
        if len(dcs) != 1 or int(dcs[0]) != 10:
            raise ProtocolError(f"DCS is not normal (ReadDCSStatus={dcs})")
        # A fresh position read verifies connectivity and provides telemetry.
        self.read_joint_positions_deg()
        self._connected = True

    def read_joint_positions_deg(self) -> list[float]:
        try:
            fields = self.client.request(f"ReadAcsActualPos,{self.robot_id},;")
        except ProtocolError as exc:
            raise ProtocolError(f"ReadAcsActualPos failed: {exc}") from exc
        if len(fields) != 6:
            raise ProtocolError(f"Expected six joint positions, received {fields}")
        positions = [float(value) for value in fields]
        if not all(math.isfinite(value) for value in positions):
            raise ProtocolError(f"Non-finite joint positions received: {fields}")
        return positions

    def check_motion_ready(self) -> None:
        """Refuse online streaming unless DCS, servo, and robot state are ready."""
        dcs = self.client.request("ReadDCSStatus,;")
        if len(dcs) != 1 or int(dcs[0]) != 10:
            raise ProtocolError(f"DCS is not normal (ReadDCSStatus={dcs})")
        state = self.client.request(f"ReadRobotState,{self.robot_id},;")
        if len(state) < 8:
            raise ProtocolError(f"Malformed ReadRobotState response: {state}")
        moving, power, error = (int(state[index]) for index in range(3))
        if moving != 0:
            raise ProtocolError("Robot is already moving; refusing ServoJ start")
        if power != 1:
            raise ProtocolError(
                "Robot servos are not enabled; enable them using the teach pendant "
                "after completing the safety checks"
            )
        if error != 0:
            raise ProtocolError(f"Robot reports an error (ReadRobotState={state})")

    def start_servo(
        self,
        period_sec: float,
        lookahead_sec: float = 0.1,
        mode: str = "joint",
    ) -> None:
        if not self._connected:
            raise RuntimeError("Transport is not connected")
        if mode not in ("joint", "cartesian"):
            raise ValueError("Servo mode must be 'joint' or 'cartesian'")
        if not (math.isfinite(period_sec) and period_sec >= 0.015):
            raise ValueError("Servo period must be finite and at least 0.015 seconds")
        if not (math.isfinite(lookahead_sec) and 0.05 <= lookahead_sec <= 0.2):
            raise ValueError("Servo lookahead must be between 0.05 and 0.2 seconds")
        self.check_motion_ready()
        self.client.request(
            f"StartServo,{self.robot_id},{period_sec:.4f},{lookahead_sec:.4f},;"
        )
        self._servo_started = True
        self._servo_mode = mode

    def push_servo_j(self, positions_deg: Sequence[float]) -> None:
        """Push one absolute six-joint setpoint (degrees), never a delta."""
        if not self._servo_started or self._servo_mode != "joint":
            raise RuntimeError("StartServo must be started in joint mode before PushServoJ")
        values = [float(value) for value in positions_deg]
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("PushServoJ requires six finite absolute angles in degrees")
        command = "PushServoJ,{},{},;".format(
            self.robot_id, ",".join(f"{value:.6f}" for value in values)
        )
        try:
            self.client.request(command)
        except ProtocolError as exc:
            raise ProtocolError(f"PushServoJ failed: {exc}") from exc

    def read_cartesian_pose_mm_deg(self) -> list[float]:
        """Read controller TCP pose `[X,Y,Z,RX,RY,RZ]` in mm and degrees."""
        fields = self.client.request(f"ReadPcsActualPos,{self.robot_id},;")
        if len(fields) != 6:
            raise ProtocolError(f"Expected six Cartesian pose values, received {fields}")
        pose = [float(value) for value in fields]
        if not all(math.isfinite(value) for value in pose):
            raise ProtocolError(f"Non-finite Cartesian pose received: {fields}")
        return pose

    def push_servo_p(self, pose_mm_deg: Sequence[float]) -> None:
        """Push one absolute Cartesian target `[X,Y,Z,RX,RY,RZ]` (mm/degrees)."""
        if not self._servo_started or self._servo_mode != "cartesian":
            raise RuntimeError("StartServo must be started in Cartesian mode before PushServoP")
        values = [float(value) for value in pose_mm_deg]
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("PushServoP requires six finite Cartesian values in mm/degrees")
        command = "PushServoP,{},{},;".format(
            self.robot_id, ",".join(f"{value:.6f}" for value in values)
        )
        self.client.request(command)

    def send_gripper_position_mm(
        self, position_mm: float, speed_mm_s: float = 250, force: float = 10
    ) -> None:
        """Send the existing Robotiq SetRobotiq TCP command (0–140 mm)."""
        if not self._connected:
            raise RuntimeError("Transport is not connected")
        command = format_robotiq_command(position_mm, speed_mm_s, force)
        try:
            if isinstance(self.client, HansRobotTcpClient):
                # Robotiq Modbus replies through the HansRobot controller can take
                # ~0.5-0.8s, longer than the tight 250 ms ServoJ TCP timeout.
                gripper_timeout = max(self.client.response_timeout, 1.0)
                self.client.request(command, response_timeout=gripper_timeout)
            else:
                self.client.request(command)
        except ProtocolError as exc:
            raise ProtocolError(f"SetRobotiq target {float(position_mm):g} mm failed: {exc}") from exc

    def read_gripper_moving(self) -> bool:
        """Read Robotiq busy state; this is not gripper position feedback."""
        if not self._connected:
            raise RuntimeError("Transport is not connected")
        if isinstance(self.client, HansRobotTcpClient):
            gripper_timeout = max(self.client.response_timeout, 1.0)
            fields = self.client.request("RobotiqStatus,;", response_timeout=gripper_timeout)
        else:
            fields = self.client.request("RobotiqStatus,;")
        return parse_robotiq_moving(fields)

    def check_gripper_ready(self, allow_arm_motion: bool = False) -> None:
        """Check controller health before independent Robotiq commands.

        Gripper-only pendant assistance may run alongside arm motion, matching
        the normal combined ServoJ/gripper path; callers opt into that explicitly.
        """
        dcs = self.client.request("ReadDCSStatus,;")
        if len(dcs) != 1 or int(dcs[0]) != 10:
            raise ProtocolError(f"DCS is not normal (ReadDCSStatus={dcs})")
        state = self.client.request(f"ReadRobotState,{self.robot_id},;")
        if len(state) < 8:
            raise ProtocolError(f"Malformed ReadRobotState response: {state}")
        if int(state[0]) != 0 and not allow_arm_motion:
            raise ProtocolError("Arm is moving; wait for it to stop before commanding Robotiq")
        if int(state[2]) != 0:
            raise ProtocolError(f"Robot reports an error (ReadRobotState={state})")

    def move_gripper_position_mm(
        self,
        position_mm: float,
        speed_mm_s: float = 250,
        force: float = 10,
        timeout_sec: float = 15.0,
        poll_period_sec: float = 0.1,
    ) -> None:
        """Send Robotiq target and wait until its moving bit clears."""
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive and finite")
        if not math.isfinite(poll_period_sec) or poll_period_sec <= 0:
            raise ValueError("poll_period_sec must be positive and finite")
        self.check_gripper_ready()
        self.send_gripper_position_mm(position_mm, speed_mm_s=speed_mm_s, force=force)
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if not self.read_gripper_moving():
                return
            time.sleep(poll_period_sec)
        raise ProtocolError("Timed out waiting for Robotiq motion to complete")

    def stop(self) -> None:
        """Request a controller stop; this is not a certified physical E-stop."""
        try:
            self.client.request(f"GrpStop,{self.robot_id},;")
        finally:
            self._servo_started = False
            self._servo_mode = None

    def disconnect(self) -> None:
        self._servo_started = False
        self._servo_mode = None
        self._connected = False
        self.client.close()
