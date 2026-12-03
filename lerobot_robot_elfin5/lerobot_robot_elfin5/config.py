"""LeRobot plugin configuration types for Elfin5 and keyboard teleop."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig

from elfin5_vla_bridge.rates import CAMERA_FPS, CAMERA_HEIGHT, CAMERA_WIDTH, CONTROL_HZ


@RobotConfig.register_subclass("elfin5")
@dataclass(kw_only=True)
class Elfin5RobotConfig(RobotConfig):
    robot_ip: str = "192.168.1.63"
    robot_port: int = 10003
    controller_robot_id: int = 0
    top_camera_device: str = "/dev/video2"
    wrist_camera_device: str = "/dev/video0"
    camera_width: int = CAMERA_WIDTH
    camera_height: int = CAMERA_HEIGHT
    camera_fps: int = CAMERA_FPS
    control_hz: float = CONTROL_HZ
    allow_motion: bool = False
    allow_gripper: bool = False
    confirm_motion: bool = False


@TeleoperatorConfig.register_subclass("elfin5_keyboard")
@dataclass(kw_only=True)
class Elfin5KeyboardTeleoperatorConfig(TeleoperatorConfig):
    joint_step_deg: float = 1.0
    gripper_step_mm: float = 5.0
