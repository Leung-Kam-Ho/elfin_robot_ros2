import pytest

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import SafetyController, SafetyError


class FakeTransport:
    def __init__(self):
        self.started = False
        self.commands = []
        self.position = [0.0] * 6

    def connect(self):
        pass

    def read_joint_positions_deg(self):
        return list(self.position)

    def start_servo(self, period_sec, lookahead_sec):
        self.started = True

    def push_servo_j(self, positions):
        self.commands.append(list(positions))

    def stop(self):
        self.started = False

    def disconnect(self):
        pass


class FakeCamera:
    camera_names = ("top", "wrist")

    def connect(self):
        pass

    def read(self, _name):
        return type("Frame", (), {"rgb": None})()

    def status(self):
        return {}

    def mjpeg_frames(self, _name):
        return iter(())

    def disconnect(self):
        pass


def test_safety_limits_absolute_target_steps_and_checks_joint_limits():
    safety = SafetyController(max_joint_step_deg=0.5)
    safety.initialize([0] * 6)
    assert safety.note_action([10, 0, 0, 0, 0, 0, 0]) == [10, 0, 0, 0, 0, 0, 0]
    assert safety.step_toward([10, 0, 0, 0, 0, 0, 0])[0] == 0.5
    assert safety.step_toward([10, 0, 0, 0, 0, 0, 0])[0] == 1.0
    with pytest.raises(SafetyError, match="outside"):
        safety.validate_target([181, 0, 0, 0, 0, 0, 0])


def test_safety_rejects_nonfinite_actions_and_latches_stop():
    safety = SafetyController()
    safety.initialize([0] * 6)
    with pytest.raises(SafetyError, match="finite"):
        safety.note_action([float("nan"), 0, 0, 0, 0, 0, 0])
    safety.latch_estop()
    with pytest.raises(SafetyError, match="latched"):
        safety.note_action([0] * 7)


def test_robot_send_action_accepts_absolute_target_but_only_moves_one_tick():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        safety=SafetyController(max_joint_step_deg=0.25),
        camera=FakeCamera(),
        motion_allowed=True,
    )
    robot.connect()
    robot.start_streaming()
    result = robot.send_action([3, 0, 0, 0, 0, 0, 140])
    assert result == [0.25, 0, 0, 0, 0, 0, 140]
    assert transport.commands[-1] == [0.25, 0, 0, 0, 0, 0]
    robot.stop()
    robot.disconnect()


def test_safety_rejects_gripper_position_outside_millimetre_range():
    safety = SafetyController()
    safety.initialize([0] * 6)
    with pytest.raises(SafetyError, match="0..140 mm"):
        safety.validate_target([0, 0, 0, 0, 0, 0, 140.1])


def test_motion_is_disabled_by_default():
    robot = Elfin5Robot(transport=FakeTransport(), camera=FakeCamera())
    robot.connect()
    with pytest.raises(PermissionError, match="Motion is disabled"):
        robot.start_streaming()
    robot.disconnect()
