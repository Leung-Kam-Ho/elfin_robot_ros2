import pytest
import numpy as np

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import SafetyController, SafetyError


class FakeTransport:
    def __init__(self):
        self.started = False
        self.commands = []
        self.gripper_commands = []
        self.events = []
        self.position = [0.0] * 6

    def connect(self):
        pass

    def read_joint_positions_deg(self):
        return list(self.position)

    def start_servo(self, period_sec, lookahead_sec, mode="joint"):
        self.started = True

    def push_servo_j(self, positions):
        self.commands.append(list(positions))
        self.events.append(("arm", list(positions)))

    def read_cartesian_pose_mm_deg(self):
        return [500.0, 0.0, 500.0, 0.0, 0.0, 0.0]

    def push_servo_p(self, pose):
        self.events.append(("cartesian", list(pose)))

    def send_gripper_position_mm(self, position_mm):
        self.gripper_commands.append(float(position_mm))
        self.events.append(("gripper", float(position_mm)))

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


class NumpyFakeCamera(FakeCamera):
    def read(self, _name):
        return type("Frame", (), {"rgb": np.zeros((480, 640, 3), dtype=np.uint8)})()


def test_safety_limits_absolute_target_steps_and_checks_joint_limits():
    safety = SafetyController(max_joint_step_deg=0.5)
    safety.initialize([0] * 6)
    assert safety.note_action([10, 0, 0, 0, 0, 0, 0]) == [10, 0, 0, 0, 0, 0, 0]
    assert safety.step_toward([10, 0, 0, 0, 0, 0, 0])[0] == 0.5
    assert safety.step_toward([10, 0, 0, 0, 0, 0, 0])[0] == 1.0
    with pytest.raises(SafetyError, match="outside"):
        safety.validate_target([181, 0, 0, 0, 0, 0, 0])


def test_default_step_clamp_is_rescaled_to_15_hz():
    safety = SafetyController()
    assert safety.max_joint_step_deg == pytest.approx(25.0 / 15.0)
    assert safety.watchdog_sec < 1.0 / 15.0 * 2.0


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


def test_cartesian_safety_anchors_pose_and_clamps_translation_steps():
    safety = SafetyController()
    safety.initialize_cartesian([500, 0, 500, 0, 0, 0], gripper_mm=20)
    target = safety.note_cartesian_action([510, 0, 500, 0, 0, 0, 25])
    result = safety.step_cartesian_toward(target)
    assert result == [501, 0, 500, 0, 0, 0, 25]
    with pytest.raises(SafetyError, match="50 mm safety envelope"):
        safety.validate_cartesian_target([551, 0, 500, 0, 0, 0, 25])
    with pytest.raises(SafetyError, match="15 degree safety envelope"):
        safety.validate_cartesian_target([500, 0, 500, 16, 0, 0, 25])


def test_motion_is_disabled_by_default():
    robot = Elfin5Robot(transport=FakeTransport(), camera=FakeCamera())
    robot.connect()
    with pytest.raises(PermissionError, match="Motion is disabled"):
        robot.start_streaming()
    robot.disconnect()


def test_robot_rejects_non_15_hz_control_rate():
    with pytest.raises(ValueError, match="standardized at 15 Hz"):
        Elfin5Robot(transport=FakeTransport(), camera=FakeCamera(), stream_hz=25.0)


def test_observation_features_are_seven_raw_units_plus_rgb_images():
    robot = Elfin5Robot(transport=FakeTransport(), camera=NumpyFakeCamera())
    observation = robot.connect()

    assert tuple(robot.observation_features) == (
        "j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm", "top", "wrist"
    )
    assert tuple(robot.action_features) == (
        "j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm"
    )
    assert all(value is float for value in robot.action_features.values())
    state = robot.state_vector(observation)
    assert state == [0.0] * 7
    assert all(isinstance(robot.observation_features[name], type) for name in (
        "j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm"
    ))
    for name in ("top", "wrist"):
        assert observation[name].shape == (480, 640, 3)
        assert observation[name].dtype == np.uint8
    robot.disconnect()


def test_action_dispatches_joints_then_physical_gripper_target():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    robot.connect()
    robot.start_streaming()
    transport.events.clear()

    result = robot.send_action([0, 0, 0, 0, 0, 0, 140])

    assert result == [0, 0, 0, 0, 0, 0, 140]
    assert transport.events == [
        ("arm", [0, 0, 0, 0, 0, 0]),
        ("gripper", 140.0),
    ]

    robot.stop()
    robot.disconnect()


def test_cartesian_servo_mode_clamps_local_pose_and_keeps_mm_gripper():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
    )
    robot.connect()
    robot.start_streaming(mode="cartesian")
    transport.events.clear()

    result = robot.send_cartesian_action([510, 0, 500, 0, 0, 0, 35])

    assert result == [501, 0, 500, 0, 0, 0, 35]
    assert transport.events[-1] == ("cartesian", [501, 0, 500, 0, 0, 0])
    robot.stop()
    robot.disconnect()


def test_gripper_timeout_during_streaming_retries_without_stopping_arm():
    class FlakyGripperTransport(FakeTransport):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def send_gripper_position_mm(self, position_mm):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("SetRobotiq target 55.8 mm failed: TCP request failed: timed out")
            super().send_gripper_position_mm(position_mm)

    transport = FlakyGripperTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    robot.gripper_retry_cooldown_sec = 0.05
    robot.connect()
    robot.start_streaming()
    transport.events.clear()

    # First attempt times out: arm keeps streaming and E-stop is NOT latched.
    robot.send_action([0.5, 0, 0, 0, 0, 0, 55.8])
    assert robot.streaming is True
    assert robot.safety.estop_latched is False
    assert transport.attempts == 1
    assert robot.gripper.get_target_mm() == 0.0

    # Within cooldown: arm continues without re-hammering the busy gripper.
    robot.send_action([1.0, 0, 0, 0, 0, 0, 55.8])
    assert transport.attempts == 1
    assert robot.streaming is True

    # After cooldown: gripper command retries automatically and succeeds.
    import time
    time.sleep(0.06)
    robot.send_action([1.5, 0, 0, 0, 0, 0, 55.8])
    assert transport.attempts == 2
    assert robot.gripper.get_target_mm() == 55.8
    assert robot.streaming is True

    robot.stop(latch=False)
    robot.disconnect()


def test_non_timeout_gripper_error_still_latches_stop():
    class FaultyGripperTransport(FakeTransport):
        def send_gripper_position_mm(self, position_mm):
            raise RuntimeError("Robot returned error 20018 for SetRobotiq")

    transport = FaultyGripperTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    robot.connect()
    robot.start_streaming()
    with pytest.raises(RuntimeError, match="20018"):
        robot.send_action([0, 0, 0, 0, 0, 0, 55.8])
    assert robot.streaming is False
    assert robot.safety.estop_latched is True
    robot.disconnect()


def test_servo_1036_after_gripper_timeout_restarts_servo_from_measured():
    class ServoDropOnGripperTimeoutTransport(FakeTransport):
        def __init__(self):
            super().__init__()
            self.servo_active = False
            self.gripper_attempts = 0
            self.moving_checks_left = 0
            self.start_count = 0

        def start_servo(self, period_sec, lookahead_sec, mode="joint"):
            if self.moving_checks_left > 0:
                self.moving_checks_left -= 1
                raise RuntimeError("Robot is already moving; refusing ServoJ start")
            self.servo_active = True
            self.start_count += 1
            super().start_servo(period_sec, lookahead_sec, mode=mode)

        def push_servo_j(self, positions_deg):
            if not self.servo_active:
                raise RuntimeError("PushServoJ failed: Robot returned error 1036 for PushServoJ")
            super().push_servo_j(positions_deg)

        def send_gripper_position_mm(self, position_mm):
            self.gripper_attempts += 1
            if self.gripper_attempts == 1:
                # Simulate HansRobot exiting ServoJ mode after a SetRobotiq timeout.
                self.servo_active = False
                self.moving_checks_left = 1
                raise RuntimeError("SetRobotiq target 30.0 mm failed: TCP request failed: timed out")
            super().send_gripper_position_mm(position_mm)

    transport = ServoDropOnGripperTimeoutTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    robot.gripper_retry_cooldown_sec = 0.05
    robot.connect()
    robot.start_streaming()
    assert transport.start_count == 1

    # Tick 1: PushServoJ succeeds, SetRobotiq times out and drops ServoJ on controller.
    robot.send_action([0.5, 0, 0, 0, 0, 0, 30.0])
    assert robot.streaming is True
    assert transport.servo_active is False

    # Tick 2: PushServoJ hits 1036 -> robot waits for idle, restarts StartServo cleanly.
    robot.send_action([1.0, 0, 0, 0, 0, 0, 30.0])
    assert robot.streaming is True
    assert robot.safety.estop_latched is False
    assert transport.servo_active is True
    assert transport.start_count == 2

    # Tick 3 (after cooldown): normal PushServoJ + automatic gripper retry both succeed.
    import time
    time.sleep(0.06)
    robot.send_action([1.0, 0, 0, 0, 0, 0, 30.0])
    assert transport.gripper_attempts == 2
    assert robot.gripper.get_target_mm() == 30.0
    assert robot.streaming is True

    robot.stop(latch=False)
    robot.disconnect()


def test_unrelated_servo_1036_still_latches_stop():
    class Always1036Transport(FakeTransport):
        def __init__(self):
            super().__init__()
            self.arm_pushes = 0

        def push_servo_j(self, positions_deg):
            self.arm_pushes += 1
            if self.arm_pushes > 1:
                raise RuntimeError("PushServoJ failed: Robot returned error 1036 for PushServoJ")
            super().push_servo_j(positions_deg)

    transport = Always1036Transport()
    robot = Elfin5Robot(transport=transport, camera=FakeCamera(), motion_allowed=True)
    robot.connect()
    robot.start_streaming()
    with pytest.raises(RuntimeError, match="1036"):
        robot.send_action([0.5, 0, 0, 0, 0, 0, 0.0])
    assert robot.streaming is False
    assert robot.safety.estop_latched is True
    robot.disconnect()
