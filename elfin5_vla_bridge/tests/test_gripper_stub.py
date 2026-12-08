import pytest

from elfin5_vla_bridge.robot.gripper_stub import GripperStub


def test_feedback_is_normalized_and_immediate_for_each_changed_target():
    gripper = GripperStub()
    gripper.connect()
    assert gripper.get_state() == 0.0

    gripper.send_position_mm(140.0)
    assert gripper.get_state() == 1.0
    assert gripper.get_target_mm() == 140.0

    gripper.send_position_mm(70.0)
    assert gripper.get_state() == pytest.approx(0.5)

    gripper.send_position_mm(0.0)
    assert gripper.get_state() == 0.0
    gripper.disconnect()


def test_gripper_rejects_out_of_range_target():
    gripper = GripperStub()
    with pytest.raises(ValueError, match="0..140 mm"):
        gripper.send_position_mm(141.0)


def test_hardware_callback_sends_each_changed_target_in_order():
    commands = []
    gripper = GripperStub(command_callback=commands.append)
    gripper.connect()
    gripper.send_position_mm(40.0)
    gripper.send_position_mm(140.0)
    assert commands == [40.0, 140.0]
    assert gripper.get_state() == 1.0
    gripper.disconnect()


def test_unsynced_gripper_dispatches_zero_mm_and_tracks_synced_state():
    commands = []
    gripper = GripperStub(command_callback=commands.append)
    gripper.connect()
    assert gripper.synced is False
    assert gripper.status()["synced"] is False

    # Even though connect() initializes _target_mm=0.0, the first 0 mm command
    # must still reach hardware because the physical jaws may be open.
    gripper.send_position_mm(0.0)
    assert commands == [0.0]
    assert gripper.synced is True

    # Subsequent identical commands are deduplicated once synced.
    gripper.send_position_mm(0.0)
    assert commands == [0.0]

    gripper.disconnect()
    assert gripper.synced is False
