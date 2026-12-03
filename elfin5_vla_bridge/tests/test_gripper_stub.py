import time

import pytest

from elfin5_vla_bridge.robot.gripper_stub import GripperStub, OPEN_FEEDBACK_DELAY_SEC


def test_open_feedback_is_delayed_and_close_feedback_returns_to_zero():
    gripper = GripperStub()
    assert gripper.get_state() == 0.0

    gripper.send_position_mm(140.0)
    assert gripper.get_state() == 0.0
    assert gripper.get_target_mm() == 140.0
    time.sleep(OPEN_FEEDBACK_DELAY_SEC + 0.05)
    assert gripper.get_state() == 1.0

    gripper.send_position_mm(0.0)
    assert gripper.get_state() == 0.0
    gripper.disconnect()


def test_gripper_partial_target_does_not_claim_fully_open_feedback():
    gripper = GripperStub()
    gripper.send_position_mm(80.0)
    assert gripper.get_target_mm() == 80.0
    assert gripper.get_state() == 0.0


def test_gripper_rejects_out_of_range_target():
    gripper = GripperStub()
    with pytest.raises(ValueError, match="0..140 mm"):
        gripper.send_position_mm(141.0)
