from elfin5_vla_bridge.teleop.keyboard import KeyboardTeleoperator


def test_keyboard_jogs_absolute_targets_with_units_and_limits():
    teleop = KeyboardTeleoperator([0, 0, 0, 0, 0, 0, 70])
    assert teleop.handle_key("1") == [1, 0, 0, 0, 0, 0, 70]
    assert teleop.handle_key("a") == [0, 0, 0, 0, 0, 0, 70]
    assert teleop.handle_key("]") == [0, 0, 0, 0, 0, 0, 75]
    assert teleop.handle_key("[") == [0, 0, 0, 0, 0, 0, 70]


def test_keyboard_jogs_clamp_at_joint_and_gripper_limits():
    teleop = KeyboardTeleoperator([180, 0, 0, 0, 0, 0, 140])
    assert teleop.handle_key("1")[0] == 180
    assert teleop.handle_key("]")[6] == 140
    assert teleop.handle_key("a")[0] == 179
