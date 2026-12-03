import pytest

from elfin5_vla_bridge.robot.camera_stub import CameraStub


def test_camera_interface_uses_capture_devices_and_is_readable_without_connecting():
    cameras = CameraStub(devices={"wrist": "/dev/video0", "top": "/dev/video2"})

    assert cameras.target_fps == 15
    assert (cameras.width, cameras.height) == (640, 480)
    assert cameras.status()["wrist"]["device"] == "/dev/video0"
    assert cameras.status()["top"]["device"] == "/dev/video2"
    assert cameras.read("wrist").rgb is None
    with pytest.raises(ValueError, match="top or wrist"):
        cameras.read("metadata")
    with pytest.raises(ValueError, match="standardized at 640x480@15"):
        CameraStub(fps=30)
