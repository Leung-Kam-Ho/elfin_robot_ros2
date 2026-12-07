import numpy as np
import pytest

from elfin5_vla_bridge.robot.camera_stub import CameraStub, _resize_to_target, _resolve_v4l2_path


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


def test_resize_to_target_center_crops_16_9_and_uses_inter_area():
    import cv2

    # 1920x1080 (16:9) with white left/right margins and solid blue center 1440x1080
    frame_1080p = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    frame_1080p[:, 240:1680] = (200, 50, 10)
    resized = _resize_to_target(frame_1080p, 640, 480, cv2)
    assert resized.shape == (480, 640, 3)
    # Center-cropping removes the 240px sidebars cleanly with zero white bleed.
    assert np.all(resized == np.array([200, 50, 10], dtype=np.uint8))

    # Exact 4:3 (2048x1536) downscales cleanly with zero cropping.
    frame_3mp = np.full((1536, 2048, 3), 42, dtype=np.uint8)
    resized_3mp = _resize_to_target(frame_3mp, 640, 480, cv2)
    assert resized_3mp.shape == (480, 640, 3)
    assert np.all(resized_3mp == 42)


def test_resolve_v4l2_path_handles_local_nodes_and_urls():
    assert _resolve_v4l2_path("/dev/video2") == "/dev/video2"
    assert _resolve_v4l2_path("0") == "/dev/video0"
    assert _resolve_v4l2_path("http://127.0.0.1:6082/top.mjpeg") is None
