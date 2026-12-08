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


def test_clean_dataset_preserves_post_close_dwell_while_trimming_other_idle():
    from scripts.clean_elfin5_dataset import select_kept_indices

    # 30 frames: arm moves to grasp (0..4), closes gripper at frame 5 (80 -> 20 mm),
    # waits 20 idle frames (6..25) for physical jaw closing, then lifts (26..29).
    states = np.zeros((30, 7), dtype=np.float32)
    states[:, 6] = 80.0
    for i in range(5):
        states[i, 0] = float(i)
    states[5:, 0] = 4.0
    states[6:, 6] = 20.0
    for i in range(26, 30):
        states[i, 0] = 4.0 + float(i - 25)
    actions = np.vstack([states[1:], states[-1:]])

    kept = select_kept_indices(
        states,
        actions,
        max_mid_idle_run=1,
        gripper_close_dwell_frames=18,
    )
    # 18 of the 20 post-close idle frames are preserved instead of collapsing to 1.
    post_close_idle_kept = [i for i in kept if 6 <= i <= 24]
    assert len(post_close_idle_kept) == 18
