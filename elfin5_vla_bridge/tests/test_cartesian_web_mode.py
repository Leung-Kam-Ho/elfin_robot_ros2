import numpy as np
from fastapi.testclient import TestClient

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.web_test.server import create_app


class FakeTransport:
    def __init__(self):
        self.events = []
        self.arm_moving = False

    def connect(self):
        pass

    def read_joint_positions_deg(self):
        return [0.0] * 6

    def read_cartesian_pose_mm_deg(self):
        return [500.0, 0.0, 500.0, 0.0, 0.0, 0.0]

    def start_servo(self, period_sec, lookahead_sec, mode="joint"):
        self.events.append(("start", mode))

    def push_servo_j(self, values):
        self.events.append(("joint", list(values)))

    def push_servo_p(self, values):
        self.events.append(("cartesian", list(values)))

    def send_gripper_position_mm(self, value):
        self.events.append(("gripper", float(value)))

    def check_gripper_ready(self, allow_arm_motion=False):
        self.events.append(("check_gripper_ready", allow_arm_motion))
        if self.arm_moving and not allow_arm_motion:
            raise RuntimeError("Arm is moving; wait for it to stop before commanding Robotiq")

    def move_gripper_position_mm(self, value):
        self.check_gripper_ready()
        self.events.append(("gripper_move", float(value)))

    def stop(self):
        pass

    def disconnect(self):
        pass


class FakeCamera:
    camera_names = ("top", "wrist")

    def connect(self):
        pass

    def read(self, _name):
        return type("Frame", (), {"rgb": np.zeros((480, 640, 3), dtype=np.uint8)})()

    def status(self):
        return {name: {"frames": 1, "last_frame_age_sec": 0.0} for name in self.camera_names}

    def mjpeg_frames(self, _name):
        return iter(())

    def disconnect(self):
        pass


class FakeRecorder:
    def __init__(self, repo_id, root, fps):
        self.repo_id = repo_id
        self.root = root
        self.fps = fps
        self.recording = False
        self.episode_frames = 0
        self.episodes_saved = 0
        self.samples = []

    def start_episode(self, task):
        self.recording = True
        self.task = task
        self.episode_frames = 0
        self.samples = []

    def add_sample(self, state, images):
        self.samples.append((state, images))
        if len(self.samples) > 1:
            self.episode_frames += 1
        return len(self.samples) > 1

    def stop_episode(self):
        self.recording = False
        self.episodes_saved += int(self.episode_frames > 0)
        return self.episode_frames

    def finish(self):
        if self.recording:
            self.stop_episode()


def test_websocket_routes_cartesian_action_through_servo_p():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        connected = client.post("/api/connect")
        assert connected.status_code == 200
        assert connected.json()["cartesian_pose_mm_deg"] == [500.0, 0.0, 500.0, 0.0, 0.0, 0.0]

        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            enabled = client.post(
                "/api/enable",
                json={"confirm_safety": True, "mode": "cartesian"},
            )
            assert enabled.status_code == 200
            socket.send_json(
                {
                    "type": "action",
                    "mode": "cartesian",
                    "action": [501, 0, 500, 0, 0, 0, 0],
                }
            )
            while True:
                message = socket.receive_json()
                if message.get("type") == "telemetry":
                    break

        assert ("start", "cartesian") in transport.events
        assert ("cartesian", [501.0, 0.0, 500.0, 0.0, 0.0, 0.0]) in transport.events
        assert not any(event[0] == "joint" for event in transport.events)


def test_read_only_gripper_mode_commands_gripper_without_starting_arm_stream():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        assert client.post("/api/gripper", json={"position_mm": 60}).status_code == 403

        enabled = client.post("/api/gripper/enable", json={"confirm_safety": True})
        assert enabled.status_code == 200
        assert enabled.json() == {"gripper_control_enabled": True}

        blocked_stream = client.post(
            "/api/enable", json={"confirm_safety": True, "mode": "joint"}
        )
        assert blocked_stream.status_code == 409
        assert "Disable gripper-only mode" in blocked_stream.json()["detail"]

        result = client.post("/api/gripper", json={"position_mm": 60})
        assert result.status_code == 200
        assert result.json()["target_mm"] == 60.0
        assert ("gripper", 60.0) in transport.events
        assert not any(event[0] == "start" for event in transport.events)
        assert not any(event[0] == "joint" for event in transport.events)
        assert robot.streaming is False


def test_read_only_gripper_mode_controls_gripper_while_teach_pendant_moves_arm():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        transport.arm_moving = True
        assert client.post("/api/gripper/enable", json={"confirm_safety": True}).status_code == 200

        result = client.post("/api/gripper", json={"position_mm": 60})
        assert result.status_code == 200
        assert ("gripper", 60.0) in transport.events
        assert robot.streaming is False


def test_web_recording_captures_joint_gripper_and_camera_samples_without_servoj():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot, recording_factory=FakeRecorder)) as client:
        assert client.post("/api/connect").status_code == 200
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            assert client.post(
                "/api/gripper/enable", json={"confirm_safety": True}
            ).status_code == 200
            started = client.post(
                "/api/record/start",
                json={"task": "Move the arm using the pendant"},
            )
            assert started.status_code == 200
            assert started.json()["recording"] is True
            assert client.post("/api/gripper/disable").status_code == 409

            while len(client.app.state.web_recorder.samples) < 2:
                message = socket.receive_json()
                assert message["type"] == "telemetry"
                assert isinstance(message["web_recording"]["ready"], bool)

            saved = client.post("/api/record/stop")
            assert saved.status_code == 200
            assert saved.json()["frames"] == 1
            recorder = client.app.state.web_recorder
            state, images = recorder.samples[0]
            assert state == [0.0] * 6 + [0.0]
            assert set(images) == {"top", "wrist"}
            assert images["top"].shape == (480, 640, 3)
            assert robot.streaming is False

            finished = client.post("/api/record/finish")
            assert finished.status_code == 200
