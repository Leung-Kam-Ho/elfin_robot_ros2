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
        return type("Frame", (), {"rgb": None})()

    def status(self):
        return {}

    def mjpeg_frames(self, _name):
        return iter(())

    def disconnect(self):
        pass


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
