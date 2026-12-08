import logging
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import SafetyController
from elfin5_vla_bridge.web_test.server import create_app
from elfin5_vla_bridge.web_test.vla_policy import SmolVLAPolicyRuntime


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


class OneShotReadFailureTransport(FakeTransport):
    def __init__(self):
        super().__init__()
        self.fail_next_joint_read = False

    def read_joint_positions_deg(self):
        if self.fail_next_joint_read:
            self.fail_next_joint_read = False
            raise RuntimeError("temporary empty ReadAcsActualPos response")
        return super().read_joint_positions_deg()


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


class FakeVlaController:
    loaded = True
    job_name = "fake-job"
    checkpoint = "/fake/checkpoint"
    dataset_root = "/fake/dataset"
    dataset_repo_id = "local/fake"
    task = "test task"
    device = "cpu"
    last_error = None

    def __init__(self):
        self.active = False
        self.mode = None
        self.last = None

    def start_run(self, mode, initial_state, **_kwargs):
        self.active = True
        self.mode = mode
        self.last = list(initial_state)
        self.start_options = _kwargs

    def next_action(self, _observation, _camera_status):
        return [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0]

    def clamp_preview(self, action):
        return list(action)

    def rate_limit_gripper(self, action):
        return list(action)

    def limit_joint_action(self, action, _previous=None):
        return list(action)

    @property
    def hold_action(self):
        return self.last

    def note_applied(self, action):
        self.last = list(action)

    def check_live_freshness(self):
        pass

    def status(self):
        return {
            "loaded": True,
            "active": self.active,
            "mode": self.mode,
            "job_name": self.job_name,
            "checkpoint": self.checkpoint,
            "dataset_root": self.dataset_root,
            "dataset_repo_id": self.dataset_repo_id,
            "task": self.task,
            "device": self.device,
            "chunk_actions": 1,
            "actions_buffered": 0,
            "inference_pending": False,
            "last_prediction": None,
            "last_applied": self.last,
            "last_error": None,
        }

    def stop_run(self):
        self.active = False
        self.mode = None

    def close(self):
        self.stop_run()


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


def test_web_policy_dry_run_uses_live_camera_without_starting_servoj():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            started = client.post("/api/policy/start", json={"mode": "dry-run"})
            assert started.status_code == 200
            while True:
                message = socket.receive_json()
                if message.get("type") == "telemetry":
                    break
            assert message["vla_policy"]["active"] is True
            assert message["vla_policy"]["live"] is False
            assert robot.streaming is False
            stopped = client.post("/api/policy/stop")
            assert stopped.status_code == 200
        assert not any(event[0] in ("start", "joint") for event in transport.events)


def test_web_policy_live_routes_actions_through_safety_limited_servoj():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            missing_gripper_confirmation = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True},
            )
            assert missing_gripper_confirmation.status_code == 400
            assert robot.streaming is False
            started = client.post(
                "/api/policy/start",
                json={
                    "mode": "live",
                    "confirm_safety": True,
                    "confirm_gripper": True,
                },
            )
            assert started.status_code == 200
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not any(
                event[0] == "joint" and event[1] == [1.0] * 6
                for event in transport.events
            ):
                time.sleep(0.01)
            assert ("joint", [1.0] * 6) in transport.events
            assert ("gripper", 5.0) in transport.events
            assert robot.streaming is True
            stopped = client.post("/api/policy/stop")
            assert stopped.status_code == 200
            assert robot.streaming is False
            assert robot.safety.estop_latched is False
            # Restarting VLA live right after normal Stop VLA should succeed without E-stop reset.
            restarted = client.post(
                "/api/policy/start",
                json={
                    "mode": "live",
                    "confirm_safety": True,
                    "confirm_gripper": True,
                },
            )
            assert restarted.status_code == 200
            assert robot.streaming is True
            # Red SOFTWARE STOP (/api/stop) must still latch E-stop and block restart until reset.
            estop = client.post("/api/stop")
            assert estop.status_code == 200
            assert robot.safety.estop_latched is True
            blocked = client.post(
                "/api/policy/start",
                json={
                    "mode": "live",
                    "confirm_safety": True,
                    "confirm_gripper": True,
                },
            )
            assert blocked.status_code == 409
        assert robot.streaming is False


def test_web_policy_stop_does_not_race_with_websocket_stream_tick():
    class SlowStopTransport(FakeTransport):
        def stop(self):
            # Yield across multiple 15 Hz ticks to expose any stop/stream_tick race.
            time.sleep(0.15)
            super().stop()

    transport = SlowStopTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            for _ in range(2):
                started = client.post(
                    "/api/policy/start",
                    json={
                        "mode": "live",
                        "confirm_safety": True,
                        "confirm_gripper": True,
                    },
                )
                assert started.status_code == 200
                time.sleep(0.1)
                stopped = client.post("/api/policy/stop")
                assert stopped.status_code == 200
                assert robot.streaming is False
                assert robot.safety.estop_latched is False
                assert client.app.state.websocket_active is True


@pytest.mark.parametrize("name,value", [
    ("joint_speed", 1.01), ("joint_speed", 0), ("policy_speed", "nan"),
    ("policy_speed", True), ("policy_speed", None),
])
def test_web_policy_rejects_invalid_speed_options(name, value):
    robot = Elfin5Robot(transport=FakeTransport(), camera=FakeCamera())
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            response = client.post("/api/policy/start", json={"mode": "dry-run", name: value})
            assert response.status_code == 400
            assert robot.streaming is False


def test_web_policy_applies_selected_speeds_to_dry_run():
    robot = Elfin5Robot(transport=FakeTransport(), camera=FakeCamera())
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        controller = FakeVlaController()
        client.app.state.vla_controller = controller
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            response = client.post(
                "/api/policy/start",
                json={"mode": "dry-run", "policy_speed": 0.5, "joint_speed": 0.25},
            )
            assert response.status_code == 200
            assert controller.start_options["policy_speed"] == 0.5
            assert controller.start_options["joint_speed"] == 0.25
            assert client.post("/api/policy/stop").status_code == 200


def test_web_policy_live_routes_reduced_joint_step_through_robot():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport, camera=FakeCamera(), motion_allowed=True, gripper_allowed=True,
    )
    limiter = SmolVLAPolicyRuntime()
    limiter._preview_safety = SafetyController()
    limiter._max_joint_step_deg = robot.safety.max_joint_step_deg
    limiter.joint_speed = 0.25
    controller = FakeVlaController()
    controller.limit_joint_action = limiter.limit_joint_action
    controller.next_action = lambda _obs, _cameras: [10.0] * 6 + [0.0]
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = controller
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            response = client.post("/api/policy/start", json={
                "mode": "live", "confirm_safety": True, "confirm_gripper": True,
                "policy_speed": 0.5, "joint_speed": 0.25,
            })
            assert response.status_code == 200
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and len(
                [event for event in transport.events if event[0] == "joint"]
            ) < 2:
                time.sleep(0.01)
            joints = [event[1] for event in transport.events if event[0] == "joint"]
            assert len(joints) >= 2
            assert joints[1] == pytest.approx([robot.safety.max_joint_step_deg * 0.25] * 6)
            assert client.post("/api/policy/stop").status_code == 200


def test_websocket_disconnect_logs_automatic_recording_stop(caplog):
    robot = Elfin5Robot(
        transport=FakeTransport(),
        camera=FakeCamera(),
        gripper_allowed=True,
    )
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        with TestClient(create_app(robot, recording_factory=FakeRecorder)) as client:
            assert client.post("/api/connect").status_code == 200
            with client.websocket_connect("/ws") as socket:
                assert socket.receive_json()["type"] == "status"
                assert client.post(
                    "/api/gripper/enable", json={"confirm_safety": True}
                ).status_code == 200
                assert client.post(
                    "/api/record/start", json={"task": "test recording"}
                ).status_code == 200
                recorder = client.app.state.web_recorder
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not recorder.samples:
                    message = socket.receive_json()
                    assert message["type"] == "telemetry"
                # Let the handler finish before the TestClient's context manager
                # cancels its own task; otherwise cleanup races with teardown.
                socket.close()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and (
                    client.app.state.websocket_active or recorder.recording
                ):
                    time.sleep(0.01)
                assert client.app.state.websocket_active is False
                assert recorder.recording is False

    assert "Web recording auto-stopped because control WebSocket ended" in caplog.text
    assert "client disconnected" in caplog.text


def test_transient_joint_read_error_does_not_stop_recording(caplog):
    transport = OneShotReadFailureTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        gripper_allowed=True,
    )
    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        with TestClient(create_app(robot, recording_factory=FakeRecorder)) as client:
            assert client.post("/api/connect").status_code == 200
            with client.websocket_connect("/ws") as socket:
                assert socket.receive_json()["type"] == "status"
                assert client.post(
                    "/api/gripper/enable", json={"confirm_safety": True}
                ).status_code == 200
                assert client.post(
                    "/api/record/start", json={"task": "test recording"}
                ).status_code == 200
                recorder = client.app.state.web_recorder
                transport.fail_next_joint_read = True

                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not any(
                    "Skipping read-only telemetry tick" in record.message
                    for record in caplog.records
                ):
                    message = socket.receive_json()
                    assert message["type"] == "telemetry"

                assert any(
                    "Skipping read-only telemetry tick" in record.message
                    for record in caplog.records
                )
                assert recorder.recording is True
                assert client.post("/api/record/stop").status_code == 200


def test_servo_lookahead_defaults_to_018_and_is_configurable():
    recorded_lookaheads = []

    class LookaheadTransport(FakeTransport):
        def start_servo(self, period_sec, lookahead_sec, mode="joint"):
            recorded_lookaheads.append((mode, lookahead_sec))
            super().start_servo(period_sec, lookahead_sec, mode=mode)

    transport = LookaheadTransport()
    robot = Elfin5Robot(transport=transport, camera=FakeCamera(), motion_allowed=True)
    robot.connect()
    robot.start_streaming(mode="joint")
    robot.stop(latch=False)
    assert recorded_lookaheads == [("joint", 0.18)]

    custom = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        servo_lookahead_sec=0.2,
    )
    custom.connect()
    custom.start_streaming(mode="cartesian")
    custom.stop(latch=False)
    assert recorded_lookaheads[-1] == ("cartesian", 0.2)


def test_vla_websocket_paces_ticks_close_to_15hz_under_tcp_latency():
    class LatencyTransport(FakeTransport):
        def __init__(self):
            super().__init__()
            self.push_times = []

        def read_joint_positions_deg(self):
            time.sleep(0.015)
            return super().read_joint_positions_deg()

        def push_servo_j(self, positions_deg):
            time.sleep(0.010)
            self.push_times.append(time.monotonic())
            super().push_servo_j(positions_deg)

    transport = LatencyTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            started = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True, "confirm_gripper": True},
            )
            assert started.status_code == 200
            for _ in range(5):
                message = socket.receive_json()
                assert message["type"] == "telemetry"
            assert client.post("/api/policy/stop").status_code == 200

    # Ignore the initial hold push from enable_streaming; measure live 15 Hz ticks.
    tick_times = transport.push_times[1:]
    assert len(tick_times) >= 4
    intervals = [b - a for a, b in zip(tick_times, tick_times[1:])]
    avg_interval = sum(intervals) / len(intervals)
    # Previously, wait_for(timeout=period) + 25 ms TCP work stretched intervals to ~92 ms.
    # With deadline scheduling, average interval stays near 66.7 ms (15 Hz).
    assert 0.055 <= avg_interval <= 0.080


def test_stray_manual_action_during_vla_stop_does_not_kill_websocket():
    class SlowStopTransport(FakeTransport):
        def stop(self):
            time.sleep(0.15)
            super().stop()

    robot = Elfin5Robot(
        transport=SlowStopTransport(),
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            started = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True, "confirm_gripper": True},
            )
            assert started.status_code == 200
            assert socket.receive_json()["type"] == "telemetry"

            # Simulate browser sending a stray manual action while /api/policy/stop is in flight.
            import threading

            stop_result = {}

            def run_stop():
                stop_result["response"] = client.post("/api/policy/stop")

            thread = threading.Thread(target=run_stop)
            thread.start()
            time.sleep(0.03)
            socket.send_json({"type": "action", "mode": "joint", "action": [0.0] * 7})
            thread.join(timeout=2.0)

            assert stop_result["response"].status_code == 200
            status = client.get("/api/status").json()
            assert client.app.state.websocket_active is True
            assert status["streaming"] is False
            assert status["estop_latched"] is False


def test_live_vla_start_auto_syncs_unsynced_gripper_once_and_not_in_dry_run():
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    controller = FakeVlaController()
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        assert robot.gripper.synced is False
        client.app.state.vla_controller = controller
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"

            # Dry-run never commands the physical gripper.
            dry = client.post("/api/policy/start", json={"mode": "dry-run"})
            assert dry.status_code == 200
            assert robot.gripper.synced is False
            assert [e for e in transport.events if e[0] == "gripper_move"] == []
            assert client.post("/api/policy/stop").status_code == 200

            # First live run auto-syncs the unsynced physical gripper to 80 mm
            # before capturing initial_state and starting ServoJ.
            live1 = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True, "confirm_gripper": True},
            )
            assert live1.status_code == 200
            assert robot.gripper.synced is True
            assert robot.gripper.get_target_mm() == 80.0
            assert live1.json()["gripper_synced"] is True
            assert controller.last[6] == 80.0
            gripper_moves = [e for e in transport.events if e[0] == "gripper_move"]
            assert gripper_moves == [("gripper_move", 80.0)]
            assert client.post("/api/policy/stop").status_code == 200

            # Second live run does not re-sync because the gripper is already synced.
            live2 = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True, "confirm_gripper": True},
            )
            assert live2.status_code == 200
            assert [e for e in transport.events if e[0] == "gripper_move"] == [
                ("gripper_move", 80.0)
            ]
            assert client.post("/api/policy/stop").status_code == 200


def test_live_vla_gripper_sync_can_be_disabled_via_env(monkeypatch):
    monkeypatch.setenv("ELFIN_VLA_GRIPPER_SYNC_MM", "off")
    transport = FakeTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    with TestClient(create_app(robot)) as client:
        assert client.post("/api/connect").status_code == 200
        client.app.state.vla_controller = FakeVlaController()
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json()["type"] == "status"
            live = client.post(
                "/api/policy/start",
                json={"mode": "live", "confirm_safety": True, "confirm_gripper": True},
            )
            assert live.status_code == 200
            assert [e for e in transport.events if e[0] == "gripper_move"] == []
            assert client.post("/api/policy/stop").status_code == 200


def test_gripper_timeout_during_live_vla_holds_arm_until_retry():
    class FlakyGripperTransport(FakeTransport):
        def __init__(self):
            super().__init__()
            self.fail_next_send = True

        def send_gripper_position_mm(self, value):
            if self.fail_next_send:
                self.fail_next_send = False
                raise TimeoutError("Robotiq Modbus timed out")
            super().send_gripper_position_mm(value)

    transport = FlakyGripperTransport()
    robot = Elfin5Robot(
        transport=transport,
        camera=FakeCamera(),
        motion_allowed=True,
        gripper_allowed=True,
    )
    robot.gripper_retry_cooldown_sec = 0.2
    robot.connect()
    robot.gripper.set_command_echo_mm(80.0)
    robot.start_streaming("joint")
    # Trigger a gripper close that times out on first send.
    robot.send_action([0.0] * 6 + [20.0])
    assert robot.gripper_retry_pending is True
    assert robot.pending_gripper_target_mm == 20.0

    # Once cooldown passes and retry succeeds, pending state clears.
    time.sleep(0.22)
    robot.send_action([0.0] * 6 + [20.0])
    assert robot.gripper_retry_pending is False
    assert robot.pending_gripper_target_mm is None
    assert ("gripper", 20.0) in transport.events
    robot.stop(latch=False)
