import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[2] / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smolvla = load("smolvla_elfin", "utils/smolvla_elfin.py")
stream = load("camera_stream", "utils/camera_stream.py")


def test_joint_order_and_validation():
    payload = {"stale": False, "age_sec": 0.1, "names": list(reversed(smolvla.JOINTS)),
               "positions": [6, 5, 4, 3, 2, 1]}
    assert smolvla.joint_positions(payload, 0.5)[0] == [1, 2, 3, 4, 5, 6]
    payload["positions"][0] = float("nan")
    with pytest.raises(smolvla.ObservationError, match="non-finite"):
        smolvla.joint_positions(payload, 0.5)
    payload["stale"] = True
    with pytest.raises(smolvla.ObservationError, match="stale"):
        smolvla.joint_positions(payload, 0.5)


def mock_transport(camera_age="0.01", running="true", joint_age=0.01, invalid_jpeg=False):
    _, jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))

    def handle(request):
        if request.url.path == "/api/joint-state":
            return httpx.Response(200, json={"stale": False, "age_sec": joint_age,
                "names": smolvla.JOINTS, "positions": [0] * 6})
        return httpx.Response(200, content=b"bad" if invalid_jpeg else jpeg.tobytes(), headers={
            "X-Frame-Age-Sec": camera_age, "X-Frame-Sequence": "7", "X-Camera-Running": running})
    return httpx.MockTransport(handle)


def test_collect_observation():
    with httpx.Client(transport=mock_transport()) as client:
        observation = smolvla.collect_observation(client, "http://joint", "http://camera", 0.5)
    assert observation["positions"] == [0] * 6
    assert len(observation["cameras"]) == 2
    assert observation["cameras"][0]["sequence"] == 7


@pytest.mark.parametrize("transport", [
    mock_transport(camera_age="1"), mock_transport(running="false"),
    mock_transport(joint_age=1), mock_transport(invalid_jpeg=True),
])
def test_collect_rejects_bad_sources(transport):
    with httpx.Client(transport=transport) as client, pytest.raises(smolvla.ObservationError):
        smolvla.collect_observation(client, "http://joint", "http://camera", 0.5)


def test_collect_rejects_missing_metadata_and_http_errors():
    state = {"stale": False, "age_sec": 0.01, "names": smolvla.JOINTS, "positions": [0] * 6}
    for camera_response in (httpx.Response(200, content=b"image"), httpx.Response(503)):
        transport = httpx.MockTransport(lambda request: (
            httpx.Response(200, json=state) if request.url.path == "/api/joint-state" else camera_response
        ))
        with httpx.Client(transport=transport) as client, pytest.raises(smolvla.ObservationError):
            smolvla.collect_observation(client, "http://joint", "http://camera", 0.5)


def test_snapshot_metadata_is_from_same_frame():
    camera = stream.CameraWorker(0, "unused")
    camera._running = True
    camera._publish(b"jpeg")
    client = stream.create_app([camera], 6081).test_client()
    response = client.get("/snapshot/0")
    assert response.data == b"jpeg"
    assert response.headers["X-Frame-Sequence"] == "1"
    assert float(response.headers["X-Frame-Age-Sec"]) >= 0
    assert response.headers["X-Camera-Running"] == "true"


def test_record_does_not_overwrite_or_fabricate_labels(tmp_path, monkeypatch):
    original_client = httpx.Client
    monkeypatch.setattr(smolvla.httpx, "Client", lambda **kwargs: original_client(transport=mock_transport()))
    args = SimpleNamespace(output=str(tmp_path / "episode"), task="test", fps=100,
                           max_age=0.5, joint_url="http://joint", camera_url="http://camera",
                           timeout=1, duration=0.02)
    smolvla.record(args)
    metadata = json.loads((tmp_path / "episode" / "metadata.json").read_text())
    frame = json.loads((tmp_path / "episode" / "frames.jsonl").read_text().splitlines()[0])
    assert metadata["action_labels"] is None
    assert metadata["gripper_state"] is None
    assert metadata["camera_roles"] == {"camera1": "wrist", "camera2": "scene"}
    assert frame["positions_rad"] == [0] * 6
    assert (tmp_path / "episode" / frame["cameras"][0]["path"]).exists()
    with pytest.raises(FileExistsError):
        smolvla.record(args)
