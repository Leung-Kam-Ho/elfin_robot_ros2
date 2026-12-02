#!/usr/bin/env python3
"""Read-only Elfin observation recording and experimental SmolVLA inference.

No robot commands are sent. See docs/smolvla.md for setup and limitations.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np

JOINTS = ["elfin_joint{}".format(i) for i in range(1, 7)]


class ObservationError(RuntimeError):
    pass


def joint_positions(payload, max_age):
    """Validate API data and return six joints in the model's fixed order."""
    if not isinstance(payload, dict):
        raise ObservationError("invalid joint state response")
    age = payload.get("age_sec")
    if payload.get("stale") is not False or not isinstance(age, (int, float)):
        raise ObservationError("joint state is missing freshness information or is stale")
    if not math.isfinite(age) or age < 0 or age > max_age:
        raise ObservationError("joint state is too old")
    names, positions = payload.get("names"), payload.get("positions")
    if not isinstance(names, list) or not isinstance(positions, list) or len(names) != len(positions):
        raise ObservationError("invalid joint names/positions")
    if any(names.count(name) != 1 for name in JOINTS):
        raise ObservationError("joint state must contain each Elfin joint exactly once")
    try:
        values = [float(positions[names.index(name)]) for name in JOINTS]
    except (TypeError, ValueError):
        raise ObservationError("invalid joint position") from None
    if not all(math.isfinite(value) for value in values):
        raise ObservationError("non-finite joint position")
    return values, float(age)


def collect_observation(client, joint_url, camera_url, max_age):
    """Fetch approximately aligned sources; reject unavailable or old data."""
    started = time.monotonic()
    try:
        response = client.get(joint_url.rstrip("/") + "/api/joint-state")
        response.raise_for_status()
        state = response.json()
        positions, state_age = joint_positions(state, max_age)
        cameras = []
        for index in range(2):
            response = client.get(camera_url.rstrip("/") + "/snapshot/{}".format(index))
            response.raise_for_status()
            try:
                age = float(response.headers["X-Frame-Age-Sec"])
                sequence = int(response.headers["X-Frame-Sequence"])
                running = response.headers["X-Camera-Running"] == "true"
            except (KeyError, ValueError):
                raise ObservationError("camera server lacks frame metadata; restart camera_stream.py") from None
            if not running or not math.isfinite(age) or age < 0 or age > max_age:
                raise ObservationError("camera {} is stopped or its frame is stale".format(index))
            jpeg = response.content
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ObservationError("camera {} returned an invalid JPEG".format(index))
            cameras.append({"jpeg": jpeg, "image": image, "age_sec": age, "sequence": sequence})
    except (httpx.HTTPError, ValueError) as exc:
        raise ObservationError("observation request failed: {}".format(exc)) from exc

    # Adding the whole acquisition duration is conservative for every source.
    elapsed = time.monotonic() - started
    if state_age + elapsed > max_age or any(c["age_sec"] + elapsed > max_age for c in cameras):
        raise ObservationError("observation became stale during acquisition")
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition_duration_sec": elapsed,
        "joint_state": state,
        "positions": positions,
        "cameras": cameras,
    }


class TrajectoryRecorder:
    """Copy the API's ordered trajectory telemetry without sending commands."""

    def __init__(self, client, joint_url, output):
        self.client = client
        self.url = joint_url.rstrip("/") + "/api/trajectory-events"
        self.output = output
        self.cursor = None
        self.stream_id = None
        self.faults = None
        self.active_goals = []
        self.count = 0

    def poll(self):
        try:
            response = self.client.get(self.url, params={} if self.cursor is None else {"after": self.cursor})
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ObservationError("trajectory telemetry unavailable: {}".format(exc)) from exc
        if not isinstance(body, dict) or body.get("publisher_count") != 1:
            raise ObservationError("expected one trajectory telemetry publisher; rebuild/restart the Docker stack")
        if not isinstance(body.get("stream_id"), str) or not isinstance(body.get("cursor"), int) or not isinstance(body.get("faults"), int):
            raise ObservationError("invalid trajectory telemetry response")
        if not isinstance(body.get("active_goal_ids"), list) or not isinstance(body.get("events"), list):
            raise ObservationError("invalid trajectory telemetry response")
        if self.cursor is None:
            if body["active_goal_ids"]:
                raise ObservationError("start recording while the arm is idle, before executing a MoveIt goal")
            self.stream_id, self.faults, self.cursor = body["stream_id"], body["faults"], body["cursor"]
        else:
            if body["stream_id"] != self.stream_id or body["faults"] != self.faults:
                raise ObservationError("trajectory telemetry restarted or lost events")
            cursor = self.cursor
            for entry in body["events"]:
                if not isinstance(entry, dict) or entry.get("cursor") != cursor + 1 or not isinstance(entry.get("event"), dict):
                    raise ObservationError("trajectory telemetry has a missing or invalid event")
                self.output.write(json.dumps(entry, allow_nan=False) + "\n")
                self.output.flush()
                cursor += 1
                self.count += 1
            if cursor != body["cursor"]:
                raise ObservationError("trajectory telemetry cursor mismatch")
            self.cursor = cursor
        self.active_goals = body["active_goal_ids"]


def record(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for index in range(2):
        (output / "camera{}".format(index + 1)).mkdir()
    metadata = {
        "format": "elfin-observations-v1",
        "task": args.task,
        "joint_names": JOINTS,
        "joint_units": "radians",
        "camera_mapping": {"camera1": "snapshot/0", "camera2": "snapshot/1"},
        "camera_roles": {"camera1": "wrist", "camera2": "scene"},
        "joint_url": args.joint_url,
        "camera_url": args.camera_url,
        "target_fps": args.fps,
        "max_age_sec": args.max_age,
        "action_labels": None,
        "gripper_state": None,
        "trajectory_events": "trajectory_events.jsonl" if args.capture_actions else None,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start = time.monotonic()
    count = 0
    print("Recording to {} (Ctrl+C to stop)".format(output), flush=True)
    from contextlib import ExitStack

    with ExitStack() as stack:
        client = stack.enter_context(httpx.Client(timeout=args.timeout, trust_env=False))
        manifest = stack.enter_context((output / "frames.jsonl").open("x"))
        events = None
        if args.capture_actions:
            event_file = stack.enter_context((output / "trajectory_events.jsonl").open("x"))
            events = TrajectoryRecorder(client, args.joint_url, event_file)
        recording_error = None
        try:
            if events:
                events.poll()
                print("Trajectory telemetry connected; start MoveIt execution now.", flush=True)
            start = time.monotonic()
            while time.monotonic() - start < args.duration:
                tick = time.monotonic()
                if events:
                    events.poll()
                observation = collect_observation(client, args.joint_url, args.camera_url, args.max_age)
                frame = {
                    "index": count,
                    "elapsed_sec": tick - start,
                    "time_utc": observation["time_utc"],
                    "acquisition_duration_sec": observation["acquisition_duration_sec"],
                    "joint_state": observation["joint_state"],
                    "positions_rad": observation["positions"],
                    "cameras": [],
                }
                for index, camera in enumerate(observation["cameras"]):
                    path = Path("camera{}".format(index + 1)) / "{:06d}.jpg".format(count)
                    (output / path).write_bytes(camera["jpeg"])
                    frame["cameras"].append({"path": str(path), "sequence": camera["sequence"], "age_sec": camera["age_sec"]})
                manifest.write(json.dumps(frame, allow_nan=False) + "\n")
                manifest.flush()
                count += 1
                delay = 1.0 / args.fps - (time.monotonic() - tick)
                if delay > 0:
                    time.sleep(delay)
        except Exception as exc:
            recording_error = str(exc)
            raise
        finally:
            if events:
                try:
                    events.poll()
                except ObservationError as exc:
                    print("Final trajectory event collection failed: {}".format(exc), file=sys.stderr)
                    if recording_error is None:
                        recording_error = str(exc)
                metadata["trajectory_recording_error"] = recording_error
                metadata["trajectory_event_count"] = events.count
                metadata["trajectory_active_goals_at_stop"] = events.active_goals
                (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                print("Saved {} trajectory events.".format(events.count), file=sys.stderr)
                if not events.count:
                    print("Warning: no trajectory events recorded.", file=sys.stderr)
                if events.active_goals:
                    print("Warning: trajectory still active at recording stop; outcome may be missing.", file=sys.stderr)
                if recording_error and sys.exc_info()[0] is None:
                    raise ObservationError(recording_error)
    print("Recorded {} observations; raw trajectory events: {}. No gripper state or per-frame action labels.".format(count, events.count if events else 0))


def dry_run(args):
    try:
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError as exc:
        raise ObservationError("SmolVLA dependencies unavailable: {}. See docs/smolvla.md".format(exc)) from exc

    print("EXPERIMENTAL: predictions are not validated Elfin commands and will never be executed.", file=sys.stderr)
    config = PreTrainedConfig.from_pretrained(args.policy)
    if config.type != "smolvla":
        raise ObservationError("checkpoint is not a SmolVLA policy")
    expected = config.input_features or {}
    state_feature = expected.get("observation.state")
    if state_feature is None or tuple(state_feature.shape) != (6,):
        raise ObservationError("checkpoint must accept exactly six joint state values")
    camera_keys = {"observation.images.camera1", "observation.images.camera2"}
    if not camera_keys.issubset(expected):
        raise ObservationError("checkpoint must accept camera1 and camera2")
    config.device = args.device
    policy = SmolVLAPolicy.from_pretrained(args.policy, config=config)
    policy.to(args.device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    with httpx.Client(timeout=args.timeout, trust_env=False) as client:
        observation = collect_observation(client, args.joint_url, args.camera_url, args.max_age)
    batch = {"observation.state": torch.tensor(observation["positions"], dtype=torch.float32), "task": args.task}
    for index, camera in enumerate(observation["cameras"], 1):
        rgb = cv2.cvtColor(camera["image"], cv2.COLOR_BGR2RGB)
        batch["observation.images.camera{}".format(index)] = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        prediction = postprocessor(policy.select_action(preprocessor(batch)))
    values = prediction.detach().cpu().reshape(-1).tolist()
    if not all(math.isfinite(value) for value in values):
        raise ObservationError("policy returned non-finite output")
    print(json.dumps({"policy": args.policy, "task": args.task, "prediction": values,
                      "warning": "unvalidated policy output; not robot commands"}))


def positive(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "dry-run"):
        sub = commands.add_parser(name)
        sub.add_argument("--task", required=True, help="natural-language task description")
        sub.add_argument("--joint-url", default="http://localhost:5001")
        sub.add_argument("--camera-url", default="http://localhost:6081")
        sub.add_argument("--max-age", type=positive, default=0.5, help="maximum conservative source age in seconds")
        sub.add_argument("--timeout", type=positive, default=3.0)
        if name == "record":
            sub.add_argument("--output", required=True, help="new episode directory (must not exist)")
            sub.add_argument("--duration", type=positive, default=30.0)
            sub.add_argument("--fps", type=positive, default=5.0)
            sub.add_argument("--capture-actions", action="store_true", help="record adapter trajectory telemetry; requires updated Docker stack")
        else:
            sub.add_argument("--policy", default="lerobot/smolvla_base")
            sub.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    args = parser.parse_args(argv)
    if not args.task.strip():
        parser.error("--task must not be empty")
    try:
        (record if args.command == "record" else dry_run)(args)
    except (ObservationError, OSError) as exc:
        print("Error: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
