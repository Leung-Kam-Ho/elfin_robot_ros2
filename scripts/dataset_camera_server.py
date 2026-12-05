#!/usr/bin/env python3
"""Serve recorded LeRobot episode frames as 15 FPS HTTP MJPEG streams.

Useful for Mode 2 (Hybrid) Gazebo testing: point ``ELFIN_CAMERA_TOP_DEVICE`` and
``ELFIN_CAMERA_WRIST_DEVICE`` at this server while pointing
``ELFIN_TCP_ROBOT_IP/PORT`` at Gazebo (127.0.0.1:10004) so a real-trained
SmolVLA sees in-distribution office images while driving the simulated Elfin5.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _to_bgr_640x480(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if bgr.shape[1] != 640 or bgr.shape[0] != 480:
        bgr = cv2.resize(bgr, (640, 480))
    return bgr


class EpisodeFrameStore:
    """Pre-encoded JPEG frames for one LeRobot episode."""

    def __init__(
        self,
        repo_id: str,
        root: Path,
        episode: int,
        fps: float = 15.0,
        loop: bool = True,
        jpeg_quality: int = 85,
    ) -> None:
        from lerobot.datasets import LeRobotDataset

        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=root,
            episodes=[episode],
            return_uint8=True,
        )
        if len(dataset) == 0:
            raise ValueError(f"Episode {episode} in {root} contains no frames")
        self.repo_id = repo_id
        self.root = str(root)
        self.episode = int(episode)
        self.fps = float(fps)
        self.loop = bool(loop)
        self.frames: dict[str, list[bytes]] = {"top": [], "wrist": []}
        self.states: list[list[float]] = []

        for idx in range(len(dataset)):
            sample = dataset[idx]
            state = sample["observation.state"]
            if hasattr(state, "detach"):
                state = state.detach().cpu().numpy()
            self.states.append([float(x) for x in state.tolist()])
            for cam in ("top", "wrist"):
                bgr = _to_bgr_640x480(sample[f"observation.images.{cam}"])
                ok, encoded = cv2.imencode(
                    ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                )
                if not ok:
                    raise RuntimeError(f"Failed to JPEG-encode {cam} frame {idx}")
                self.frames[cam].append(encoded.tobytes())

        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._manual_index: int | None = None

    @property
    def num_frames(self) -> int:
        return len(self.frames["top"])

    def current_index(self) -> int:
        with self._lock:
            if self._manual_index is not None:
                return max(0, min(self.num_frames - 1, self._manual_index))
            elapsed = max(0.0, time.monotonic() - self._start_time)
            step = int(elapsed * self.fps)
            if self.loop:
                return step % self.num_frames
            return min(step, self.num_frames - 1)

    def reset_clock(self, frame_index: int = 0) -> None:
        with self._lock:
            self._manual_index = None
            self._start_time = time.monotonic() - max(0, int(frame_index)) / self.fps

    def set_manual_index(self, frame_index: int | None) -> None:
        with self._lock:
            self._manual_index = None if frame_index is None else int(frame_index)

    def get_jpeg(self, cam: str) -> tuple[bytes, int]:
        idx = self.current_index()
        return self.frames[cam][idx], idx


def make_server(store: EpisodeFrameStore, host: str, port: int) -> ThreadingHTTPServer:
    period = 1.0 / max(1.0, store.fps)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/status", "/healthz"):
                idx = store.current_index()
                self._send_json(
                    200,
                    {
                        "repo_id": store.repo_id,
                        "root": store.root,
                        "episode": store.episode,
                        "num_frames": store.num_frames,
                        "frame_index": idx,
                        "initial_state": store.states[0],
                        "fps": store.fps,
                        "loop": store.loop,
                    },
                )
                return

            if path in ("/top.jpg", "/wrist.jpg"):
                cam = "top" if path == "/top.jpg" else "wrist"
                jpeg, _ = store.get_jpeg(cam)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return

            if path in ("/top.mjpg", "/wrist.mjpg"):
                cam = "top" if path == "/top.mjpg" else "wrist"
                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                try:
                    while True:
                        t0 = time.monotonic()
                        jpeg, _ = store.get_jpeg(cam)
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: "
                            + str(len(jpeg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                        sleep_for = period - (time.monotonic() - t0)
                        if sleep_for > 0:
                            time.sleep(sleep_for)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if path == "/seek":
                frame_index = payload.get("frame_index", 0)
                if payload.get("hold", False):
                    store.set_manual_index(int(frame_index))
                else:
                    store.reset_clock(int(frame_index))
                self._send_json(200, {"ok": True, "frame_index": store.current_index()})
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="local/elfin5-yellow-merged")
    parser.add_argument("--root", type=Path, default=Path("data/elfin5-yellow-merged"))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6083)
    args = parser.parse_args()

    print(
        f"Loading episode {args.episode} from {args.root}...",
        flush=True,
    )
    store = EpisodeFrameStore(
        repo_id=args.repo_id,
        root=args.root,
        episode=args.episode,
        fps=args.fps,
        loop=not args.no_loop,
    )
    server = make_server(store, args.host, args.port)
    print(
        f"Serving {store.num_frames} frames at {args.fps:g} FPS on "
        f"http://{args.host}:{args.port}/top.mjpg and /wrist.mjpg",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
