#!/usr/bin/env python3
"""Capture V4L2 cameras and serve them as MJPEG streams over HTTP.

The script reads ``/dev/video0`` and ``/dev/video1`` through small ``ffmpeg``
subprocesses and exposes the resulting MJPEG streams with Flask:

    http://localhost:6081/           both cameras side by side
    http://localhost:6081/stream/0   camera 0 only
    http://localhost:6081/stream/1   camera 1 only
    http://localhost:6081/snapshot/0 single JPEG snapshot
    http://localhost:6081/healthz    stream status as JSON

Usage:
    uv run python utils/camera_stream.py
    python utils/camera_stream.py --devices /dev/video0 /dev/video1 --port 6081

Requires ``ffmpeg`` and Flask (already a project dependency).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import List, Optional, Tuple

try:
    from flask import Flask, Response, jsonify, render_template_string
except ImportError:  # pragma: no cover - only hit when Flask is not installed
    raise SystemExit(
        "Flask is required to serve the camera streams. "
        "Install it with 'uv sync' (or 'pip install flask')."
    )

LOGGER = logging.getLogger("camera-stream")

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
# Drop malformed data instead of buffering forever when no valid frame appears.
MAX_BUFFER_BYTES = 8 * 1024 * 1024
RESTART_DELAY_SEC = 2.0
SNAPSHOT_TIMEOUT_SEC = 1.0

INDEX_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Elfin camera streams</title>
  <style>
    body {
      margin: 0;
      padding: 1.5rem;
      background: #14171c;
      color: #e8ecf1;
      font-family: system-ui, sans-serif;
    }
    h1 { margin: 0 0 0.25rem; font-size: 1.4rem; }
    p.hint { margin: 0 0 1.25rem; color: #93a0b1; font-size: 0.9rem; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1rem;
    }
    figure { margin: 0; }
    figcaption {
      margin-bottom: 0.4rem;
      font-size: 0.95rem;
      color: #c8d2df;
    }
    code { color: #7fd1ff; }
    img {
      width: 100%;
      display: block;
      background: #000;
      border: 1px solid #2b323c;
      border-radius: 6px;
    }
  </style>
</head>
<body>
  <h1>Elfin camera streams</h1>
  <p class="hint">
    MJPEG server on port {{ port }}:
    <code>/stream/&lt;index&gt;</code>,
    <code>/snapshot/&lt;index&gt;</code>,
    <code>/healthz</code>
  </p>
  <div class="grid">
    {% for camera in cameras %}
    <figure>
      <figcaption>
        {{ camera.label }} &mdash; <code>{{ camera.device }}</code>
      </figcaption>
      <img src="/stream/{{ loop.index0 }}" alt="{{ camera.label }}">
    </figure>
    {% endfor %}
  </div>
</body>
</html>
"""


class CameraWorker:
    """Continuously capture one V4L2 device and keep its latest JPEG frame."""

    def __init__(
        self,
        index: int,
        device: str,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        quality: int = 5,
        ffmpeg: str = "ffmpeg",
    ) -> None:
        self.index = index
        self.device = device
        self.label = "Camera {}".format(index)
        self.width = width
        self.height = height
        self.fps = fps
        self.quality = quality
        self.ffmpeg = ffmpeg

        self._condition = threading.Condition()
        self._frame: Optional[bytes] = None
        self._seq = 0
        self._frame_time: Optional[float] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="camera-{}".format(index), daemon=True
        )
        self._proc: Optional[subprocess.Popen] = None
        self._last_error: Optional[str] = None
        self._last_logged_error: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._thread.start()
        LOGGER.info("Capturing camera %d from %s", self.index, self.device)

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()

        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    # -- frames ------------------------------------------------------------

    def wait_for_frame(
        self, last_seq: int, timeout: float
    ) -> Tuple[Optional[bytes], int]:
        """Wait until a frame newer than ``last_seq`` is available."""
        with self._condition:
            if self._seq == last_seq:
                self._condition.wait(timeout)
            return self._frame, self._seq

    def snapshot(self, timeout: float = SNAPSHOT_TIMEOUT_SEC) -> Optional[bytes]:
        """Return the newest frame, waiting briefly for the first one."""
        with self._condition:
            if self._frame is None:
                self._condition.wait(timeout)
            return self._frame

    def status(self) -> dict:
        proc = self._proc
        with self._condition:
            frame_age = (
                round(time.monotonic() - self._frame_time, 3)
                if self._frame_time is not None
                else None
            )
            return {
                "index": self.index,
                "device": self.device,
                "running": proc is not None and proc.poll() is None,
                "frames": self._seq,
                "last_frame_age_sec": frame_age,
                "last_error": self._last_error,
            }

    # -- capture loop ------------------------------------------------------

    def _command(self) -> List[str]:
        return [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-fflags",
            "nobuffer",
            "-f",
            "v4l2",
            "-framerate",
            str(self.fps),
            "-video_size",
            "{}x{}".format(self.width, self.height),
            "-i",
            self.device,
            "-an",
            "-f",
            "mjpeg",
            "-q:v",
            str(self.quality),
            "pipe:1",
        ]

    def _run(self) -> None:
        while not self._stop.is_set():
            if not os.path.exists(self.device):
                self._log_error(
                    "{} does not exist; retrying in {:.0f}s".format(
                        self.device, RESTART_DELAY_SEC
                    ),
                    rate_limited=True,
                )
                self._stop.wait(RESTART_DELAY_SEC)
                continue

            try:
                proc = subprocess.Popen(
                    self._command(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                )
            except OSError as exc:
                self._log_error(
                    "Could not start ffmpeg for {}: {}".format(self.device, exc),
                    rate_limited=True,
                )
                self._stop.wait(RESTART_DELAY_SEC)
                continue

            self._proc = proc
            self._last_error = None
            self._last_logged_error = None
            LOGGER.info("Camera %d: ffmpeg started (pid %d)", self.index, proc.pid)
            stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name="camera-{}-stderr".format(self.index),
                daemon=True,
            )
            stderr_thread.start()

            try:
                if proc.stdout is not None:
                    self._read_frames(proc.stdout)
            finally:
                returncode = proc.wait()
                self._proc = None
                stderr_thread.join(timeout=1.0)

            if self._stop.is_set():
                break

            detail = " ({})".format(self._last_error) if self._last_error else ""
            self._log_error(
                "ffmpeg for {} exited with code {}{}; retrying in {:.0f}s".format(
                    self.device, returncode, detail, RESTART_DELAY_SEC
                ),
                rate_limited=True,
            )
            self._stop.wait(RESTART_DELAY_SEC)

        self._proc = None

    def _read_frames(self, stream) -> None:
        buffer = bytearray()
        while not self._stop.is_set():
            chunk = stream.read(4096)
            if not chunk:
                break

            buffer.extend(chunk)
            while True:
                start = buffer.find(JPEG_SOI)
                if start < 0:
                    # Keep the final byte: it may be the first half of a marker.
                    if len(buffer) > 1:
                        del buffer[:-1]
                    break

                end = buffer.find(JPEG_EOI, start + 2)
                if end < 0:
                    if start:
                        del buffer[:start]
                    if len(buffer) > MAX_BUFFER_BYTES:
                        LOGGER.warning(
                            "Camera %d: dropping oversized JPEG buffer", self.index
                        )
                        buffer.clear()
                    break

                frame = bytes(buffer[start : end + 2])
                del buffer[: end + 2]
                self._publish(frame)

    def _publish(self, frame: bytes) -> None:
        with self._condition:
            self._frame = frame
            self._seq += 1
            self._frame_time = time.monotonic()
            self._condition.notify_all()

    def _drain_stderr(self, pipe) -> None:
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, b""):
                line = raw_line.decode("utf-8", "replace").strip()
                if line:
                    self._last_error = line
                    LOGGER.debug("Camera %d ffmpeg: %s", self.index, line)
        finally:
            pipe.close()

    def _log_error(self, message: str, rate_limited: bool = False) -> None:
        # Log the first occurrence and then only when the message changes, so a
        # missing or busy camera does not flood the console every two seconds.
        if rate_limited and message == self._last_logged_error:
            return
        self._last_logged_error = message
        self._last_error = message
        LOGGER.error(message)


def _mjpeg_generator(camera: CameraWorker):
    last_seq = -1
    while True:
        frame, seq = camera.wait_for_frame(last_seq, timeout=5.0)
        if frame is None or seq == last_seq:
            continue
        last_seq = seq
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
            + frame
            + b"\r\n"
        )


def create_app(cameras: List[CameraWorker], port: int) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string(INDEX_TEMPLATE, cameras=cameras, port=port)

    @app.route("/stream/<int:index>")
    def stream(index: int):
        camera = _camera_at(cameras, index)
        response = Response(
            _mjpeg_generator(camera),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        return response

    @app.route("/snapshot/<int:index>")
    def snapshot(index: int):
        camera = _camera_at(cameras, index)
        frame = camera.snapshot()
        if frame is None:
            return Response("No frame captured yet\n", status=503, mimetype="text/plain")
        return Response(frame, mimetype="image/jpeg")

    @app.route("/healthz")
    def healthz():
        return jsonify(
            {
                "port": port,
                "cameras": [camera.status() for camera in cameras],
            }
        )

    return app


def _camera_at(cameras: List[CameraWorker], index: int) -> CameraWorker:
    if index < 0 or index >= len(cameras):
        from flask import abort

        abort(404)
    return cameras[index]


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _port(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return parsed


def _quality(value: str) -> int:
    parsed = _positive_int(value)
    if parsed < 2 or parsed > 31:
        raise argparse.ArgumentTypeError("must be between 2 and 31")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camera_stream.py",
        description=(
            "Capture V4L2 cameras and serve them as MJPEG streams over HTTP "
            "(default: http://localhost:6081/)."
        ),
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["/dev/video0", "/dev/video1"],
        metavar="DEVICE",
        help="V4L2 devices to capture (default: /dev/video0 /dev/video1)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="address to bind (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=6081,
        help="HTTP port (default: %(default)s)",
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        default=640,
        help="capture width in pixels (default: %(default)s)",
    )
    parser.add_argument(
        "--height",
        type=_positive_int,
        default=480,
        help="capture height in pixels (default: %(default)s)",
    )
    parser.add_argument(
        "--fps",
        type=_positive_int,
        default=15,
        help="capture frame rate (default: %(default)s)",
    )
    parser.add_argument(
        "--quality",
        type=_quality,
        default=5,
        help="MJPEG quality, lower is better (default: %(default)s)",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable (default: %(default)s)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if shutil.which(args.ffmpeg) is None:
        LOGGER.error("ffmpeg executable not found: %s", args.ffmpeg)
        return 1

    cameras = [
        CameraWorker(
            index=index,
            device=device,
            width=args.width,
            height=args.height,
            fps=args.fps,
            quality=args.quality,
            ffmpeg=args.ffmpeg,
        )
        for index, device in enumerate(args.devices)
    ]

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)

    for camera in cameras:
        camera.start()

    app = create_app(cameras, args.port)
    LOGGER.info(
        "Serving %d camera(s): http://localhost:%d/",
        len(cameras),
        args.port,
    )
    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    except KeyboardInterrupt:
        LOGGER.info("Stopping camera streams")
    finally:
        for camera in cameras:
            camera.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
