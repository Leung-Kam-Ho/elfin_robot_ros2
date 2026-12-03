"""Top/wrist UVC camera interface with latest RGB frames and MJPEG preview.

Capture runs independently in one thread per camera, following the reconnect
and latest-frame pattern in ``utils/camera_stream.py``. Camera I/O is optional:
unavailable devices (including permission errors) are retried without stopping
robot connection or joint streaming.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

from elfin5_vla_bridge.rates import CAMERA_FPS, CAMERA_HEIGHT, CAMERA_WIDTH

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2


LOGGER = logging.getLogger(__name__)
CAMERA_NAMES = ("top", "wrist")
TARGET_FPS = CAMERA_FPS
DEFAULT_WIDTH = CAMERA_WIDTH
DEFAULT_HEIGHT = CAMERA_HEIGHT
DEFAULT_JPEG_QUALITY = 80
RESTART_DELAY_SEC = 2.0
READ_RETRY_DELAY_SEC = 0.05
MAX_READ_FAILURES = 10

# Current host capture nodes. The metadata endpoints video1 and video3 must not
# be used. Configure the environment variables below if Linux renumbers devices.
DEFAULT_DEVICES = {
    # Existing setup convention: camera 0 is wrist, camera 1 is scene/top.
    "wrist": "/dev/video0",
    "top": "/dev/video2",
}


@dataclass
class CameraFrame:
    """One latest RGB frame; ``timestamp`` is monotonic seconds."""

    camera: str
    rgb: Optional[Any] = None
    timestamp: Optional[float] = None
    sequence: int = 0
    device: Optional[str] = None
    error: Optional[str] = None


class _CameraWorker:
    """Capture/reconnect loop for one device, retaining only its latest frame."""

    def __init__(
        self,
        name: str,
        device: str,
        width: int,
        height: int,
        fps: int,
        cv2_module: Any,
    ) -> None:
        self.name = name
        self.device = str(device)
        self.width = width
        self.height = height
        self.fps = fps
        self.cv2 = cv2_module
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame: Optional[Any] = None
        self._sequence = 0
        self._timestamp: Optional[float] = None
        self._running = False
        self._last_error: Optional[str] = None
        self._last_logged_error: Optional[str] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="elfin-camera-{}".format(self.name),
            daemon=True,
        )
        self._thread.start()
        LOGGER.info("Starting %s camera capture from %s", self.name, self.device)

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def read(self) -> CameraFrame:
        with self._condition:
            rgb = None if self._frame is None else self._frame.copy()
            return CameraFrame(
                camera=self.name,
                rgb=rgb,
                timestamp=self._timestamp,
                sequence=self._sequence,
                device=self.device,
                error=self._last_error,
            )

    def wait_for_frame(self, last_sequence: int, timeout: float = 1.0) -> CameraFrame:
        with self._condition:
            if self._sequence <= last_sequence and not self._stop.is_set():
                self._condition.wait_for(
                    lambda: self._sequence > last_sequence or self._stop.is_set(),
                    timeout=max(0.0, timeout),
                )
            rgb = None if self._frame is None else self._frame.copy()
            return CameraFrame(
                camera=self.name,
                rgb=rgb,
                timestamp=self._timestamp,
                sequence=self._sequence,
                device=self.device,
                error=self._last_error,
            )

    def status(self) -> dict:
        with self._condition:
            age = (
                round(time.monotonic() - self._timestamp, 3)
                if self._timestamp is not None
                else None
            )
            return {
                "camera": self.name,
                "device": self.device,
                "running": self._running,
                "frames": self._sequence,
                "last_frame_age_sec": age,
                "last_error": self._last_error,
            }

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def _run(self) -> None:
        while not self._stop.is_set():
            source = int(self.device) if self.device.isdigit() else self.device
            capture = self.cv2.VideoCapture(source)
            if not capture.isOpened():
                capture.release()
                self._set_error(
                    "Could not open {} for {} camera (check that it is a capture "
                    "node and that this user can access it); retrying".format(
                        self.device, self.name
                    )
                )
                self._stop.wait(RESTART_DELAY_SEC)
                continue

            self._configure(capture)
            with self._condition:
                self._running = True
                self._condition.notify_all()

            failures = 0
            try:
                while not self._stop.is_set():
                    ok, bgr = capture.read()
                    if not ok or bgr is None:
                        failures += 1
                        if failures >= MAX_READ_FAILURES:
                            self._set_error(
                                "{} stopped delivering frames; reopening".format(
                                    self.device
                                )
                            )
                            break
                        self._stop.wait(READ_RETRY_DELAY_SEC)
                        continue

                    failures = 0
                    if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
                        bgr = self.cv2.resize(bgr, (self.width, self.height))
                    rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
                    with self._condition:
                        self._frame = rgb
                        self._sequence += 1
                        self._timestamp = time.monotonic()
                        self._last_error = None
                        self._last_logged_error = None
                        self._condition.notify_all()
            finally:
                with self._condition:
                    self._running = False
                    self._condition.notify_all()
                capture.release()

            if not self._stop.is_set():
                self._stop.wait(RESTART_DELAY_SEC)

    def _configure(self, capture: Any) -> None:
        for prop, value in (
            (self.cv2.CAP_PROP_FRAME_WIDTH, self.width),
            (self.cv2.CAP_PROP_FRAME_HEIGHT, self.height),
            (self.cv2.CAP_PROP_FPS, self.fps),
            (self.cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            capture.set(prop, value)

        actual_width = int(capture.get(self.cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_height = int(capture.get(self.cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        actual_fps = capture.get(self.cv2.CAP_PROP_FPS) or 0.0
        LOGGER.info(
            "%s camera opened %s (%dx%d at %.1f FPS; requested %dx%d at %d FPS)",
            self.name,
            self.device,
            actual_width,
            actual_height,
            actual_fps,
            self.width,
            self.height,
            self.fps,
        )

    def _set_error(self, message: str) -> None:
        with self._condition:
            self._last_error = message
            self._condition.notify_all()
        if message != self._last_logged_error:
            LOGGER.warning(message)
            self._last_logged_error = message


class CameraStub:
    """Two-camera RGB interface used by ``Elfin5Robot``.

    Despite the legacy ``Stub`` name, this now captures actual UVC cameras.
    `read()` returns the latest 640x480 RGB uint8 frame (or ``None`` until a
    frame is available). Workers target 15 FPS and reconnect on capture failure.
    """

    camera_names = CAMERA_NAMES
    target_fps = TARGET_FPS

    def __init__(
        self,
        devices: Optional[Dict[str, str]] = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = TARGET_FPS,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        cv2_module: Any = cv2,
    ) -> None:
        if set(devices or CAMERA_NAMES) - set(CAMERA_NAMES):
            raise ValueError("Camera device names must be 'top' and/or 'wrist'")
        if (width, height, fps) != (CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS):
            raise ValueError(
                f"Camera mode is standardized at {CAMERA_WIDTH}x{CAMERA_HEIGHT}@{CAMERA_FPS}"
            )
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be in 1..100")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.jpeg_quality = int(jpeg_quality)
        self._cv2 = cv2_module
        configured = devices or {}
        self.devices = {
            name: configured.get(name, self._default_device(name))
            for name in CAMERA_NAMES
        }
        self._workers = {
            name: _CameraWorker(
                name,
                self.devices[name],
                self.width,
                self.height,
                self.fps,
                self._cv2,
            )
            for name in CAMERA_NAMES
        }

    @classmethod
    def from_env(cls) -> "CameraStub":
        devices = {
            "top": os.environ.get("ELFIN_CAMERA_TOP_DEVICE", ""),
            "wrist": os.environ.get("ELFIN_CAMERA_WRIST_DEVICE", ""),
        }
        return cls(devices={name: path for name, path in devices.items() if path})

    @staticmethod
    def _default_device(name: str) -> str:
        return DEFAULT_DEVICES[name]

    def connect(self) -> None:
        """Start background capture; individual camera failures are non-fatal."""
        for worker in self._workers.values():
            worker.start()

    def read(self, camera: str) -> CameraFrame:
        if camera not in self.camera_names:
            raise ValueError("Unknown camera {!r}; expected top or wrist".format(camera))
        return self._workers[camera].read()

    def wait_for_frame(self, camera: str, last_sequence: int, timeout: float = 1.0) -> CameraFrame:
        if camera not in self.camera_names:
            raise ValueError("Unknown camera {!r}; expected top or wrist".format(camera))
        return self._workers[camera].wait_for_frame(last_sequence, timeout)

    def status(self) -> Dict[str, dict]:
        return {name: worker.status() for name, worker in self._workers.items()}

    @property
    def cameras(self) -> Dict[str, _CameraWorker]:
        """Public camera handles for adapters that report camera count/metadata."""
        return dict(self._workers)

    def mjpeg_frames(self, camera: str) -> Iterator[bytes]:
        """Yield the camera's latest frames as an MJPEG multipart stream."""
        if camera not in self.camera_names:
            raise ValueError("Unknown camera {!r}; expected top or wrist".format(camera))
        sequence = 0
        while True:
            frame = self.wait_for_frame(camera, sequence, timeout=1.0)
            if frame.sequence == sequence:
                if self._workers[camera].stopped:
                    return
                continue
            sequence = frame.sequence
            bgr = self._cv2.cvtColor(frame.rgb, self._cv2.COLOR_RGB2BGR)
            ok, encoded = self._cv2.imencode(
                ".jpg",
                bgr,
                [int(self._cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok:
                continue
            image = encoded.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(image)).encode("ascii")
                + b"\r\n\r\n"
                + image
                + b"\r\n"
            )

    def disconnect(self) -> None:
        for worker in self._workers.values():
            worker.stop()
