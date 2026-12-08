"""Top/wrist UVC camera interface with latest RGB frames and MJPEG preview.

Capture runs independently in one thread per camera, following the reconnect
and latest-frame pattern in ``utils/camera_stream.py``. Camera I/O is optional:
unavailable devices (including permission errors) are retried without stopping
robot connection or joint streaming.
"""

from __future__ import annotations

import fcntl
import logging
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

from elfin5_vla_bridge.rates import CAMERA_FPS, CAMERA_HEIGHT, CAMERA_WIDTH

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2


LOGGER = logging.getLogger("uvicorn.error")
CAMERA_NAMES = ("top", "wrist")
TARGET_FPS = CAMERA_FPS
DEFAULT_WIDTH = CAMERA_WIDTH
DEFAULT_HEIGHT = CAMERA_HEIGHT
DEFAULT_JPEG_QUALITY = 85
RESTART_DELAY_SEC = 2.0
READ_RETRY_DELAY_SEC = 0.05
MAX_READ_FAILURES = 10

_VIDIOC_ENUM_FMT = 0xC0405602
_VIDIOC_ENUM_FRAMESIZES = 0xC02C564A
_VIDIOC_ENUM_FRAMEINTERVALS = 0xC034564B
_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1


def _resolve_v4l2_path(device: str) -> Optional[str]:
    """Return a local /dev/video* path for V4L2 enumeration, or None for URLs."""
    text = str(device).strip()
    if text.isdigit():
        return f"/dev/video{text}"
    if text.startswith("/dev/video"):
        return text
    return None


def _select_best_v4l2_mode(
    device: str,
    *,
    min_fps: int,
    target_width: int,
    target_height: int,
) -> Optional[Tuple[str, int, int, float]]:
    """Query V4L2 for the highest-resolution mode supporting at least ``min_fps``.

    Returns ``(fourcc, width, height, fps)`` or ``None`` if unavailable.
    Prefers the highest pixel count meeting ``min_fps`` (breaking ties toward
    the target aspect ratio and MJPG to keep USB bandwidth low).
    """
    path = _resolve_v4l2_path(device)
    if path is None or not os.path.exists(path):
        return None
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    target_ratio = target_width / target_height
    candidates: list[Tuple[Tuple[int, int, int, float], Tuple[str, int, int, float]]] = []
    try:
        fmt_idx = 0
        while True:
            fmt_buf = bytearray(64)
            struct.pack_into("II", fmt_buf, 0, fmt_idx, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, _VIDIOC_ENUM_FMT, fmt_buf)
            except OSError:
                break
            pixfmt = struct.unpack_from("I", fmt_buf, 44)[0]
            fourcc = struct.pack("<I", pixfmt).decode("ascii", errors="ignore")
            size_idx = 0
            while True:
                size_buf = bytearray(44)
                struct.pack_into("II", size_buf, 0, size_idx, pixfmt)
                try:
                    fcntl.ioctl(fd, _VIDIOC_ENUM_FRAMESIZES, size_buf)
                except OSError:
                    break
                if struct.unpack_from("I", size_buf, 8)[0] == 1:  # discrete
                    w, h = struct.unpack_from("II", size_buf, 12)
                    fps_list: list[float] = []
                    ival_idx = 0
                    while True:
                        ival_buf = bytearray(52)
                        struct.pack_into("IIII", ival_buf, 0, ival_idx, pixfmt, w, h)
                        try:
                            fcntl.ioctl(fd, _VIDIOC_ENUM_FRAMEINTERVALS, ival_buf)
                        except OSError:
                            break
                        if struct.unpack_from("I", ival_buf, 16)[0] == 1:  # discrete
                            num, den = struct.unpack_from("II", ival_buf, 20)
                            if num > 0:
                                fps_list.append(den / num)
                        ival_idx += 1
                    eligible = [fps for fps in fps_list if fps + 1e-3 >= min_fps]
                    if eligible and w > 0 and h > 0:
                        # Pick the highest eligible FPS (e.g. 30 FPS) to minimize
                        # frame latency; VLA/recording still samples at 15 Hz.
                        chosen_fps = max(eligible)
                        meets_target_res = (
                            1 if (w >= target_width and h >= target_height) else 0
                        )
                        ratio_match = 1 if abs((w / h) - target_ratio) < 0.05 else 0
                        is_mjpg = 1 if fourcc == "MJPG" else 0
                        # Prefer native aspect-ratio modes (e.g. 4:3) at or above
                        # target resolution before raw pixel count so UVC cameras
                        # do not switch to cropped 16:9 modes and shift FOV.
                        score = (
                            meets_target_res,
                            ratio_match,
                            w * h,
                            is_mjpg,
                            max(eligible),
                        )
                        candidates.append((score, (fourcc, int(w), int(h), float(chosen_fps))))
                size_idx += 1
            fmt_idx += 1
    finally:
        os.close(fd)
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _resize_to_target(
    bgr: Any,
    target_width: int,
    target_height: int,
    cv2_module: Any,
) -> Any:
    """Center-crop to target aspect ratio (avoiding stretch), then high-quality resize."""
    src_h, src_w = bgr.shape[:2]
    if src_w == target_width and src_h == target_height:
        return bgr
    target_ratio = target_width / target_height
    src_ratio = src_w / src_h
    if abs(src_ratio - target_ratio) > 1e-3:
        if src_ratio > target_ratio:
            crop_w = max(1, int(round(src_h * target_ratio)))
            x0 = (src_w - crop_w) // 2
            bgr = bgr[:, x0 : x0 + crop_w]
        else:
            crop_h = max(1, int(round(src_w / target_ratio)))
            y0 = (src_h - crop_h) // 2
            bgr = bgr[y0 : y0 + crop_h, :]
    downscaling = bgr.shape[1] >= target_width and bgr.shape[0] >= target_height
    interp = (
        getattr(cv2_module, "INTER_AREA", 3)
        if downscaling
        else getattr(cv2_module, "INTER_LINEAR", 1)
    )
    return cv2_module.resize(bgr, (target_width, target_height), interpolation=interp)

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
        self.high_res_capture = os.environ.get("ELFIN_CAMERA_HIGH_RES", "true").lower() in (
            "1", "true", "yes", "on"
        )
        self._capture_resolution: Optional[str] = None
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
                "capture_resolution": self._capture_resolution,
            }

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def _run(self) -> None:
        while not self._stop.is_set():
            source = int(self.device) if self.device.isdigit() else self.device
            if _resolve_v4l2_path(self.device) is not None and hasattr(self.cv2, "CAP_V4L2"):
                capture = self.cv2.VideoCapture(source, self.cv2.CAP_V4L2)
            else:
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
                        bgr = _resize_to_target(bgr, self.width, self.height, self.cv2)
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
        req_fourcc: Optional[str] = None
        req_width = self.width
        req_height = self.height
        req_fps = float(self.fps)

        if self.high_res_capture:
            best = _select_best_v4l2_mode(
                self.device,
                min_fps=self.fps,
                target_width=self.width,
                target_height=self.height,
            )
            if best is not None:
                req_fourcc, req_width, req_height, req_fps = best

        # Set FOURCC (e.g. MJPG) before width/height/FPS so V4L2 negotiates the
        # high-FPS compressed mode instead of falling back to 3-5 FPS YUYV.
        if req_fourcc and len(req_fourcc) == 4 and hasattr(self.cv2, "CAP_PROP_FOURCC"):
            capture.set(
                self.cv2.CAP_PROP_FOURCC,
                self.cv2.VideoWriter_fourcc(*req_fourcc),
            )
        for prop, value in (
            (self.cv2.CAP_PROP_FRAME_WIDTH, req_width),
            (self.cv2.CAP_PROP_FRAME_HEIGHT, req_height),
            (self.cv2.CAP_PROP_FPS, req_fps),
            (self.cv2.CAP_PROP_BUFFERSIZE, 1),
        ):
            capture.set(prop, value)

        actual_width = int(capture.get(self.cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_height = int(capture.get(self.cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        actual_fps = capture.get(self.cv2.CAP_PROP_FPS) or 0.0
        self._capture_resolution = (
            f"{actual_width}x{actual_height}" if actual_width and actual_height else None
        )
        LOGGER.info(
            "%s camera opened %s (%dx%d%s at %.1f FPS -> resized to %dx%d)",
            self.name,
            self.device,
            actual_width,
            actual_height,
            f" {req_fourcc}" if req_fourcc else "",
            actual_fps,
            self.width,
            self.height,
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
