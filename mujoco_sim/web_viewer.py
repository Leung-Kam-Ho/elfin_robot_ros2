#!/usr/bin/env python3
"""Live network-accessible MuJoCo web viewer for the Elfin5 pick-and-place scene.

Serves an interactive browser dashboard over plain HTTP (works directly over LAN,
Tailscale, or localhost with zero SSH tunneling or SharedArrayBuffer restrictions):
  - Interactive 3D orbit view (click-drag to rotate, scroll to zoom)
  - Live `top` and `wrist` VLA training cameras (640x480)
  - Live continuous pick-and-place physics playback + controls
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import io
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image

from mujoco_sim.expert_policy import _interp_segment, _is_duck_on_paper
from mujoco_sim.ik_solver import Elfin5IKSolver
from mujoco_sim.scene_builder import (
    CONTROL_HZ,
    DEFAULT_HOME_JOINTS_DEG,
    PHYSICS_SUBSTEPS,
    SceneConfig,
    command_robot,
    compile_scene,
    make_render_options,
    read_robot_state,
    sample_randomized_config,
    set_robot_state,
)


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Elfin5 MuJoCo Live Viewer</title>
  <style>
    :root {
      --bg: #0f1117;
      --panel: #181c26;
      --border: #2a3142;
      --text: #e6ebf5;
      --muted: #93a0b8;
      --accent: #3b82f6;
      --ok: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 16px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
      padding: 12px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    h1 { margin: 0; font-size: 18px; font-weight: 600; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 2px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; }
    button {
      background: #232a3a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 13px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
    }
    button:hover { background: #2c3549; }
    button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
    .grid {
      display: grid;
      grid-template-columns: minmax(340px, 1.35fr) minmax(280px, 1fr);
      gap: 14px;
    }
    @media (max-width: 1050px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 12px;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
      font-weight: 600;
    }
    .hint { color: var(--muted); font-weight: 400; font-size: 12px; }
    .stream-wrap { background: #000; position: relative; }
    .stream-wrap img {
      display: block;
      width: 100%;
      height: auto;
      user-select: none;
      -webkit-user-drag: none;
    }
    #orbit-img { cursor: grab; }
    #orbit-img:active { cursor: grabbing; }
    .side-cams { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .telemetry {
      margin-top: 14px;
      padding: 12px 16px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px;
      font-size: 13px;
    }
    .metric-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px; margin-top: 2px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #232a3a; }
    .badge.ok { background: rgba(34, 197, 94, 0.18); color: var(--ok); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Elfin5 + Robotiq 2F-140 — MuJoCo Synthetic Data Scene</h1>
      <div class="sub">Live physics simulation of the scripted IK teacher ("Move the yellow object from the mat to the paper")</div>
    </div>
    <div class="controls">
      <button id="btn-pause" onclick="togglePause()">Pause</button>
      <button onclick="postAction('/api/next_episode')">New Random Episode</button>
      <button id="btn-dr" class="active" onclick="toggleDR()">Domain Rand: ON</button>
      <button id="btn-col" onclick="toggleCol()">Collisions: OFF</button>
      <button onclick="postAction('/api/reset_camera')">Reset 3D Camera</button>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="card-head">
        <span>Interactive 3D View</span>
        <span class="hint">Drag to orbit · Scroll to zoom</span>
      </div>
      <div class="stream-wrap">
        <img id="orbit-img" src="/stream/orbit.mjpg" alt="Interactive 3D MuJoCo view" />
      </div>
    </div>

    <div class="side-cams">
      <div class="card">
        <div class="card-head">
          <span>VLA Training Camera: <code>top</code></span>
          <span class="hint">640×480 @ 15 Hz</span>
        </div>
        <div class="stream-wrap">
          <img src="/stream/top.mjpg" alt="Top camera" />
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span>VLA Training Camera: <code>wrist</code></span>
          <span class="hint">640×480 @ 15 Hz</span>
        </div>
        <div class="stream-wrap">
          <img src="/stream/wrist.mjpg" alt="Wrist camera" />
        </div>
      </div>
    </div>
  </div>

  <div class="telemetry">
    <div><div class="metric-label">Episode / Phase</div><div class="metric-val" id="m-phase">—</div></div>
    <div><div class="metric-label">Frame</div><div class="metric-val" id="m-frame">—</div></div>
    <div><div class="metric-label">Arm Joints (deg)</div><div class="metric-val" id="m-joints">—</div></div>
    <div><div class="metric-label">Gripper (mm)</div><div class="metric-val" id="m-gripper">—</div></div>
    <div><div class="metric-label">Duck XYZ (cm)</div><div class="metric-val" id="m-duck">—</div></div>
    <div><div class="metric-label">Last Episode Result</div><div class="metric-val" id="m-result">—</div></div>
  </div>

  <script>
    let paused = false;
    let domainRand = true;
    let showCollisions = false;

    async function postAction(url, body = {}) {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      return res.json();
    }

    async function togglePause() {
      const st = await postAction('/api/toggle_pause');
      paused = st.paused;
      document.getElementById('btn-pause').textContent = paused ? 'Resume' : 'Pause';
      document.getElementById('btn-pause').classList.toggle('active', paused);
    }

    async function toggleDR() {
      const st = await postAction('/api/toggle_domain_rand');
      domainRand = st.domain_rand;
      const b = document.getElementById('btn-dr');
      b.textContent = domainRand ? 'Domain Rand: ON' : 'Domain Rand: OFF';
      b.classList.toggle('active', domainRand);
    }

    async function toggleCol() {
      const st = await postAction('/api/toggle_collisions');
      showCollisions = st.show_collisions;
      const b = document.getElementById('btn-col');
      b.textContent = showCollisions ? 'Collisions: ON' : 'Collisions: OFF';
      b.classList.toggle('active', showCollisions);
    }

    // Drag-to-orbit and wheel-to-zoom on the 3D view
    const orbitEl = document.getElementById('orbit-img');
    let dragging = false;
    let lastX = 0, lastY = 0;
    let pendingDx = 0, pendingDy = 0, pendingZoom = 0;
    let camTimer = null;

    function flushCam() {
      camTimer = null;
      if (pendingDx === 0 && pendingDy === 0 && pendingZoom === 0) return;
      const dx = pendingDx, dy = pendingDy, dz = pendingZoom;
      pendingDx = 0; pendingDy = 0; pendingZoom = 0;
      postAction('/api/orbit', { d_azimuth: -dx * 0.4, d_elevation: -dy * 0.35, d_distance: dz });
    }
    function scheduleCam() {
      if (!camTimer) camTimer = setTimeout(flushCam, 40);
    }

    orbitEl.addEventListener('pointerdown', (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      orbitEl.setPointerCapture(e.pointerId);
    });
    orbitEl.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      pendingDx += (e.clientX - lastX);
      pendingDy += (e.clientY - lastY);
      lastX = e.clientX;
      lastY = e.clientY;
      scheduleCam();
    });
    orbitEl.addEventListener('pointerup', () => { dragging = false; });
    orbitEl.addEventListener('pointercancel', () => { dragging = false; });
    orbitEl.addEventListener('wheel', (e) => {
      e.preventDefault();
      pendingZoom += e.deltaY * 0.0012;
      scheduleCam();
    }, { passive: false });

    async function pollStatus() {
      try {
        const res = await fetch('/api/status');
        const s = await res.json();
        document.getElementById('m-phase').textContent = `#${s.episode} · ${s.phase}`;
        document.getElementById('m-frame').textContent = `${s.frame} / ${s.total_frames}`;
        document.getElementById('m-joints').textContent = s.joints_deg.map(v => v.toFixed(1)).join(', ');
        document.getElementById('m-gripper').textContent = `${s.gripper_mm.toFixed(1)} mm`;
        document.getElementById('m-duck').textContent = s.duck_xyz_cm.map(v => v.toFixed(1)).join(', ');
        document.getElementById('m-result').innerHTML = s.last_result
          ? `<span class="badge ok">${s.last_result}</span>`
          : 'running...';
      } catch (_) {}
    }
    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
"""


def _encode_jpeg(rgb: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class FrameChannel:
    """Thread-safe latest JPEG buffer for MJPEG streaming."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0

    def update(self, jpeg: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait_for(lambda: self._seq > last_seq, timeout=timeout)
            return self._jpeg, self._seq


class LiveSimController:
    """Background MuJoCo simulation loop feeding the interactive web viewer."""

    def __init__(self, seed: int = 42, domain_rand: bool = True) -> None:
        self._lock = threading.RLock()
        self._rng = np.random.default_rng(seed)
        self.paused = False
        self.domain_rand = bool(domain_rand)
        self.show_collisions = False
        self._reset_requested = True

        # Interactive 3D free camera parameters
        self._cam_lookat = np.array([-0.08, -0.18, 0.14], dtype=np.float64)
        self._cam_distance = 0.88
        self._cam_azimuth = -132.0
        self._cam_elevation = -28.0

        self.channels = {
            "orbit": FrameChannel(),
            "top": FrameChannel(),
            "wrist": FrameChannel(),
        }
        self._status: dict[str, Any] = {
            "episode": 0,
            "phase": "initializing",
            "frame": 0,
            "total_frames": 0,
            "joints_deg": list(DEFAULT_HOME_JOINTS_DEG),
            "gripper_mm": 95.0,
            "duck_xyz_cm": [-15.0, -20.0, 0.3],
            "last_result": "",
            "paused": False,
            "domain_rand": self.domain_rand,
            "show_collisions": False,
        }
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=3.0)

    def request_next_episode(self) -> dict[str, Any]:
        with self._lock:
            self._reset_requested = True
            return self.get_status()

    def toggle_pause(self) -> dict[str, Any]:
        with self._lock:
            self.paused = not self.paused
            self._status["paused"] = self.paused
            return self.get_status()

    def toggle_domain_rand(self) -> dict[str, Any]:
        with self._lock:
            self.domain_rand = not self.domain_rand
            self._status["domain_rand"] = self.domain_rand
            self._reset_requested = True
            return self.get_status()

    def toggle_collisions(self) -> dict[str, Any]:
        with self._lock:
            self.show_collisions = not self.show_collisions
            self._status["show_collisions"] = self.show_collisions
            return self.get_status()

    def adjust_orbit(self, d_az: float = 0.0, d_el: float = 0.0, d_dist: float = 0.0) -> dict[str, Any]:
        with self._lock:
            self._cam_azimuth = (self._cam_azimuth + float(d_az)) % 360.0
            self._cam_elevation = float(np.clip(self._cam_elevation + float(d_el), -85.0, -5.0))
            self._cam_distance = float(np.clip(self._cam_distance + float(d_dist), 0.32, 2.2))
            return self.get_status()

    def reset_camera(self) -> dict[str, Any]:
        with self._lock:
            self._cam_lookat[:] = [-0.08, -0.18, 0.14]
            self._cam_distance = 0.88
            self._cam_azimuth = -132.0
            self._cam_elevation = -28.0
            return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _build_episode(self) -> tuple[mujoco.MjModel, mujoco.MjData, SceneConfig, list[tuple[np.ndarray, float, str]], float]:
        with self._lock:
            dr = self.domain_rand
        for _ in range(10):
            cfg = sample_randomized_config(self._rng, domain_rand=dr)
            model, data = compile_scene(cfg)
            ik = Elfin5IKSolver(model, site_name="grasp_site")

            start_x = float(self._rng.uniform(-0.15, -0.02))
            start_y = float(self._rng.uniform(-0.24, -0.17))
            start_z = float(self._rng.uniform(0.085, 0.115))
            start_yaw = float(self._rng.uniform(-0.18, 0.18))
            open_mm = float(self._rng.uniform(90.0, 106.0))
            grasp_mm = float(self._rng.uniform(28.0, 36.0))

            q_start, ok, _ = ik.solve([start_x, start_y, start_z], yaw_rad=start_yaw, seed_deg=DEFAULT_HOME_JOINTS_DEG)
            if not ok:
                q_start = np.asarray(DEFAULT_HOME_JOINTS_DEG, dtype=np.float64)

            set_robot_state(model, data, q_start, open_mm)
            mujoco.mj_forward(model, data)
            for _ in range(120):
                mujoco.mj_step(model, data)

            duck_grasp_xyz = data.site("duck_grasp_site").xpos.copy()
            duck_init_z = float(data.body("yellow_duck").xpos[2])
            mat_top_z = cfg.table_top_z + cfg.mat_size[2]
            paper_top_z = mat_top_z + cfg.paper_size[2]

            local_dx = float(self._rng.uniform(-0.022, 0.022))
            local_dy = float(self._rng.uniform(-0.028, 0.028))
            cy, sy = math.cos(cfg.paper_yaw_rad), math.sin(cfg.paper_yaw_rad)
            place_x = cfg.paper_center[0] + cy * local_dx - sy * local_dy
            place_y = cfg.paper_center[1] + sy * local_dx + cy * local_dy

            pick_yaw = float(self._rng.uniform(-0.15, 0.15))
            place_yaw = float(self._rng.uniform(-0.15, 0.15))
            hover_z = mat_top_z + 0.115
            grasp_z = float(duck_grasp_xyz[2]) + 0.002
            place_z = paper_top_z + 0.029

            wp_specs = [
                ("hover_pick", [duck_grasp_xyz[0], duck_grasp_xyz[1], hover_z], pick_yaw),
                ("grasp_pose", [duck_grasp_xyz[0], duck_grasp_xyz[1], grasp_z], pick_yaw),
                ("lift_pose", [duck_grasp_xyz[0], duck_grasp_xyz[1], hover_z + 0.015], pick_yaw),
                ("hover_place", [place_x, place_y, hover_z + 0.015], place_yaw),
                ("place_pose", [place_x, place_y, place_z], place_yaw),
                ("retract_pose", [place_x, place_y, hover_z], place_yaw),
            ]
            wps: dict[str, np.ndarray] = {}
            seed = q_start.copy()
            all_ok = True
            for name, xyz, yaw in wp_specs:
                q_wp, ok, err = ik.solve(xyz, yaw_rad=yaw, seed_deg=seed)
                if not ok or err > 0.005:
                    all_ok = False
                    break
                wps[name] = q_wp
                seed = q_wp
            if not all_ok:
                continue

            plan: list[tuple[np.ndarray, float, str]] = []
            segments = [
                ("ready", q_start, q_start, open_mm, open_mm, 8),
                ("approach duck", q_start, wps["hover_pick"], open_mm, open_mm, 26),
                ("descend", wps["hover_pick"], wps["grasp_pose"], open_mm, open_mm, 22),
                ("grasp", wps["grasp_pose"], wps["grasp_pose"], open_mm, grasp_mm, 14),
                ("hold grip", wps["grasp_pose"], wps["grasp_pose"], grasp_mm, grasp_mm, 6),
                ("lift duck", wps["grasp_pose"], wps["lift_pose"], grasp_mm, grasp_mm, 24),
                ("transport to paper", wps["lift_pose"], wps["hover_place"], grasp_mm, grasp_mm, 32),
                ("lower onto paper", wps["hover_place"], wps["place_pose"], grasp_mm, grasp_mm, 24),
                ("release", wps["place_pose"], wps["place_pose"], grasp_mm, open_mm, 12),
                ("retract", wps["place_pose"], wps["retract_pose"], open_mm, open_mm, 20),
                ("done / settle", wps["retract_pose"], wps["retract_pose"], open_mm, open_mm, 18),
            ]
            for label, qa, qb, ga, gb, n in segments:
                for q, g in _interp_segment(qa, qb, ga, gb, n):
                    plan.append((q, g, label))
            return model, data, cfg, plan, duck_init_z
        raise RuntimeError("Could not build valid episode")

    def _render_all(
        self,
        renderer_std: mujoco.Renderer,
        data: mujoco.MjData,
    ) -> None:
        with self._lock:
            show_col = self.show_collisions
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = self._cam_lookat
            cam.distance = self._cam_distance
            cam.azimuth = self._cam_azimuth
            cam.elevation = self._cam_elevation

        opt = make_render_options(show_collisions=show_col, show_sites=show_col)

        renderer_std.update_scene(data, camera=cam, scene_option=opt)
        self.channels["orbit"].update(_encode_jpeg(renderer_std.render()))

        renderer_std.update_scene(data, camera="top", scene_option=opt)
        self.channels["top"].update(_encode_jpeg(renderer_std.render()))

        renderer_std.update_scene(data, camera="wrist", scene_option=opt)
        self.channels["wrist"].update(_encode_jpeg(renderer_std.render()))

    def _run_loop(self) -> None:
        episode_num = 0
        period = 1.0 / CONTROL_HZ

        while not self._stop_event.is_set():
            episode_num += 1
            with self._lock:
                self._reset_requested = False

            model, data, cfg, plan, duck_init_z = self._build_episode()
            peak_duck_z = duck_init_z
            frame_idx = 0

            with mujoco.Renderer(model, height=480, width=640) as renderer:
                while not self._stop_event.is_set():
                    t0 = time.monotonic()
                    with self._lock:
                        if self._reset_requested:
                            break
                        paused = self.paused

                    if not paused and frame_idx < len(plan):
                        q_deg, g_mm, phase = plan[frame_idx]
                        command_robot(model, data, q_deg, g_mm)
                        for _ in range(PHYSICS_SUBSTEPS):
                            mujoco.mj_step(model, data)
                            dz = float(data.body("yellow_duck").xpos[2])
                            if dz > peak_duck_z:
                                peak_duck_z = dz
                        frame_idx += 1

                        st = read_robot_state(model, data, commanded_gripper_mm=g_mm)
                        duck_pos = data.body("yellow_duck").xpos.copy()
                        with self._lock:
                            self._status.update(
                                {
                                    "episode": episode_num,
                                    "phase": phase,
                                    "frame": frame_idx,
                                    "total_frames": len(plan),
                                    "joints_deg": [float(v) for v in st[:6]],
                                    "gripper_mm": float(st[6]),
                                    "duck_xyz_cm": [float(v * 100.0) for v in duck_pos],
                                }
                            )
                    elif not paused and frame_idx >= len(plan):
                        duck_final = data.body("yellow_duck").xpos.copy()
                        lift_cm = (peak_duck_z - duck_init_z) * 100.0
                        ok = _is_duck_on_paper(duck_final[:2], cfg) and lift_cm >= 5.5
                        with self._lock:
                            self._status["last_result"] = (
                                f"PASS (lift {lift_cm:.1f} cm)" if ok else f"RETRY (lift {lift_cm:.1f} cm)"
                            )
                        break

                    self._render_all(renderer, data)
                    sleep_s = period - (time.monotonic() - t0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)


def make_handler(ctrl: LiveSimController):
    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/status":
                self._send_json(ctrl.get_status())
                return

            if path.startswith("/stream/") and path.endswith(".mjpg"):
                cam_name = path[len("/stream/") : -len(".mjpg")]
                channel = ctrl.channels.get(cam_name)
                if channel is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        jpeg, seq = channel.wait_next(seq, timeout=1.0)
                        if jpeg is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            + jpeg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if path == "/api/toggle_pause":
                self._send_json(ctrl.toggle_pause())
            elif path == "/api/next_episode":
                self._send_json(ctrl.request_next_episode())
            elif path == "/api/toggle_domain_rand":
                self._send_json(ctrl.toggle_domain_rand())
            elif path == "/api/toggle_collisions":
                self._send_json(ctrl.toggle_collisions())
            elif path == "/api/orbit":
                self._send_json(
                    ctrl.adjust_orbit(
                        d_az=body.get("d_azimuth", 0.0),
                        d_el=body.get("d_elevation", 0.0),
                        d_dist=body.get("d_distance", 0.0),
                    )
                )
            elif path == "/api/reset_camera":
                self._send_json(ctrl.reset_camera())
            else:
                self.send_error(404)

    return ViewerHandler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (0.0.0.0 for LAN/Tailscale)")
    parser.add_argument("--port", type=int, default=8090, help="HTTP port")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-domain-rand", action="store_true")
    args = parser.parse_args()

    ctrl = LiveSimController(seed=args.seed, domain_rand=not args.no_domain_rand)
    ctrl.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"Elfin5 MuJoCo Live Viewer listening on http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        ctrl.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
