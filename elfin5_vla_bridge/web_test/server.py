"""FastAPI/WebSocket test client for the reusable Elfin5 driver.

Run with ``python -m elfin5_vla_bridge.web_test.server``. The default bind is
0.0.0.0:8080 (override with ``ELFIN_WEB_HOST=127.0.0.1`` for loopback only),
motion is disabled by default, and connecting is read-only.
"""

from __future__ import annotations

import asyncio
import importlib.util
import ipaddress
import json
import logging
import math
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import JOINT_LIMITS_DEG, JOINT_NAMES, SafetyError
from elfin5_vla_bridge.web_test.web_recording import LeRobotWebRecorder
from elfin5_vla_bridge.web_test.vla_policy import SmolVLAPolicyRuntime


REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_OUTPUT_ROOT = REPO_ROOT / "outputs" / "train" / "smolvla_elfin5"
LOGGER = logging.getLogger("uvicorn.error")
DEFAULT_VLA_GRIPPER_SYNC_MM = 80.0


def _env_vla_gripper_sync_mm() -> float | None:
    """Return initial gripper sync width (mm) before first live VLA run, or None if disabled."""
    raw = os.environ.get("ELFIN_VLA_GRIPPER_SYNC_MM")
    if raw is None or raw.strip() == "":
        return DEFAULT_VLA_GRIPPER_SYNC_MM
    text = raw.strip().lower()
    if text in ("none", "off", "false", "disable", "disabled"):
        return None
    value = float(text)
    if not math.isfinite(value) or not 0.0 <= value <= 140.0:
        raise ValueError("ELFIN_VLA_GRIPPER_SYNC_MM must be a finite number in 0..140 or 'off'")
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    value = default if raw is None or raw == "" else int(raw)
    if not 1 <= value <= 65535:
        raise RuntimeError(f"{name} must be in 1..65535")
    return value


def _observation_telemetry(driver: Elfin5Robot, observation: dict[str, Any]) -> dict[str, Any]:
    """Shape a full image-bearing robot observation like the existing telemetry payload."""
    return {
        "joints_deg": [float(observation[name]) for name in JOINT_NAMES],
        "gripper_state": [driver.gripper.get_state()],
        "gripper_target_mm": [float(observation["gripper_pos_mm"])],
        "joint_names": list(JOINT_NAMES),
        "units": {
            "joints": "degrees",
            "gripper_command": "millimetres (0=closed, 140=fully open)",
            "gripper_feedback": "normalized position [0, 1]",
        },
    }


def create_app(
    robot: Elfin5Robot | None = None,
    recording_factory: Any = LeRobotWebRecorder,
) -> FastAPI:
    driver = robot or Elfin5Robot.from_env()

    def lerobot_available() -> bool:
        return importlib.util.find_spec("lerobot") is not None

    def policy_checkpoints() -> list[dict[str, Any]]:
        options: list[dict[str, Any]] = []
        if not POLICY_OUTPUT_ROOT.is_dir():
            return options
        for job_dir in sorted(POLICY_OUTPUT_ROOT.iterdir(), key=lambda path: path.name, reverse=True):
            checkpoint_root = job_dir / "checkpoints"
            if not checkpoint_root.is_dir():
                continue
            numeric = sorted(
                (path for path in checkpoint_root.iterdir() if path.name.isdigit()),
                key=lambda path: int(path.name),
                reverse=True,
            )
            for step_dir in numeric:
                model_dir = step_dir / "pretrained_model"
                config_path = model_dir / "config.json"
                train_config_path = model_dir / "train_config.json"
                if not config_path.is_file() or not train_config_path.is_file():
                    continue
                try:
                    config = json.loads(config_path.read_text())
                    train_config = json.loads(train_config_path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if config.get("type") != "smolvla":
                    continue
                dataset_config = train_config.get("dataset", {})
                options.append(
                    {
                        "id": str(model_dir.relative_to(REPO_ROOT)),
                        "job_name": job_dir.name,
                        "step": step_dir.name,
                        "dataset_root": dataset_config.get("root"),
                        "dataset_repo_id": dataset_config.get("repo_id"),
                    }
                )
        return options

    def vla_status() -> dict[str, Any]:
        controller = app.state.vla_controller
        controller_status = controller.status() if controller is not None else {}
        return {
            "available": lerobot_available(),
            "loading": app.state.vla_loading,
            "loaded": bool(controller is not None and controller.loaded),
            "warmed_up": bool(controller_status.get("warmed_up", False)),
            "warmup_duration_sec": controller_status.get("warmup_duration_sec"),
            "gripper_synced": driver.gripper.synced,
            "active": app.state.vla_active,
            "live": app.state.vla_live,
            "ready": bool(
                driver.connected
                and app.state.websocket_active
                and controller is not None
                and controller.loaded
                and not app.state.vla_active
                and not driver.streaming
                and not driver.safety.estop_latched
                and not app.state.gripper_control_enabled
            ),
            "job_name": controller.job_name if controller is not None else None,
            "checkpoint": controller.checkpoint if controller is not None else None,
            "task": controller.task if controller is not None else None,
            "device": controller.device if controller is not None else None,
            "policy_speed": controller_status.get("policy_speed", 1.0),
            "joint_speed": controller_status.get("joint_speed", 1.0),
            "actions_buffered": controller_status.get("actions_buffered", 0),
            "actions_skipped": controller_status.get("actions_skipped", 0),
            "chunks_expired": controller_status.get("chunks_expired", 0),
            "last_prediction": app.state.vla_last_prediction,
            "last_applied": app.state.vla_last_applied,
            "error": app.state.vla_error or (controller.last_error if controller is not None else None),
        }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        recorder = _app.state.web_recorder
        if recorder is not None:
            try:
                if recorder.recording:
                    LOGGER.warning(
                        "Web recording auto-stopped during server shutdown: frames=%d root=%s",
                        recorder.episode_frames,
                        recorder.root,
                    )
                await run_in_threadpool(recorder.finish)
            except Exception:
                LOGGER.exception("Could not finalize web recording dataset during server shutdown")
        controller = _app.state.vla_controller
        if controller is not None:
            try:
                await run_in_threadpool(controller.close)
            except Exception:
                pass
        await run_in_threadpool(driver.disconnect)

    app = FastAPI(
        title="Elfin5 ServoJ Local Test",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.robot = driver
    app.state.websocket_active = False
    app.state.gripper_control_enabled = False
    app.state.gripper_command_active = False
    app.state.robot_io_lock = asyncio.Lock()
    app.state.recording_factory = recording_factory
    app.state.web_recorder = None
    app.state.web_recording_error = None
    app.state.last_recording_path = None
    app.state.last_telemetry_at = 0.0
    app.state.vla_controller: SmolVLAPolicyRuntime | None = None
    app.state.vla_active = False
    app.state.vla_live = False
    app.state.vla_loading = False
    app.state.vla_stopping = False
    app.state.vla_error = None
    app.state.vla_last_prediction = None
    app.state.vla_last_applied = None

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            Path(__file__).with_name("index.html"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        recorder = app.state.web_recorder
        return {
            "connected": driver.connected,
            "streaming": driver.streaming,
            "stream_mode": driver.stream_mode,
            "motion_allowed": driver.motion_allowed,
            "estop_latched": driver.safety.estop_latched,
            "stream_hz": driver.stream_hz,
            "joint_units": "degrees",
            "gripper_command_units": "millimetres (0=closed, 140=fully open)",
            "gripper_feedback": "normalized position [0, 1]",
            "gripper_control_enabled": app.state.gripper_control_enabled,
            "gripper_command_active": app.state.gripper_command_active,
            "cartesian_units": "X/Y/Z millimetres, RX/RY/RZ controller degrees",
            "joint_limits_deg": JOINT_LIMITS_DEG,
            "action_semantics": "absolute target [j1..j6 degrees, gripper millimetres 0..140]",
            "cameras": driver.get_camera_status(),
            "gripper": driver.get_gripper_status(),
            "web_recording": {
                "active": bool(recorder is not None and recorder.recording),
                "dataset_open": recorder is not None,
                "episode_frames": recorder.episode_frames if recorder is not None else 0,
                "episodes_saved": recorder.episodes_saved if recorder is not None else 0,
                "root": str(recorder.root) if recorder is not None else app.state.last_recording_path,
                "error": app.state.web_recording_error,
                "available": lerobot_available(),
                "connected": driver.connected,
                "streaming": driver.streaming,
                "gripper_control_enabled": app.state.gripper_control_enabled,
                "websocket_active": app.state.websocket_active,
                "ready": bool(
                    driver.connected
                    and not driver.streaming
                    and app.state.gripper_control_enabled
                    and app.state.websocket_active
                    and lerobot_available()
                    and not app.state.vla_active
                ),
            },
            "vla_policy": vla_status(),
        }

    @app.get("/api/policy/checkpoints")
    async def policy_checkpoints_endpoint() -> dict[str, Any]:
        return {"available": lerobot_available(), "checkpoints": policy_checkpoints()}

    @app.post("/api/policy/load")
    async def load_policy(payload: dict[str, Any]) -> dict[str, Any]:
        if app.state.vla_loading:
            raise HTTPException(status_code=409, detail="A policy checkpoint is already loading")
        if driver.streaming or app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the active arm/policy stream before loading a checkpoint")
        if not lerobot_available():
            raise HTTPException(
                status_code=503,
                detail="VLA policy loading needs the LeRobot environment; start the web app with the lerobot_robot_elfin5 project",
            )
        checkpoint_id = str(payload.get("checkpoint_id", ""))
        selected = next((item for item in policy_checkpoints() if item["id"] == checkpoint_id), None)
        if selected is None:
            raise HTTPException(status_code=404, detail="Select a valid fine-tuned SmolVLA checkpoint")
        checkpoint = (REPO_ROOT / selected["id"]).resolve()
        try:
            checkpoint.relative_to(POLICY_OUTPUT_ROOT.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Checkpoint path is outside the training output directory") from exc

        dataset_root = Path(str(payload.get("dataset_root") or selected.get("dataset_root") or "")).expanduser()
        dataset_repo_id = str(payload.get("dataset_repo_id") or selected.get("dataset_repo_id") or "")
        task = str(payload.get("task", "")).strip()
        if not dataset_root.is_dir():
            raise HTTPException(status_code=400, detail=f"Dataset root does not exist: {dataset_root}")
        if not dataset_repo_id or not task:
            raise HTTPException(status_code=400, detail="Dataset repo_id and task instruction are required")
        if len(task) > 500:
            raise HTTPException(status_code=400, detail="Task instruction must be 500 characters or fewer")
        device = str(payload.get("device", "cuda"))
        if device not in ("cuda", "mps", "cpu", "auto"):
            raise HTTPException(status_code=400, detail="device must be cuda, mps, cpu, or auto")
        try:
            chunk_actions = int(payload.get("chunk_actions", 16))
            refill_actions = int(payload.get("refill_actions", 2))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="chunk_actions and refill_actions must be integers") from exc
        if not 1 <= chunk_actions <= 50:
            raise HTTPException(status_code=400, detail="chunk_actions must be in 1..50")
        if not 0 <= refill_actions < chunk_actions:
            raise HTTPException(
                status_code=400,
                detail="refill_actions must be non-negative and smaller than chunk_actions",
            )

        app.state.vla_loading = True
        old_controller = app.state.vla_controller
        if old_controller is not None:
            try:
                await run_in_threadpool(old_controller.close)
                app.state.vla_controller = None
            except Exception as exc:
                app.state.vla_loading = False
                raise HTTPException(status_code=409, detail=f"Could not close the prior policy: {exc}") from exc
        controller = SmolVLAPolicyRuntime()
        app.state.vla_error = None
        try:
            await run_in_threadpool(
                controller.load,
                job_name=selected["job_name"],
                checkpoint=checkpoint,
                dataset_root=dataset_root,
                dataset_repo_id=dataset_repo_id,
                task=task,
                device=device,
                chunk_actions=chunk_actions,
                refill_actions=refill_actions,
            )
        except Exception as exc:
            app.state.vla_error = str(exc)
            try:
                await run_in_threadpool(controller.close)
            except Exception:
                pass
            raise HTTPException(status_code=503, detail=f"Could not load SmolVLA checkpoint: {exc}") from exc
        finally:
            app.state.vla_loading = False
        app.state.vla_controller = controller
        app.state.vla_last_prediction = None
        app.state.vla_last_applied = None
        return vla_status()

    @app.post("/api/policy/start")
    async def start_policy(payload: dict[str, Any]) -> dict[str, Any]:
        if app.state.vla_loading:
            raise HTTPException(status_code=409, detail="Wait for the policy checkpoint to finish loading")
        controller = app.state.vla_controller
        if controller is None or not controller.loaded:
            raise HTTPException(status_code=409, detail="Load a SmolVLA checkpoint first")
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot and cameras first")
        if not app.state.websocket_active:
            raise HTTPException(status_code=409, detail="Keep the web control page connected")
        if app.state.vla_active or driver.streaming:
            raise HTTPException(status_code=409, detail="An arm/policy stream is already active")
        if app.state.gripper_control_enabled:
            raise HTTPException(status_code=409, detail="Disable gripper-only control before policy rollout")
        recorder = app.state.web_recorder
        if recorder is not None and recorder.recording:
            raise HTTPException(status_code=409, detail="Stop the active data-recording episode first")
        mode = payload.get("mode", "dry-run")
        if mode not in ("dry-run", "live"):
            raise HTTPException(status_code=400, detail="mode must be 'dry-run' or 'live'")
        speeds = {}
        for name in ("policy_speed", "joint_speed"):
            value = payload.get(name, 1.0)
            try:
                if isinstance(value, bool):
                    raise ValueError("boolean is not a speed")
                value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=400, detail=f"{name} must be a number in 0.25..1.0") from exc
            if not math.isfinite(value) or not 0.25 <= value <= 1.0:
                raise HTTPException(status_code=400, detail=f"{name} must be a number in 0.25..1.0")
            speeds[name] = value
        if mode == "live":
            if payload.get("confirm_safety") is not True:
                raise HTTPException(status_code=400, detail="Confirm the workcell and physical E-stop check")
            if payload.get("confirm_gripper") is not True:
                raise HTTPException(status_code=400, detail="Confirm the gripper work area is clear")
            if not driver.motion_allowed:
                raise HTTPException(status_code=403, detail="Set ELFIN_SERVO_ALLOW_MOTION=true before live VLA")
            if not driver.gripper.hardware_enabled:
                raise HTTPException(status_code=403, detail="Set ELFIN_SERVO_ALLOW_GRIPPER=true before live VLA")
        try:
            async with app.state.robot_io_lock:
                if (
                    mode == "live"
                    and driver.gripper.hardware_enabled
                    and not driver.gripper.synced
                ):
                    sync_mm = _env_vla_gripper_sync_mm()
                    if sync_mm is not None:
                        LOGGER.info(
                            "Syncing unsynced physical gripper to %.1f mm before live VLA start",
                            sync_mm,
                        )
                        app.state.gripper_command_active = True
                        try:
                            await run_in_threadpool(
                                driver.command_gripper_position_mm,
                                sync_mm,
                                True,
                            )
                        finally:
                            app.state.gripper_command_active = False
                observation = await run_in_threadpool(driver.get_observation)
                initial_state = driver.state_vector(observation)
                await run_in_threadpool(
                    controller.start_run,
                    mode,
                    initial_state,
                    max_joint_step_deg=driver.safety.max_joint_step_deg,
                    watchdog_sec=driver.safety.watchdog_sec,
                    policy_speed=speeds["policy_speed"],
                    joint_speed=speeds["joint_speed"],
                )
                if mode == "live":
                    await run_in_threadpool(driver.start_streaming, "joint")
        except Exception as exc:
            try:
                await run_in_threadpool(controller.stop_run)
            except Exception:
                pass
            raise HTTPException(status_code=409, detail=f"Could not start VLA {mode}: {exc}") from exc
        app.state.vla_active = True
        app.state.vla_live = mode == "live"
        app.state.vla_error = None
        app.state.vla_last_prediction = None
        app.state.vla_last_applied = initial_state
        return vla_status()

    @app.post("/api/policy/stop")
    async def stop_policy() -> dict[str, Any]:
        controller = app.state.vla_controller
        if not app.state.vla_active or controller is None:
            raise HTTPException(status_code=409, detail="No VLA policy run is active")
        was_live = app.state.vla_live
        # Set vla_stopping before clearing vla_active so the 15 Hz WebSocket loop
        # cannot mistake the shutting-down VLA stream for an active manual stream
        # and call driver.stream_tick() while driver.stop() is in flight.
        app.state.vla_stopping = True
        app.state.vla_active = False
        app.state.vla_live = False
        try:
            if was_live and driver.streaming:
                try:
                    async with app.state.robot_io_lock:
                        if driver.streaming:
                            await run_in_threadpool(driver.stop, False)
                except Exception as exc:
                    app.state.vla_error = str(exc)
            await run_in_threadpool(controller.stop_run)
        finally:
            app.state.vla_stopping = False
        return vla_status()

    @app.post("/api/policy/unload")
    async def unload_policy() -> dict[str, Any]:
        if app.state.vla_loading:
            raise HTTPException(status_code=409, detail="Wait for the policy checkpoint to finish loading")
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the VLA run before unloading its checkpoint")
        controller = app.state.vla_controller
        if controller is not None:
            await run_in_threadpool(controller.close)
            app.state.vla_controller = None
        return vla_status()

    @app.get("/api/cartesian-state")
    async def cartesian_state() -> dict[str, Any]:
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot first")
        try:
            return {"pose_mm_deg": await run_in_threadpool(driver.get_cartesian_pose)}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/camera/{name}.mjpeg")
    async def camera_stream(name: str) -> StreamingResponse:
        if name not in driver.camera.camera_names:
            raise HTTPException(status_code=404, detail="Camera must be top or wrist")
        return StreamingResponse(
            driver.camera_mjpeg_frames(name),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.post("/api/connect")
    async def connect() -> dict[str, Any]:
        try:
            observation = await run_in_threadpool(driver.connect)
            app.state.gripper_control_enabled = False
            return {
                "connected": True,
                "joints_deg": [observation[name] for name in JOINT_NAMES],
                "gripper_target_mm": observation["gripper_pos_mm"],
                "cartesian_pose_mm_deg": await run_in_threadpool(driver.get_cartesian_pose),
                "cameras": driver.get_camera_status(),
            }
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/enable")
    async def enable(payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("confirm_safety") is not True:
            raise HTTPException(
                status_code=400,
                detail="Confirm the workcell and physical E-stop safety check first",
            )
        if not driver.motion_allowed:
            raise HTTPException(
                status_code=403,
                detail="Motion is disabled; set ELFIN_SERVO_ALLOW_MOTION=true after safety checks",
            )
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect and read state first")
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the VLA policy before enabling manual arm control")
        if app.state.gripper_control_enabled:
            raise HTTPException(
                status_code=409,
                detail="Disable gripper-only mode before starting an arm stream",
            )
        if not app.state.websocket_active:
            raise HTTPException(
                status_code=409,
                detail="Open the local control WebSocket before enabling streaming",
        )
        try:
            mode = payload.get("mode", "joint")
            if mode not in ("joint", "cartesian"):
                raise ValueError("mode must be 'joint' or 'cartesian'")
            await run_in_threadpool(driver.start_streaming, mode)
            return {"streaming": True, "stream_mode": mode, "rate_hz": driver.stream_hz}
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/gripper/enable")
    async def enable_gripper(payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("confirm_safety") is not True:
            raise HTTPException(
                status_code=400,
                detail="Confirm the gripper area is clear first",
            )
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot first")
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the VLA policy before enabling gripper-only mode")
        if driver.streaming:
            raise HTTPException(status_code=409, detail="Stop the bridge arm stream first")
        if not driver.gripper.hardware_enabled:
            raise HTTPException(
                status_code=403,
                detail="Physical gripper control is disabled; set ELFIN_SERVO_ALLOW_GRIPPER=true",
            )
        if app.state.gripper_command_active:
            raise HTTPException(status_code=409, detail="Gripper command is still active")
        try:
            async with app.state.robot_io_lock:
                await run_in_threadpool(driver.check_gripper_ready, True)
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        app.state.gripper_control_enabled = True
        return {"gripper_control_enabled": True}

    @app.post("/api/gripper/disable")
    async def disable_gripper() -> dict[str, Any]:
        if app.state.gripper_command_active:
            raise HTTPException(status_code=409, detail="Wait for the current gripper move to finish")
        recorder = app.state.web_recorder
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the active VLA policy first")
        if recorder is not None and recorder.recording:
            raise HTTPException(status_code=409, detail="Stop the active recording episode first")
        app.state.gripper_control_enabled = False
        return {"gripper_control_enabled": False}

    @app.post("/api/gripper")
    async def command_gripper(payload: dict[str, Any]) -> dict[str, Any]:
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot first")
        if driver.streaming:
            raise HTTPException(
                status_code=409,
                detail="Arm ServoJ/ServoP is streaming; use its full 7-D action instead",
            )
        if not app.state.gripper_control_enabled:
            raise HTTPException(status_code=403, detail="Enable gripper-only control first")
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="VLA policy owns arm/gripper commands while active")
        if app.state.gripper_command_active:
            LOGGER.warning(
                "Rejecting overlapping gripper command target=%r mm; another command is active",
                payload.get("position_mm"),
            )
            raise HTTPException(status_code=409, detail="Gripper command is already active")
        app.state.gripper_command_active = True
        try:
            async with app.state.robot_io_lock:
                status = await run_in_threadpool(
                    driver.command_gripper_position_mm,
                    payload.get("position_mm"),
                    False,
                )
            return status
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Gripper command failed for target=%r mm", payload.get("position_mm"))
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            app.state.gripper_command_active = False

    @app.post("/api/record/start")
    async def start_web_recording(payload: dict[str, Any]) -> dict[str, Any]:
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot first")
        if driver.streaming:
            raise HTTPException(status_code=409, detail="Stop the bridge arm stream before recording")
        if app.state.vla_active:
            raise HTTPException(status_code=409, detail="Stop the VLA policy before recording a demonstration")
        if not app.state.gripper_control_enabled:
            raise HTTPException(
                status_code=409,
                detail="Enable gripper-only control before starting web recording",
            )
        if not app.state.websocket_active:
            raise HTTPException(status_code=409, detail="Keep the web control page connected while recording")
        task = str(payload.get("task", "")).strip()
        if not task:
            raise HTTPException(status_code=400, detail="Enter a task description")
        if len(task) > 500:
            raise HTTPException(status_code=400, detail="Task description must be 500 characters or fewer")
        camera_status = driver.get_camera_status()
        if any(camera_status[name].get("frames", 0) < 1 for name in ("top", "wrist")):
            raise HTTPException(status_code=409, detail="Wait for both camera previews to show frames")

        recorder = app.state.web_recorder
        if recorder is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            base = Path(os.environ.get("ELFIN_WEB_RECORD_ROOT", "./data/web-recordings"))
            root = (base / stamp).resolve()
            repo_id = f"local/elfin5-web-{stamp}"
            try:
                recorder = await run_in_threadpool(
                    app.state.recording_factory,
                    repo_id,
                    root,
                    int(round(driver.stream_hz)),
                )
            except ModuleNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Web recording requires LeRobot in this server environment. Start the app "
                        "with `uv run --project lerobot_robot_elfin5 python -m "
                        "elfin5_vla_bridge.web_test.server`."
                    ),
                ) from exc
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Could not create LeRobot dataset: {exc}") from exc
            app.state.web_recorder = recorder
            app.state.last_recording_path = str(root)
            app.state.web_recording_error = None
        try:
            await run_in_threadpool(recorder.start_episode, task)
        except Exception as exc:
            LOGGER.exception("Could not start recording episode for task=%r", task)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        LOGGER.info(
            "Started web recording episode: task=%r root=%s repo_id=%s",
            task,
            recorder.root,
            recorder.repo_id,
        )
        return {
            "recording": True,
            "repo_id": recorder.repo_id,
            "root": str(recorder.root),
            "task": task,
        }

    @app.post("/api/record/stop")
    async def stop_web_episode() -> dict[str, Any]:
        recorder = app.state.web_recorder
        if recorder is None or not recorder.recording:
            raise HTTPException(status_code=409, detail="No web recording episode is active")
        try:
            frames = await run_in_threadpool(recorder.stop_episode)
            if frames < 1:
                app.state.web_recording_error = "Episode had too few valid camera/state samples to save"
            else:
                app.state.web_recording_error = None
            LOGGER.info(
                "Operator stopped web recording episode: saved=%s frames=%d root=%s",
                frames > 0,
                frames,
                recorder.root,
            )
            return {
                "recording": False,
                "saved": frames > 0,
                "frames": frames,
                "episodes_saved": recorder.episodes_saved,
                "repo_id": recorder.repo_id,
                "root": str(recorder.root),
            }
        except Exception as exc:
            app.state.web_recording_error = str(exc)
            LOGGER.exception("Could not save web recording episode at %s", recorder.root)
            raise HTTPException(status_code=500, detail=f"Could not save episode: {exc}") from exc

    @app.post("/api/record/finish")
    async def finish_web_recording() -> dict[str, Any]:
        recorder = app.state.web_recorder
        if recorder is None:
            raise HTTPException(status_code=409, detail="No web recording dataset is open")
        if recorder.recording:
            raise HTTPException(status_code=409, detail="Stop/save the active episode first")
        root = str(recorder.root)
        try:
            await run_in_threadpool(recorder.finish)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not finalize dataset: {exc}") from exc
        app.state.web_recorder = None
        app.state.last_recording_path = root
        return {"dataset_open": False, "root": root}

    @app.post("/api/stop")
    async def stop() -> dict[str, Any]:
        controller = app.state.vla_controller
        app.state.vla_stopping = True
        try:
            if app.state.vla_active and controller is not None:
                app.state.vla_active = False
                app.state.vla_live = False
                try:
                    await run_in_threadpool(controller.stop_run)
                except Exception:
                    pass
            try:
                async with app.state.robot_io_lock:
                    await run_in_threadpool(driver.stop, True)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Stop request failed: {exc}") from exc
        finally:
            app.state.vla_stopping = False
        return {"streaming": False, "estop_latched": True, "note": "software stop requested"}

    @app.post("/api/reset-stop")
    async def reset_stop() -> dict[str, Any]:
        try:
            await run_in_threadpool(driver.reset_stop)
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"estop_latched": False}

    @app.websocket("/ws")
    async def websocket(websocket: WebSocket) -> None:
        if app.state.websocket_active:
            LOGGER.warning("Rejecting extra control WebSocket from %s", websocket.client)
            await websocket.close(code=1013, reason="Another control client is connected")
            return
        app.state.websocket_active = True
        await websocket.accept()
        LOGGER.info("Control WebSocket connected from %s", websocket.client)
        period = 1.0 / driver.stream_hz
        next_tick = time.monotonic() + period
        websocket_end_reason = "handler exited without a recorded close reason"
        disconnect_sentinel = object()
        disconnect_event = asyncio.Event()
        latest_messages: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)

        async def receive_latest() -> None:
            """Keep only the newest pending action while TCP calls are busy."""
            nonlocal websocket_end_reason
            try:
                while True:
                    message = await websocket.receive_json()
                    if latest_messages.full():
                        try:
                            latest_messages.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    latest_messages.put_nowait(message)
            except WebSocketDisconnect as exc:
                websocket_end_reason = (
                    f"client disconnected (code={exc.code}, reason={exc.reason!r})"
                )
                LOGGER.info("Control WebSocket receiver ended: %s", websocket_end_reason)
                disconnect_event.set()
                if latest_messages.full():
                    try:
                        latest_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                latest_messages.put_nowait(disconnect_sentinel)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                websocket_end_reason = f"receiver error: {type(exc).__name__}: {exc}"
                LOGGER.exception("Control WebSocket receiver failed")
                if latest_messages.full():
                    try:
                        latest_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                latest_messages.put_nowait({"_reader_error": str(exc)})

        receiver = asyncio.create_task(receive_latest())
        consecutive_telemetry_errors = 0
        try:
            await websocket.send_json({"type": "status", "status": await status()})
            while True:
                wait_timeout = max(0.0, next_tick - time.monotonic())
                if wait_timeout == 0.0:
                    try:
                        message = latest_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        message = None
                else:
                    try:
                        message = await asyncio.wait_for(
                            latest_messages.get(), timeout=wait_timeout
                        )
                    except asyncio.TimeoutError:
                        message = None
                # Drain anything already buffered. The last received action is
                # the only one applied; stale gripper targets are discarded.
                while not latest_messages.empty():
                    message = latest_messages.get_nowait()
                if disconnect_event.is_set() or message is disconnect_sentinel:
                    LOGGER.info("Control WebSocket loop observed disconnect: %s", websocket_end_reason)
                    break
                action_dispatched = False
                if message is not None:
                    if not isinstance(message, dict):
                        raise SafetyError("WebSocket messages must be JSON objects")
                    if "_reader_error" in message:
                        raise RuntimeError(message["_reader_error"])
                    if message.get("type") == "action":
                        if app.state.vla_stopping:
                            continue
                        if app.state.vla_active:
                            raise SafetyError("VLA policy owns the 15 Hz action stream")
                        if not driver.streaming:
                            raise SafetyError("Enable ServoJ streaming before sending targets")
                        mode = message.get("mode", "joint")
                        if mode != driver.stream_mode:
                            raise SafetyError(
                                f"Action mode {mode!r} does not match active {driver.stream_mode!r} stream"
                            )
                        send = (
                            driver.send_cartesian_action
                            if mode == "cartesian"
                            else driver.send_action
                        )
                        async with app.state.robot_io_lock:
                            if app.state.vla_stopping or app.state.vla_active or not driver.streaming:
                                continue
                            await run_in_threadpool(send, message.get("action", []))
                        action_dispatched = True

                now = time.monotonic()
                tick_due = now >= next_tick
                if tick_due:
                    next_tick += period
                    if now - next_tick > period:
                        # Avoid back-to-back burst ticks after a stall or pause.
                        next_tick = now + period

                if (
                    tick_due
                    and driver.streaming
                    and not action_dispatched
                    and not app.state.vla_active
                    and not app.state.vla_stopping
                ):
                    async with app.state.robot_io_lock:
                        if (
                            driver.streaming
                            and not app.state.vla_active
                            and not app.state.vla_stopping
                        ):
                            await run_in_threadpool(driver.stream_tick)
                if app.state.vla_active or app.state.vla_stopping:
                    # The policy path dispatches its own one safety-limited action
                    # in the telemetry block below; do not also send stream_tick().
                    action_dispatched = True

                # Poll telemetry and dispatch VLA actions on the fixed 15 Hz schedule.
                # The transport serializes each TCP request; this is intentionally
                # a test interface, not a hard-real-time servo controller.
                if (
                    tick_due
                    and driver.connected
                    and not app.state.gripper_command_active
                ):
                    vla_action = None
                    controller = app.state.vla_controller
                    if app.state.vla_active and controller is not None:
                        async with app.state.robot_io_lock:
                            full_observation = await run_in_threadpool(driver.get_observation)
                        observation = _observation_telemetry(driver, full_observation)
                        camera_status = driver.get_camera_status()
                        vla_action = await run_in_threadpool(
                            controller.next_action,
                            full_observation,
                            camera_status,
                        )
                        if app.state.vla_active:
                            if app.state.vla_live:
                                controller.check_live_freshness()
                            target = vla_action if vla_action is not None else controller.hold_action
                            if target is None:
                                raise SafetyError("VLA has no safe hold target")
                            if app.state.vla_live and driver.streaming:
                                if (
                                    driver.gripper_retry_pending
                                    and driver.pending_gripper_target_mm is not None
                                    and driver.safety.commanded_action is not None
                                ):
                                    submitted = [
                                        *driver.safety.commanded_action[:6],
                                        float(driver.pending_gripper_target_mm),
                                    ]
                                else:
                                    raw_target = list(target)
                                    submitted = list(raw_target)
                                    if hasattr(controller, "smooth_joint_action"):
                                        submitted = controller.smooth_joint_action(
                                            submitted, driver.safety.commanded_action
                                        )
                                    submitted = controller.limit_joint_action(
                                        submitted, driver.safety.commanded_action
                                    )
                                    if hasattr(controller, "coordinate_gripper_close"):
                                        submitted = controller.coordinate_gripper_close(
                                            raw_target=raw_target,
                                            limited_target=submitted,
                                            anchor=driver.safety.commanded_action,
                                        )
                                    else:
                                        submitted = controller.rate_limit_gripper(submitted)
                                async with app.state.robot_io_lock:
                                    if app.state.vla_active and app.state.vla_live and driver.streaming:
                                        applied = await run_in_threadpool(driver.send_action, submitted)
                                    else:
                                        applied = None
                            elif not app.state.vla_live:
                                applied = await run_in_threadpool(controller.clamp_preview, target)
                            else:
                                applied = None
                            if applied is not None:
                                await run_in_threadpool(controller.note_applied, applied)
                                if vla_action is not None:
                                    app.state.vla_last_prediction = vla_action
                                app.state.vla_last_applied = applied
                    else:
                        try:
                            async with app.state.robot_io_lock:
                                observation = await run_in_threadpool(driver.get_telemetry)
                        except RuntimeError as exc:
                            if driver.streaming or app.state.vla_active:
                                raise
                            consecutive_telemetry_errors += 1
                            LOGGER.warning(
                                "Skipping read-only telemetry tick after robot read error #%d; "
                                "recording remains active: %s",
                                consecutive_telemetry_errors,
                                exc,
                            )
                            next_tick = time.monotonic() + period
                            continue
                        if consecutive_telemetry_errors:
                            LOGGER.info(
                                "Robot telemetry recovered after %d consecutive read error(s)",
                                consecutive_telemetry_errors,
                            )
                            consecutive_telemetry_errors = 0
                        camera_status = driver.get_camera_status()
                    recorder = app.state.web_recorder
                    if recorder is not None and recorder.recording:
                        try:
                            images = {
                                name: driver.camera.read(name).rgb
                                for name in ("top", "wrist")
                            }
                            recorded_state = [
                                *observation["joints_deg"],
                                float(observation["gripper_target_mm"][0]),
                            ]
                            await run_in_threadpool(recorder.add_sample, recorded_state, images)
                        except Exception as exc:
                            app.state.web_recording_error = str(exc)
                            LOGGER.exception(
                                "Stopping web recording after sample failure: frames=%d root=%s",
                                recorder.episode_frames,
                                recorder.root,
                            )
                            try:
                                frames = await run_in_threadpool(recorder.stop_episode)
                                LOGGER.warning(
                                    "Web recording auto-stopped after sample failure: saved=%s frames=%d root=%s",
                                    frames > 0,
                                    frames,
                                    recorder.root,
                                )
                            except Exception:
                                LOGGER.exception("Could not save episode after sample failure at %s", recorder.root)
                    telemetry = {
                        "type": "telemetry",
                        "observation": observation,
                        "cartesian_pose_mm_deg": (
                            await run_in_threadpool(driver.get_cartesian_pose)
                            if driver.stream_mode == "cartesian"
                            else None
                        ),
                        "cameras": camera_status,
                        "gripper": driver.get_gripper_status(),
                        "gripper_control_enabled": app.state.gripper_control_enabled,
                        "gripper_command_active": app.state.gripper_command_active,
                        "streaming": bool(driver.streaming and not app.state.vla_stopping),
                        "estop_latched": driver.safety.estop_latched,
                        "commanded_action": driver.commanded_action,
                        "web_recording": {
                            "active": bool(recorder is not None and recorder.recording),
                            "dataset_open": recorder is not None,
                            "episode_frames": recorder.episode_frames if recorder is not None else 0,
                            "episodes_saved": recorder.episodes_saved if recorder is not None else 0,
                            "root": str(recorder.root) if recorder is not None else app.state.last_recording_path,
                            "error": app.state.web_recording_error,
                            "available": lerobot_available(),
                            "connected": driver.connected,
                            "streaming": bool(driver.streaming and not app.state.vla_stopping),
                            "gripper_control_enabled": app.state.gripper_control_enabled,
                            "websocket_active": app.state.websocket_active,
                            "ready": bool(
                                driver.connected
                                and not driver.streaming
                                and app.state.gripper_control_enabled
                                and app.state.websocket_active
                                and lerobot_available()
                                and not app.state.vla_active
                            ),
                        },
                        "vla_policy": vla_status(),
                    }
                    await websocket.send_json(telemetry)
        except WebSocketDisconnect as exc:
            websocket_end_reason = (
                f"client disconnected (code={exc.code}, reason={exc.reason!r})"
            )
            LOGGER.info("Control WebSocket ended: %s", websocket_end_reason)
        except (SafetyError, OSError, ValueError, RuntimeError) as exc:
            websocket_end_reason = f"handler error: {type(exc).__name__}: {exc}"
            LOGGER.exception("Control WebSocket handler failed")
            if app.state.vla_active:
                app.state.vla_error = str(exc)
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        except Exception as exc:
            websocket_end_reason = f"handler error: {type(exc).__name__}: {exc}"
            LOGGER.exception("Control WebSocket handler failed unexpectedly")
            if app.state.vla_active:
                app.state.vla_error = f"{type(exc).__name__}: {exc}"
            try:
                await websocket.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            receiver.cancel()
            try:
                await receiver
            except asyncio.CancelledError:
                pass
            recorder = app.state.web_recorder
            if recorder is not None and recorder.recording:
                try:
                    frames = await run_in_threadpool(recorder.stop_episode)
                    LOGGER.warning(
                        "Web recording auto-stopped because control WebSocket ended (%s): "
                        "saved=%s frames=%d root=%s",
                        websocket_end_reason,
                        frames > 0,
                        frames,
                        recorder.root,
                    )
                except Exception as exc:
                    app.state.web_recording_error = str(exc)
                    LOGGER.exception(
                        "Failed to auto-save web recording after WebSocket end (%s), root=%s",
                        websocket_end_reason,
                        recorder.root,
                    )
            controller = app.state.vla_controller
            if app.state.vla_active and controller is not None:
                try:
                    await run_in_threadpool(controller.stop_run)
                except Exception as exc:
                    app.state.vla_error = str(exc)
                app.state.vla_active = False
                app.state.vla_live = False
            if driver.streaming:
                try:
                    await run_in_threadpool(driver.stop, True)
                except Exception:
                    LOGGER.exception("Could not stop the robot stream during WebSocket cleanup")
            app.state.websocket_active = False
            LOGGER.info("Control WebSocket cleanup complete: %s", websocket_end_reason)

    return app


app = create_app()


def main() -> None:
    host = os.environ.get("ELFIN_WEB_HOST", "0.0.0.0")
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = host.lower() == "localhost"
    if not is_loopback and os.environ.get("ELFIN_WEB_ALLOW_REMOTE", "true").lower() not in (
        "1", "true", "yes", "on"
    ):
        raise SystemExit(
            "Refusing non-local bind; set ELFIN_WEB_ALLOW_REMOTE=true or ELFIN_WEB_HOST=127.0.0.1"
        )
    port = _env_int("ELFIN_WEB_PORT", 8080)
    if not is_loopback:
        LOGGER.warning(
            "Binding web UI on %s:%d without authentication; use only on a trusted LAN/Tailscale network",
            host,
            port,
        )
    # MJPEG and WebSocket responses are long-lived; bound shutdown wait so one
    # Ctrl+C can close them cleanly without requiring a second interrupt.
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
