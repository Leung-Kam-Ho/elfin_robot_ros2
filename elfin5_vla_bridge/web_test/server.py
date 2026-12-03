"""Local FastAPI/WebSocket test client for the reusable Elfin5 driver.

Run with ``python -m elfin5_vla_bridge.web_test.server``. The default bind is
localhost, motion is disabled by default, and connecting is read-only.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import JOINT_LIMITS_DEG, JOINT_NAMES, SafetyError


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    value = default if raw is None or raw == "" else int(raw)
    if not 1 <= value <= 65535:
        raise RuntimeError(f"{name} must be in 1..65535")
    return value


def create_app(robot: Elfin5Robot | None = None) -> FastAPI:
    driver = robot or Elfin5Robot.from_env()
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await run_in_threadpool(driver.disconnect)

    app = FastAPI(
        title="Elfin5 ServoJ Local Test",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.robot = driver
    app.state.websocket_active = False
    app.state.last_telemetry_at = 0.0

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            Path(__file__).with_name("index.html"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "connected": driver.connected,
            "streaming": driver.streaming,
            "motion_allowed": driver.motion_allowed,
            "estop_latched": driver.safety.estop_latched,
            "stream_hz": driver.stream_hz,
            "joint_units": "degrees",
            "gripper_command_units": "millimetres (0=closed, 140=fully open)",
            "gripper_feedback": "normalized position [0, 1]",
            "joint_limits_deg": JOINT_LIMITS_DEG,
            "action_semantics": "absolute target [j1..j6 degrees, gripper millimetres 0..140]",
            "cameras": driver.get_camera_status(),
            "gripper": driver.get_gripper_status(),
        }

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
            return {
                "connected": True,
                "joints_deg": [observation[name] for name in JOINT_NAMES],
                "gripper_target_mm": observation["gripper_pos_mm"],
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
        if not app.state.websocket_active:
            raise HTTPException(
                status_code=409,
                detail="Open the local control WebSocket before enabling streaming",
            )
        try:
            await run_in_threadpool(driver.start_streaming)
            return {"streaming": True, "rate_hz": driver.stream_hz}
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/gripper")
    async def command_gripper(payload: dict[str, Any]) -> dict[str, Any]:
        if not driver.connected:
            raise HTTPException(status_code=409, detail="Connect to the robot first")
        if driver.streaming:
            raise HTTPException(
                status_code=409,
                detail="ServoJ is active; use the full joint-plus-gripper action stream",
            )
        try:
            gripper = await run_in_threadpool(
                driver.command_gripper_position_mm, payload.get("position_mm")
            )
            return gripper
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/stop")
    async def stop() -> dict[str, Any]:
        try:
            await run_in_threadpool(driver.stop, True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Stop request failed: {exc}") from exc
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
            await websocket.close(code=1013, reason="Another control client is connected")
            return
        app.state.websocket_active = True
        await websocket.accept()
        period = 1.0 / driver.stream_hz
        last_read = 0.0
        latest_messages: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=1)

        async def receive_latest() -> None:
            """Keep only the newest pending action while TCP calls are busy."""
            try:
                while True:
                    message = await websocket.receive_json()
                    if latest_messages.full():
                        try:
                            latest_messages.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    latest_messages.put_nowait(message)
            except WebSocketDisconnect:
                if latest_messages.full():
                    try:
                        latest_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                latest_messages.put_nowait(None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if latest_messages.full():
                    try:
                        latest_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                latest_messages.put_nowait({"_reader_error": str(exc)})

        receiver = asyncio.create_task(receive_latest())
        try:
            await websocket.send_json({"type": "status", "status": await status()})
            while True:
                started = time.monotonic()
                timed_out = False
                try:
                    message = await asyncio.wait_for(latest_messages.get(), timeout=period)
                except asyncio.TimeoutError:
                    message = None
                    timed_out = True
                # Drain anything already buffered. The last received action is
                # the only one applied; stale gripper targets are discarded.
                while not latest_messages.empty():
                    message = latest_messages.get_nowait()
                if message is None:
                    if not timed_out:
                        break
                action_dispatched = False
                if message is not None:
                    if not isinstance(message, dict):
                        raise SafetyError("WebSocket messages must be JSON objects")
                    if "_reader_error" in message:
                        raise RuntimeError(message["_reader_error"])
                    if message.get("type") == "action":
                        if not driver.streaming:
                            raise SafetyError("Enable ServoJ streaming before sending targets")
                        await run_in_threadpool(
                            driver.send_action, message.get("action", [])
                        )
                        action_dispatched = True

                if driver.streaming and not action_dispatched:
                    await run_in_threadpool(driver.stream_tick)

                # Poll actual joints at 5 Hz while the command stream runs. The
                # transport serializes each TCP request; this is intentionally
                # a test interface, not a hard-real-time servo controller.
                if driver.connected and time.monotonic() - last_read >= period:
                    observation = await run_in_threadpool(driver.get_telemetry)
                    last_read = time.monotonic()
                    telemetry = {
                        "type": "telemetry",
                        "observation": observation,
                        "cameras": driver.get_camera_status(),
                        "gripper": driver.get_gripper_status(),
                        "streaming": driver.streaming,
                        "estop_latched": driver.safety.estop_latched,
                        "commanded_action": driver.safety.commanded_action,
                    }
                    await websocket.send_json(telemetry)
                remaining = period - (time.monotonic() - started)
                if remaining > 0:
                    await asyncio.sleep(remaining)
        except WebSocketDisconnect:
            pass
        except (SafetyError, OSError, ValueError, RuntimeError) as exc:
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        finally:
            receiver.cancel()
            try:
                await receiver
            except asyncio.CancelledError:
                pass
            if driver.streaming:
                try:
                    await run_in_threadpool(driver.stop, True)
                except Exception:
                    pass
            app.state.websocket_active = False

    return app


app = create_app()


def main() -> None:
    host = os.environ.get("ELFIN_WEB_HOST", "127.0.0.1")
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = host.lower() == "localhost"
    if not is_loopback and os.environ.get("ELFIN_WEB_ALLOW_REMOTE", "false").lower() not in (
        "1", "true", "yes", "on"
    ):
        raise SystemExit(
            "Refusing non-local bind; set ELFIN_WEB_ALLOW_REMOTE=true only on a trusted network"
        )
    port = _env_int("ELFIN_WEB_PORT", 8080)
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
