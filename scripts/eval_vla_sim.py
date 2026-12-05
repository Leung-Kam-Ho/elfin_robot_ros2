#!/usr/bin/env python3
"""Evaluate a trained SmolVLA checkpoint against recorded episodes and Gazebo sim.

Supports three modes:
  1. offline     : Predict actions over a recorded episode (open-loop) and compute
                   per-joint MAE/RMSE, gripper MAE, chunk boundary jumps, and latency.
                   With ``--execute-sim``, also replays the predicted trajectory in Gazebo.
  2. hybrid      : Live 15 Hz ``SmolVLAPolicyRuntime`` rollout driving Gazebo Elfin5
                   through ``Elfin5Robot`` using *recorded* top/wrist frames paired with
                   *live* Gazebo joint state (avoids sim-to-real visual OOD).
  3. closed-loop : Live 15 Hz ``SmolVLAPolicyRuntime`` rollout driving Gazebo Elfin5
                   using *live Gazebo* top/wrist cameras (full system integration test).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from elfin5_vla_bridge.rates import (
    CONTROL_HZ,
    CONTROL_PERIOD_SEC,
    DEFAULT_JOINT_STEP_DEG,
    DEFAULT_WATCHDOG_SEC,
)
from elfin5_vla_bridge.robot.camera_stub import CameraStub
from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot
from elfin5_vla_bridge.robot.safety import GRIPPER_LIMITS_MM, JOINT_NAMES, SafetyController
from elfin5_vla_bridge.robot.transport import ElfinTcpTransport
from elfin5_vla_bridge.web_test.vla_policy import ACTION_NAMES, SmolVLAPolicyRuntime


def _to_rgb_uint8(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _to_vec7(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(x) for x in value]


def reset_gazebo_pose(sim_http_url: str, state7: list[float], timeout_sec: float = 4.0) -> list[float]:
    url = sim_http_url.rstrip("/") + "/sim/reset"
    payload = json.dumps(
        {
            "joints_deg": [float(x) for x in state7[:6]],
            "gripper_mm": float(state7[6]),
            "timeout_sec": float(timeout_sec),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_sec + 2.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("ok"):
        raise RuntimeError(f"Gazebo reset failed: {data}")
    return [float(x) for x in data["joints_deg"]]


def discover_default_checkpoint() -> Path:
    root = REPO_ROOT / "outputs" / "train" / "smolvla_elfin5"
    preferred = [
        root / "smolvla_base_yellow_object_full",
        root / "libero_transfer_yellow_object_full",
    ]
    candidates = preferred + sorted(root.iterdir(), reverse=True) if root.is_dir() else []
    for job_dir in candidates:
        ckpt_dir = job_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        steps = sorted(
            (p for p in ckpt_dir.iterdir() if p.name.isdigit()),
            key=lambda p: int(p.name),
            reverse=True,
        )
        for step in steps:
            model_dir = step / "pretrained_model"
            if (model_dir / "config.json").is_file():
                return model_dir
    raise FileNotFoundError(f"No SmolVLA checkpoints found under {root}")


def load_episode(repo_id: str, root: Path, episode: int):
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        episodes=[episode],
        return_uint8=True,
    )
    if len(dataset) == 0:
        raise ValueError(f"Episode {episode} in {root} has no frames")
    return dataset


def build_sim_robot(
    sim_host: str,
    sim_port: int,
    top_cam_url: str,
    wrist_cam_url: str,
    max_joint_step_deg: float,
    watchdog_sec: float,
) -> Elfin5Robot:
    return Elfin5Robot(
        transport=ElfinTcpTransport(host=sim_host, port=sim_port, robot_id=0),
        safety=SafetyController(
            max_joint_step_deg=max_joint_step_deg,
            watchdog_sec=watchdog_sec,
        ),
        camera=CameraStub(devices={"top": top_cam_url, "wrist": wrist_cam_url}),
        motion_allowed=True,
        gripper_allowed=True,
        stream_hz=CONTROL_HZ,
    )


def run_offline_eval(args, runtime: SmolVLAPolicyRuntime, dataset) -> dict[str, Any]:
    from lerobot.policies import make_robot_action
    from lerobot.utils.constants import OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame

    total = min(len(dataset), args.max_frames) if args.max_frames > 0 else len(dataset)
    gt_actions: list[list[float]] = []
    pred_actions: list[list[float]] = []
    chunk_latencies_ms: list[float] = []
    boundary_jumps_deg: list[float] = []

    runtime.engine.reset()
    idx = 0
    while idx < total:
        sample = dataset[idx]
        state = _to_vec7(sample["observation.state"])
        obs = {name: state[i] for i, name in enumerate(ACTION_NAMES)}
        obs["top"] = _to_rgb_uint8(sample["observation.images.top"])
        obs["wrist"] = _to_rgb_uint8(sample["observation.images.wrist"])
        frame = build_dataset_frame(runtime.features, obs, prefix=OBS_STR)

        t0 = time.perf_counter()
        chunk_preds: list[list[float]] = []
        steps_in_chunk = min(args.chunk_actions, total - idx)
        for _ in range(steps_in_chunk):
            output = runtime.engine.get_action(frame)
            tensor = output.unsqueeze(0) if output.ndim == 1 else output
            action_dict = make_robot_action(tensor, runtime.features)
            chunk_preds.append([float(action_dict[name]) for name in ACTION_NAMES])
        runtime.policy.drop_queued_actions()
        chunk_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if pred_actions and chunk_preds:
            jump = max(abs(a - b) for a, b in zip(pred_actions[-1][:6], chunk_preds[0][:6]))
            boundary_jumps_deg.append(jump)

        for offset, pred in enumerate(chunk_preds):
            gt = _to_vec7(dataset[idx + offset]["action"])
            gt_actions.append(gt)
            pred_actions.append(pred)
        idx += steps_in_chunk

    gt_arr = np.asarray(gt_actions, dtype=np.float64)
    pred_arr = np.asarray(pred_actions, dtype=np.float64)
    err = np.abs(pred_arr - gt_arr)
    rmse = np.sqrt(np.mean((pred_arr - gt_arr) ** 2, axis=0))
    mae = np.mean(err, axis=0)

    pred_grippers = pred_arr[:, 6]
    out_of_range_gripper = int(
        np.sum((pred_grippers < GRIPPER_LIMITS_MM[0]) | (pred_grippers > GRIPPER_LIMITS_MM[1]))
    )

    metrics = {
        "mode": "offline",
        "episode": args.episode,
        "frames_evaluated": len(pred_actions),
        "chunk_actions": args.chunk_actions,
        "mean_chunk_latency_ms": round(float(np.mean(chunk_latencies_ms)), 2),
        "p95_chunk_latency_ms": round(float(np.percentile(chunk_latencies_ms, 95)), 2),
        "per_feature_mae": {
            name: round(float(mae[i]), 3) for i, name in enumerate(ACTION_NAMES)
        },
        "per_feature_rmse": {
            name: round(float(rmse[i]), 3) for i, name in enumerate(ACTION_NAMES)
        },
        "mean_joint_mae_deg": round(float(np.mean(mae[:6])), 3),
        "gripper_mae_mm": round(float(mae[6]), 3),
        "pred_gripper_range_mm": [
            round(float(np.min(pred_grippers)), 3),
            round(float(np.max(pred_grippers)), 3),
        ],
        "out_of_range_gripper_predictions": out_of_range_gripper,
        "max_chunk_boundary_jump_deg": round(
            float(max(boundary_jumps_deg)) if boundary_jumps_deg else 0.0, 3
        ),
    }

    if args.execute_sim:
        initial_state = _to_vec7(dataset[0]["observation.state"])
        reset_gazebo_pose(args.sim_http_url, initial_state)
        robot = build_sim_robot(
            args.sim_host,
            args.sim_port,
            f"{args.sim_http_url.rstrip('/')}/top.mjpg",
            f"{args.sim_http_url.rstrip('/')}/wrist.mjpg",
            args.max_joint_step_deg,
            args.watchdog_sec,
        )
        max_clamp = 0.0
        overruns = 0
        try:
            robot.connect()
            robot.start_streaming("joint")
            next_tick = time.monotonic()
            for pred in pred_actions:
                cmd = list(pred)
                cmd[6] = max(GRIPPER_LIMITS_MM[0], min(GRIPPER_LIMITS_MM[1], float(cmd[6])))
                applied = robot.send_action(cmd)
                max_clamp = max(
                    max_clamp,
                    *(abs(r - s) for r, s in zip(pred[:6], applied[:6])),
                )
                next_tick += CONTROL_PERIOD_SEC
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    overruns += 1
                    next_tick = time.monotonic()
            final_joints = robot.get_telemetry()["joints_deg"]
            metrics["sim_replay"] = {
                "overruns": overruns,
                "max_safety_clamp_deg": round(max_clamp, 3),
                "final_sim_joints_deg": [round(v, 3) for v in final_joints],
                "final_gt_joints_deg": [round(v, 3) for v in gt_actions[-1][:6]],
            }
        finally:
            if robot.streaming:
                robot.stop(latch=True)
            robot.disconnect()

    return metrics


def run_live_sim_eval(args, runtime: SmolVLAPolicyRuntime, dataset, mode: str) -> dict[str, Any]:
    initial_state = _to_vec7(dataset[0]["observation.state"])
    reset_gazebo_pose(args.sim_http_url, initial_state)

    top_url = f"{args.sim_http_url.rstrip('/')}/top.mjpg"
    wrist_url = f"{args.sim_http_url.rstrip('/')}/wrist.mjpg"
    robot = build_sim_robot(
        args.sim_host,
        args.sim_port,
        top_url,
        wrist_url,
        args.max_joint_step_deg,
        args.watchdog_sec,
    )

    total_ticks = min(len(dataset), args.max_frames) if args.max_frames > 0 else len(dataset)
    if mode == "closed-loop" and args.max_frames <= 0:
        total_ticks = min(150, len(dataset))  # 10s default for closed-loop smoke test

    try:
        robot.connect()
        if mode == "closed-loop":
            # Wait up to 8s for Gazebo MJPEG streams to deliver fresh frames.
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                obs = robot.get_observation()
                cam_status = robot.get_camera_status()
                if runtime._cameras_fresh(obs, cam_status):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(
                    f"Gazebo cameras did not become fresh in time: {robot.get_camera_status()}"
                )

        telemetry = robot.get_telemetry()
        start_state = [*telemetry["joints_deg"], initial_state[6]]
        robot.start_streaming("joint")
        runtime.start_run(
            "live",
            start_state,
            max_joint_step_deg=args.max_joint_step_deg,
            watchdog_sec=args.watchdog_sec,
            policy_speed=args.policy_speed,
            joint_speed=args.joint_speed,
        )

        predictions = 0
        holds = 0
        overruns = 0
        joint_errors: list[list[float]] = []
        next_tick = time.monotonic()

        for tick in range(total_ticks):
            if mode == "hybrid":
                sample = dataset[tick]
                live_tel = robot.get_telemetry()
                obs = {
                    joint: float(val)
                    for joint, val in zip(JOINT_NAMES, live_tel["joints_deg"])
                }
                obs["gripper_pos_mm"] = float(live_tel["gripper_target_mm"][0])
                obs["top"] = _to_rgb_uint8(sample["observation.images.top"])
                obs["wrist"] = _to_rgb_uint8(sample["observation.images.wrist"])
                cam_status = {
                    "top": {"running": True, "frames": tick + 1, "last_frame_age_sec": 0.0, "last_error": None},
                    "wrist": {"running": True, "frames": tick + 1, "last_frame_age_sec": 0.0, "last_error": None},
                }
            else:
                obs = robot.get_observation()
                cam_status = robot.get_camera_status()

            action = runtime.next_action(obs, cam_status)
            if action is None:
                runtime.check_live_freshness()
                hold = runtime.hold_action or start_state
                applied = robot.send_action(hold)
                holds += 1
            else:
                predictions += 1
                target = runtime.limit_joint_action(runtime.rate_limit_gripper(action))
                applied = robot.send_action(target)
                runtime.note_applied(applied)

            if tick < len(dataset):
                gt_state = _to_vec7(dataset[tick]["observation.state"])
                joint_errors.append(
                    [abs(a - b) for a, b in zip(applied[:6], gt_state[:6])]
                )

            next_tick += CONTROL_PERIOD_SEC
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                overruns += 1
                next_tick = time.monotonic()

        final_tel = robot.get_telemetry()
        status = runtime.status()
        metrics = {
            "mode": mode,
            "episode": args.episode,
            "ticks": total_ticks,
            "predictions_applied": predictions,
            "hold_ticks": holds,
            "overruns": overruns,
            "policy_speed": args.policy_speed,
            "joint_speed": args.joint_speed,
            "actions_skipped": status["actions_skipped"],
            "chunks_expired": status["chunks_expired"],
            "mean_tracking_error_vs_ep_deg": (
                round(float(np.mean(joint_errors)), 3) if joint_errors else None
            ),
            "final_sim_joints_deg": [round(v, 3) for v in final_tel["joints_deg"]],
            "final_gripper_mm": round(float(final_tel["gripper_target_mm"][0]), 2),
        }
        return metrics
    finally:
        runtime.stop_run()
        if robot.streaming:
            robot.stop(latch=True)
        robot.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("offline", "hybrid", "closed-loop"),
        default="hybrid",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "data" / "elfin5-yellow-merged")
    parser.add_argument("--dataset-repo-id", default="local/elfin5-yellow-merged")
    parser.add_argument(
        "--task", default="Move the yellow object from the mat to the paper"
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--chunk-actions", type=int, default=16)
    parser.add_argument("--refill-actions", type=int, default=6)
    parser.add_argument("--policy-speed", type=float, default=1.0)
    parser.add_argument("--joint-speed", type=float, default=1.0)
    parser.add_argument("--max-joint-step-deg", type=float, default=DEFAULT_JOINT_STEP_DEG)
    parser.add_argument("--watchdog-sec", type=float, default=max(DEFAULT_WATCHDOG_SEC, 0.5))
    parser.add_argument("--sim-host", default="127.0.0.1")
    parser.add_argument("--sim-port", type=int, default=10004)
    parser.add_argument("--sim-http-url", default="http://127.0.0.1:6082")
    parser.add_argument("--execute-sim", action="store_true", help="In offline mode, replay predicted actions in Gazebo")
    parser.add_argument(
        "--log-out",
        type=Path,
        default=REPO_ROOT / "outputs" / "rollout_logs" / "gazebo_vla_eval.jsonl",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint or discover_default_checkpoint()
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Dataset:    {args.dataset_root} (episode {args.episode})", flush=True)
    print(f"Mode:       {args.mode} (device={args.device})", flush=True)

    dataset = load_episode(args.dataset_repo_id, args.dataset_root, args.episode)
    runtime = SmolVLAPolicyRuntime()
    try:
        runtime.load(
            job_name=checkpoint.parents[2].name if len(checkpoint.parents) >= 3 else "custom",
            checkpoint=checkpoint,
            dataset_root=args.dataset_root,
            dataset_repo_id=args.dataset_repo_id,
            task=args.task,
            device=args.device,
            chunk_actions=args.chunk_actions,
            refill_actions=args.refill_actions,
        )
        print(f"Loaded SmolVLA on device={runtime.device}", flush=True)
        if args.mode == "offline":
            metrics = run_offline_eval(args, runtime, dataset)
        else:
            metrics = run_live_sim_eval(args, runtime, dataset, mode=args.mode)
    finally:
        runtime.close()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "dataset_root": str(args.dataset_root),
        "device": runtime.device,
        **metrics,
    }
    args.log_out.parent.mkdir(parents=True, exist_ok=True)
    with args.log_out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
