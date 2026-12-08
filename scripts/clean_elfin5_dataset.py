#!/usr/bin/env python3
"""Clean a merged 15 Hz Elfin5 LeRobot dataset by removing aborted episodes and idle pauses.

Pipeline order:
  1. scripts/merge_elfin5_datasets.py   -> data/elfin5-yellow-merged
  2. scripts/clean_elfin5_dataset.py    -> data/elfin5-yellow-cleaned
  3. scripts/inspect_elfin5_dataset.py  -> validate finalized schema & stats

Source datasets are never modified. For every kept episode, leading/trailing
stillness is trimmed and long mid-episode dead pauses (where both arm joints and
gripper targets stay unchanged) are collapsed to a few frames, then actions are
re-paired with the next kept frame so trajectories remain continuous at 15 FPS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _to_vec7(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32).reshape(7)


def _to_rgb_uint8(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    if arr.shape != (480, 640, 3):
        raise ValueError(f"Expected RGB image shape (480, 640, 3), got {arr.shape}")
    return np.ascontiguousarray(arr)


def select_kept_indices(
    states: np.ndarray,
    actions: np.ndarray,
    *,
    joint_threshold_deg: float = 0.05,
    gripper_threshold_mm: float = 1.0,
    trim_leading_keep: int = 1,
    trim_trailing_keep: int = 2,
    max_mid_idle_run: int = 1,
    gripper_close_dwell_frames: int = 18,
) -> list[int]:
    """Choose frame indices to keep for a single episode."""
    n = len(states)
    if n < 2:
        return []

    # A frame i is considered active if its transition to i+1 (or its recorded action)
    # moves any arm joint beyond joint_threshold_deg or changes gripper beyond gripper_threshold_mm.
    active = np.zeros(n, dtype=bool)
    gripper_closing = np.zeros(n, dtype=bool)
    for i in range(n):
        nxt_state = states[i + 1] if i + 1 < n else actions[i]
        joint_delta = max(
            float(np.max(np.abs(nxt_state[:6] - states[i, :6]))),
            float(np.max(np.abs(actions[i, :6] - states[i, :6]))),
        )
        grip_step_state = float(nxt_state[6] - states[i, 6])
        grip_step_action = float(actions[i, 6] - states[i, 6])
        grip_delta = max(abs(grip_step_state), abs(grip_step_action))
        active[i] = (joint_delta >= joint_threshold_deg) or (
            grip_delta >= gripper_threshold_mm
        )
        # GripperStub echoes commanded width immediately while the physical
        # Robotiq still needs ~1 s to close; preserve post-close dwell frames.
        gripper_closing[i] = (
            min(grip_step_state, grip_step_action) <= -gripper_threshold_mm
        )

    active_indices = np.flatnonzero(active)
    if len(active_indices) == 0:
        return []

    first_active = int(active_indices[0])
    last_active = int(active_indices[-1])

    start_idx = max(0, first_active - max(0, int(trim_leading_keep)))
    end_idx = min(n - 1, last_active + max(0, int(trim_trailing_keep)))

    kept: list[int] = []
    idle_run = 0
    post_close_dwell_remaining = 0
    for i in range(start_idx, end_idx + 1):
        # Always preserve the trimmed leading/trailing window boundaries.
        if i < first_active or i > last_active:
            kept.append(i)
            continue
        if active[i]:
            kept.append(i)
            idle_run = 0
            if gripper_closing[i]:
                post_close_dwell_remaining = max(0, int(gripper_close_dwell_frames))
            else:
                post_close_dwell_remaining = 0
        else:
            idle_run += 1
            if post_close_dwell_remaining > 0:
                kept.append(i)
                post_close_dwell_remaining -= 1
            elif idle_run <= max_mid_idle_run:
                kept.append(i)
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/elfin5-yellow-merged"),
        help="Source merged LeRobot dataset directory",
    )
    parser.add_argument(
        "--input-repo-id",
        default="local/elfin5-yellow-merged",
        help="Source dataset repo_id",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/elfin5-yellow-cleaned"),
        help="Destination directory for cleaned dataset (must not already exist)",
    )
    parser.add_argument(
        "--output-repo-id",
        default="local/elfin5-yellow-cleaned",
        help="Destination dataset repo_id",
    )
    parser.add_argument(
        "--min-raw-episode-frames",
        type=int,
        default=150,
        help="Drop source episodes shorter than this many raw frames (default: 150 = 10s)",
    )
    parser.add_argument(
        "--min-clean-episode-frames",
        type=int,
        default=40,
        help="Drop cleaned episodes shorter than this many frames (default: 40)",
    )
    parser.add_argument(
        "--joint-threshold-deg",
        type=float,
        default=0.05,
        help="Minimum max-joint movement (deg) to consider a frame active (default: 0.05)",
    )
    parser.add_argument(
        "--gripper-threshold-mm",
        type=float,
        default=1.0,
        help="Minimum gripper delta (mm) to consider a frame active (default: 1.0)",
    )
    parser.add_argument(
        "--trim-leading-keep",
        type=int,
        default=1,
        help="Idle frames to keep before first movement (default: 1)",
    )
    parser.add_argument(
        "--trim-trailing-keep",
        type=int,
        default=2,
        help="Idle frames to keep after last movement (default: 2)",
    )
    parser.add_argument(
        "--max-mid-idle-run",
        type=int,
        default=1,
        help="Max consecutive idle frames to keep mid-episode (default: 1)",
    )
    parser.add_argument(
        "--gripper-close-dwell-frames",
        type=int,
        default=18,
        help="Idle frames to preserve after gripper-close transitions for physical jaw closing (default: 18 = 1.2s at 15 FPS)",
    )
    parser.add_argument(
        "--min-gripper-close-mm",
        type=float,
        default=10.0,
        help="Drop episodes whose total gripper closing stroke is below this threshold in mm; set 0 to disable (default: 10.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and print cleaning stats without writing a new dataset",
    )
    args = parser.parse_args()

    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input dataset directory does not exist: {input_root}")
    if not args.dry_run and output_root.exists():
        raise SystemExit(f"Output directory already exists; choose a fresh path: {output_root}")

    from lerobot.datasets import (
        LeRobotDataset,
        LeRobotDatasetMetadata,
        aggregate_pipeline_dataset_features,
        create_initial_features,
    )
    from lerobot.processor import make_default_processors
    from lerobot.utils.feature_utils import combine_feature_dicts
    from elfin5_vla_bridge.robot.elfin5_robot import Elfin5Robot

    meta = LeRobotDatasetMetadata(repo_id=args.input_repo_id, root=input_root)
    if meta.fps != 15:
        raise SystemExit(f"Expected 15 FPS dataset, found {meta.fps}")

    # Read parquet table directly for fast episode slicing and idle-frame analysis.
    import pyarrow.parquet as pq

    parquet_files = sorted((input_root / "data").glob("chunk-*/*.parquet"))
    if not parquet_files:
        raise SystemExit(f"No parquet data files found under {input_root / 'data'}")
    tables = [pq.read_table(path) for path in parquet_files]
    ep_col = np.concatenate([t["episode_index"].to_numpy() for t in tables])
    st_col = np.vstack([np.asarray(t["observation.state"].to_pylist(), dtype=np.float32) for t in tables])
    ac_col = np.vstack([np.asarray(t["action"].to_pylist(), dtype=np.float32) for t in tables])
    task_idx_col = np.concatenate([t["task_index"].to_numpy() for t in tables])

    task_map = {int(row["task_index"]): str(task) for task, row in meta.tasks.iterrows()}

    episode_ids = sorted(int(e) for e in np.unique(ep_col))
    plan: list[tuple[int, list[int], str]] = []
    dropped_short: list[tuple[int, int]] = []
    dropped_no_close: list[tuple[int, float]] = []
    raw_idle_count = 0
    clean_idle_count = 0
    raw_total_frames = len(ep_col)
    clean_total_frames = 0
    max_clean_joint_step = 0.0
    raw_initial_still: list[int] = []
    clean_initial_still: list[int] = []

    for ep_id in episode_ids:
        mask = ep_col == ep_id
        states = st_col[mask]
        actions = ac_col[mask]
        t_indices = task_idx_col[mask]
        task_text = task_map[int(t_indices[0])]

        raw_diffs = np.max(np.abs(actions[:, :6] - states[:, :6]), axis=1)
        raw_idle_count += int(np.sum(raw_diffs < 0.01))
        moved_raw = np.flatnonzero(np.max(np.abs(states[:, :6] - states[0, :6]), axis=1) > 1.0)
        raw_initial_still.append(int(moved_raw[0]) if len(moved_raw) else len(states))

        if len(states) < args.min_raw_episode_frames:
            dropped_short.append((ep_id, len(states)))
            continue

        total_close_mm = max(0.0, float(-np.sum(np.minimum(0.0, np.diff(states[:, 6])))))
        if args.min_gripper_close_mm > 0.0 and total_close_mm < args.min_gripper_close_mm:
            dropped_no_close.append((ep_id, round(total_close_mm, 1)))
            continue

        kept = select_kept_indices(
            states,
            actions,
            joint_threshold_deg=args.joint_threshold_deg,
            gripper_threshold_mm=args.gripper_threshold_mm,
            trim_leading_keep=args.trim_leading_keep,
            trim_trailing_keep=args.trim_trailing_keep,
            max_mid_idle_run=args.max_mid_idle_run,
            gripper_close_dwell_frames=args.gripper_close_dwell_frames,
        )
        if len(kept) < args.min_clean_episode_frames:
            dropped_short.append((ep_id, len(states)))
            continue

        kept_states = states[kept]
        kept_actions = np.empty_like(kept_states)
        kept_actions[:-1] = kept_states[1:]
        kept_actions[-1] = actions[kept[-1]]

        clean_diffs = np.max(np.abs(kept_actions[:, :6] - kept_states[:, :6]), axis=1)
        clean_idle_count += int(np.sum(clean_diffs < 0.01))
        max_clean_joint_step = max(max_clean_joint_step, float(np.max(clean_diffs)))
        moved_clean = np.flatnonzero(
            np.max(np.abs(kept_states[:, :6] - kept_states[0, :6]), axis=1) > 1.0
        )
        clean_initial_still.append(
            int(moved_clean[0]) if len(moved_clean) else len(kept_states)
        )
        clean_total_frames += len(kept)
        plan.append((ep_id, kept, task_text))

    print(f"Source: {input_root} ({len(episode_ids)} episodes, {raw_total_frames} frames)")
    print(f"  Raw idle (<0.01 deg):     {raw_idle_count / max(1, raw_total_frames) * 100:.1f}%")
    print(f"  Raw median start pause:   {np.median(raw_initial_still):.0f} frames ({np.median(raw_initial_still)/15:.1f}s)")
    print(f"Dropped short/aborted eps:  {dropped_short}")
    print(f"Dropped no-close eps:       {dropped_no_close}")
    print(f"Cleaned plan:               {len(plan)} episodes, {clean_total_frames} frames")
    print(f"  Clean idle (<0.01 deg):   {clean_idle_count / max(1, clean_total_frames) * 100:.1f}%")
    print(f"  Clean median start pause: {np.median(clean_initial_still):.0f} frames ({np.median(clean_initial_still)/15:.1f}s)")
    print(f"  Max cleaned joint step:   {max_clean_joint_step:.3f} deg/tick")

    if args.dry_run:
        return 0

    if not plan:
        raise SystemExit("No episodes remained after cleaning; adjust thresholds")

    teleop_action_processor, _, robot_observation_processor = make_default_processors()
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=Elfin5Robot.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(
                observation=Elfin5Robot.observation_features
            ),
            use_videos=True,
        ),
    )

    out_ds = LeRobotDataset.create(
        repo_id=args.output_repo_id,
        fps=15,
        root=output_root,
        robot_type="elfin5",
        features=features,
        use_videos=True,
        image_writer_threads=4,
        batch_encoding_size=1,
    )

    try:
        for idx_num, (ep_id, kept, task_text) in enumerate(plan, start=1):
            src_ep = LeRobotDataset(
                repo_id=args.input_repo_id,
                root=input_root,
                episodes=[ep_id],
                return_uint8=True,
            )
            samples = [src_ep[i] for i in kept]
            states_list = [_to_vec7(s["observation.state"]) for s in samples]
            last_action = _to_vec7(samples[-1]["action"])
            for m, sample in enumerate(samples):
                state_vec = states_list[m]
                action_vec = states_list[m + 1] if m + 1 < len(samples) else last_action
                out_ds.add_frame(
                    {
                        "observation.state": state_vec,
                        "action": action_vec,
                        "observation.images.top": _to_rgb_uint8(
                            sample["observation.images.top"]
                        ),
                        "observation.images.wrist": _to_rgb_uint8(
                            sample["observation.images.wrist"]
                        ),
                        "task": task_text,
                    }
                )
            out_ds.save_episode()
            print(
                f"[{idx_num:02d}/{len(plan):02d}] ep {ep_id:02d}: "
                f"{len(src_ep)} -> {len(kept)} frames",
                flush=True,
            )
    finally:
        out_ds.finalize()

    print(
        f"Cleaned dataset finalized: {output_root} "
        f"({len(plan)} episodes, {clean_total_frames} frames at 15 FPS)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
