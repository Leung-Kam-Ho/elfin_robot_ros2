#!/usr/bin/env python3
"""Validate the local 15 Hz Elfin5 LeRobot dataset schema and statistics."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


EXPECTED_COMPONENTS = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm"]
EXPECTED_IMAGES = ("observation.images.top", "observation.images.wrist")


def infer_repo_id(root: Path) -> str:
    stamp = root.name
    if re.fullmatch(r"\d{8}_\d{6}_\d+", stamp):
        return f"local/elfin5-web-{stamp}"
    if root.name == "elfin5-yellow-merged":
        return "local/elfin5-yellow-merged"
    if root.name == "elfin5-yellow-cleaned":
        return "local/elfin5-yellow-cleaned"
    if root.name == "elfin5-pilot":
        return "local/elfin5-pilot"
    raise ValueError(
        f"Cannot infer repo_id from {root}; pass --repo-id explicitly "
        "(web recorder IDs are local/elfin5-web-<folder timestamp>)."
    )


def inspect_dataset(root: Path, repo_id: str | None = None) -> dict:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    info_path = root / "meta" / "info.json"
    stats_path = root / "meta" / "stats.json"
    if not info_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError("Expected finalized meta/info.json and meta/stats.json")

    info = json.loads(info_path.read_text())
    stats = json.loads(stats_path.read_text())
    if info.get("fps") != 15:
        raise ValueError(f"Dataset FPS must be 15, found {info.get('fps')!r}")
    if info.get("total_episodes", 0) < 1 or info.get("total_frames", 0) < 1:
        raise ValueError("Dataset metadata reports no saved episodes or frames")

    features = info.get("features", {})
    for key in ("action", "observation.state"):
        feature = features.get(key)
        if not feature:
            raise ValueError(f"Missing feature {key!r}")
        if feature.get("dtype") != "float32" or feature.get("shape") != [7]:
            raise ValueError(f"{key} must be an unnormalized float32 vector of shape [7]: {feature}")
        if feature.get("names") != EXPECTED_COMPONENTS:
            raise ValueError(f"Unexpected {key} component order: {feature.get('names')}")

        feature_stats = stats.get(key)
        if not feature_stats:
            raise ValueError(f"Missing statistics for {key!r}")
        for stat_name in ("min", "max", "mean", "std"):
            values = np.asarray(feature_stats.get(stat_name), dtype=np.float64)
            if values.size != 7 or not np.isfinite(values).all():
                raise ValueError(f"{key}.{stat_name} must contain seven finite values")

    for key in EXPECTED_IMAGES:
        feature = features.get(key)
        if not feature:
            raise ValueError(f"Missing camera feature {key!r}")
        if feature.get("shape") != [480, 640, 3]:
            raise ValueError(f"{key} must be 640x480 RGB, found {feature.get('shape')}")
        fps = feature.get("info", {}).get("video.fps", info["fps"])
        if fps != 15:
            raise ValueError(f"{key} video metadata must be 15 FPS, found {fps!r}")
        video_path = info.get("video_path")
        if video_path:
            matches = list((root / "videos" / key).rglob("*.mp4"))
            if not matches:
                raise FileNotFoundError(f"No encoded video files found for {key}")

    episode_files = list((root / "meta" / "episodes").rglob("*.parquet"))
    if not episode_files:
        raise FileNotFoundError(
            "No finalized episode metadata parquet found. Click Finish dataset in the web UI."
        )

    # Have LeRobot itself load its metadata too; this catches version/schema errors
    # that a JSON-only check would miss.
    from lerobot.datasets import LeRobotDatasetMetadata

    dataset_meta = LeRobotDatasetMetadata(repo_id or infer_repo_id(root), root=root)
    if dataset_meta.total_episodes != info["total_episodes"]:
        raise ValueError("LeRobot episode metadata count disagrees with meta/info.json")

    return {
        "root": str(root),
        "repo_id": repo_id or infer_repo_id(root),
        "fps": info["fps"],
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "features": {
            "observation.state": features["observation.state"],
            "action": features["action"],
            **{key: features[key] for key in EXPECTED_IMAGES},
        },
        "vector_stats": {
            key: {
                stat_name: np.asarray(stats[key][stat_name]).tolist()
                for stat_name in ("min", "max", "mean", "std")
            }
            for key in ("observation.state", "action")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Finalized local LeRobot dataset root")
    parser.add_argument("--repo-id", help="Dataset repo_id; inferred for web-recorder folders")
    args = parser.parse_args()
    try:
        report = inspect_dataset(args.dataset_root, args.repo_id)
    except Exception as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
