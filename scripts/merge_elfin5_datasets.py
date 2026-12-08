#!/usr/bin/env python3
"""Merge same-task local Elfin5 LeRobot datasets into one training dataset.

LeRobot 0.7.0's local training config accepts one dataset root. This helper
uses the native LeRobot aggregation API. It never edits source datasets. If a
source has a trailing episode whose data/video/info counters were saved but
whose buffered ``meta/episodes`` row was not flushed, it repairs that row in a
temporary copy after checking frame indices and camera-video duration.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _web_repo_id(root: Path) -> str:
    if re.fullmatch(r"\d{8}_\d{6}_\d+", root.name):
        return f"local/elfin5-web-{root.name}"
    if (root / "meta" / "info.json").is_file():
        return f"local/{root.name}"
    raise ValueError(f"Cannot derive repo_id from folder name {root.name!r}")


def _numeric_episode_stats(meta: Any, rows: list[dict]) -> dict[str, dict[str, list]]:
    from lerobot.datasets.compute_stats import compute_episode_stats

    numeric_features = {
        key: feature
        for key, feature in meta.features.items()
        if feature.get("dtype") not in ("image", "video", "string", "language")
    }
    episode_data = {
        key: np.asarray([row[key] for row in rows])
        for key in numeric_features
        if key in rows[0]
    }
    computed = compute_episode_stats(episode_data, {key: numeric_features[key] for key in episode_data})
    return {
        feature: {stat: np.asarray(value).tolist() for stat, value in values.items()}
        for feature, values in computed.items()
    }


def _repair_trailing_episode_metadata(root: Path, repo_id: str, expected_meta: int, total: int) -> int:
    """Append missing trailing metadata rows to a temporary source copy only."""
    import av

    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
    existing = meta.episodes
    rows = [] if existing is None else existing.to_list()
    recorded_indices = [int(row["episode_index"]) for row in rows]
    if recorded_indices != list(range(len(recorded_indices))):
        raise ValueError(f"{root}: episode metadata is not a contiguous prefix")
    missing_indices = list(range(len(rows), expected_meta))
    if not missing_indices:
        return 0
    if len(missing_indices) > 3:
        raise ValueError(f"{root}: refusing to infer {len(missing_indices)} missing episode rows")

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    if int(info.get("total_frames", -1)) != total:
        raise ValueError(f"{root}: data row count does not match info.json total_frames")
    if int(info.get("fps", 0)) != 15:
        raise ValueError(f"{root}: recovery only supports 15 FPS datasets")

    episodes_files = list((root / "meta" / "episodes").rglob("*.parquet"))
    data_files = list((root / "data").rglob("*.parquet"))
    if len(episodes_files) != 1 or len(data_files) != 1:
        raise ValueError(f"{root}: recovery expects one episode-metadata and one data parquet file")
    episode_path, data_path = episodes_files[0], data_files[0]
    table = pq.read_table(episode_path)
    data_table = pq.read_table(data_path)
    needed_columns = {"episode_index", "frame_index", "index", "timestamp", "task_index"}
    if not needed_columns.issubset(data_table.column_names):
        raise ValueError(f"{root}: data parquet lacks required index columns")
    data_rows = data_table.to_pylist()
    if len(data_rows) != total:
        raise ValueError(f"{root}: parquet rows ({len(data_rows)}) do not match info.json ({total})")

    task_indices = {
        int(row["task_index"])
        for row in data_rows
    }
    task_by_index = {int(value): str(task) for task, value in meta.tasks["task_index"].items()}
    task_names = {task_by_index[index] for index in task_indices}
    if len(task_names) != 1:
        raise ValueError(f"{root}: trailing-episode recovery requires one consistent task, got {task_names}")

    video_files: dict[str, Path] = {}
    video_frames: dict[str, int] = {}
    video_durations: dict[str, float] = {}
    for key in ("observation.images.top", "observation.images.wrist"):
        paths = list((root / "videos" / key).rglob("*.mp4"))
        if len(paths) != 1:
            raise ValueError(f"{root}: recovery expects one concatenated video for {key}")
        with av.open(str(paths[0])) as container:
            stream = container.streams.video[0]
            video_frames[key] = int(stream.frames)
            video_durations[key] = float(container.duration / av.time_base)
        if video_frames[key] != total:
            raise ValueError(f"{root}: {key} contains {video_frames[key]} frames, expected {total}")
        video_files[key] = paths[0]

    appended = 0
    for episode_index in missing_indices:
        episode_rows = [row for row in data_rows if int(row["episode_index"]) == episode_index]
        if not episode_rows:
            raise ValueError(f"{root}: episode {episode_index} has no stored data rows")
        frame_indices = [int(row["frame_index"]) for row in episode_rows]
        if frame_indices != list(range(len(episode_rows))):
            raise ValueError(f"{root}: episode {episode_index} frame indices are incomplete")
        indices = [int(row["index"]) for row in episode_rows]
        if indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError(f"{root}: episode {episode_index} global indices are discontinuous")

        previous = rows[-1]
        start_index = indices[0]
        if start_index != int(previous["dataset_to_index"]):
            raise ValueError(f"{root}: episode {episode_index} does not continue the prior dataset range")
        length = len(episode_rows)
        row = {name: None for name in table.schema.names}
        row.update(
            {
                "episode_index": episode_index,
                "tasks": [next(iter(task_names))],
                "length": length,
                "data/chunk_index": int(previous["data/chunk_index"]),
                "data/file_index": int(previous["data/file_index"]),
                "dataset_from_index": start_index,
                "dataset_to_index": start_index + length,
                "meta/episodes/chunk_index": int(previous["meta/episodes/chunk_index"]),
                "meta/episodes/file_index": int(previous["meta/episodes/file_index"]),
            }
        )
        for key in video_files:
            prefix = f"videos/{key}"
            from_ts = float(previous[f"{prefix}/to_timestamp"])
            to_ts = from_ts + length / 15.0
            row[f"{prefix}/chunk_index"] = int(previous[f"{prefix}/chunk_index"])
            row[f"{prefix}/file_index"] = int(previous[f"{prefix}/file_index"])
            row[f"{prefix}/from_timestamp"] = from_ts
            row[f"{prefix}/to_timestamp"] = to_ts
            # Do not silently attach an incorrect image segment to an episode.
            if to_ts > video_durations[key] + 1 / 15:
                raise ValueError(f"{root}: inferred {key} segment exceeds its video duration")

        row_stats = _numeric_episode_stats(meta, episode_rows)
        for feature, stats in row_stats.items():
            for name, value in stats.items():
                column = f"stats/{feature}/{name}"
                if column in row:
                    row[column] = value
        appended_table = pa.Table.from_pylist([row], schema=table.schema)
        table = pa.concat_tables([table, appended_table])
        rows.append(row)
        appended += 1

    pq.write_table(table, episode_path, compression="snappy")
    # Reload to ensure the repaired copy is accepted by the installed reader.
    recovered = LeRobotDataset(repo_id=repo_id, root=root)
    if recovered.num_episodes != expected_meta or len(recovered) != total:
        raise ValueError(f"{root}: repaired metadata did not load at expected counts")
    _ = recovered[total - 1]["observation.images.top"]
    return appended


def _prepare_source(root: Path, temp_root: Path) -> tuple[str, Path, int]:
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    root = root.expanduser().resolve()
    repo_id = _web_repo_id(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    metadata = LeRobotDatasetMetadata(repo_id, root=root)
    num_meta = 0 if metadata.episodes is None else len(metadata.episodes)
    total_episodes = int(info["total_episodes"])
    if num_meta == total_episodes:
        dataset = LeRobotDataset(repo_id, root=root)
        if dataset.num_episodes != total_episodes or len(dataset) != int(info["total_frames"]):
            raise ValueError(f"{root}: dataset reader counts differ from metadata")
        return repo_id, root, 0
    if num_meta > total_episodes or total_episodes - num_meta > 3:
        raise ValueError(f"{root}: episode metadata mismatch is not a small trailing omission")

    repaired_root = temp_root / root.name
    shutil.copytree(root, repaired_root)
    recovered = _repair_trailing_episode_metadata(
        repaired_root, repo_id, total_episodes, int(info["total_frames"])
    )
    return repo_id, repaired_root, recovered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_roots",
        nargs="*",
        type=Path,
        help="Local web-recorder dataset folders; defaults to data/web-recordings/*",
    )
    parser.add_argument("--output-root", type=Path, default=Path("data/elfin5-yellow-merged"))
    parser.add_argument("--repo-id", default="local/elfin5-yellow-merged")
    args = parser.parse_args()
    roots = args.source_roots or sorted(Path("data/web-recordings").glob("*"))
    roots = [root.resolve() for root in roots if root.is_dir()]
    if len(roots) < 2:
        parser.error("Provide at least two source dataset roots")
    output_root = args.output_root.expanduser().resolve()
    if output_root.exists():
        parser.error(f"Output root already exists; choose a fresh path: {output_root}")

    try:
        from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, aggregate_datasets
        from lerobot.datasets.aggregate import validate_all_metadata

        repo_ids: list[str] = []
        prepared_roots: list[Path] = []
        recovered_total = 0
        tasks: set[str] = set()
        with TemporaryDirectory(prefix="elfin5-merge-repair-") as temp_dir:
            temp_root = Path(temp_dir)
            for root in roots:
                repo_id, prepared_root, recovered = _prepare_source(root, temp_root)
                repo_ids.append(repo_id)
                prepared_roots.append(prepared_root)
                recovered_total += recovered
                meta = LeRobotDatasetMetadata(repo_id, root=prepared_root)
                tasks.update(str(task) for task in meta.tasks.index)
            if len(tasks) != 1:
                raise ValueError(f"Expected a single same-task dataset set, found task labels: {sorted(tasks)}")
            validate_all_metadata(
                [
                    LeRobotDatasetMetadata(repo, root=root)
                    for repo, root in zip(repo_ids, prepared_roots, strict=True)
                ]
            )
            output_root.parent.mkdir(parents=True, exist_ok=True)
            aggregate_datasets(
                repo_ids=repo_ids,
                roots=prepared_roots,
                aggr_repo_id=args.repo_id,
                aggr_root=output_root,
            )
        merged = LeRobotDatasetMetadata(args.repo_id, root=output_root)
        merged_reader = LeRobotDataset(args.repo_id, root=output_root)
        if merged_reader.num_episodes != merged.total_episodes or len(merged_reader) != merged.total_frames:
            raise ValueError("Merged dataset reader counts do not match the finalized metadata")
        print(
            f"Merged {len(roots)} source datasets ({merged.total_episodes} episodes, "
            f"{merged.total_frames} frames at {merged.fps} FPS) to {output_root}"
        )
        if recovered_total:
            print(
                f"Recovered {recovered_total} trailing episode metadata row(s) in temporary copies only; "
                "source folders were not modified. Per-episode image-stat columns for recovered rows "
                "are unavailable; dataset-level stats remain the saved full-dataset stats."
            )
        return 0
    except Exception as exc:
        print(f"Dataset merge failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
