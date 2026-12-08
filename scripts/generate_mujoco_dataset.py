#!/usr/bin/env python3
"""Generate a verified synthetic Elfin5 LeRobot v3.0 dataset from MuJoCo.

Outputs the exact 15 Hz, 7-DoF ([j1..j6 deg, gripper_pos_mm]), dual-camera
(640x480 RGB top + wrist) schema used by ``data/elfin5-yellow-merged`` so that
generated datasets pass ``scripts/inspect_elfin5_dataset.py``, merge cleanly
with real recordings via ``scripts/merge_elfin5_datasets.py``, and train
directly with ``scripts/train_smolvla.sh``.

Example:
    MUJOCO_GL=egl PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
      --with mujoco --with scipy \
      python scripts/generate_mujoco_dataset.py \
      --episodes 50 \
      --root ./data/elfin5-mujoco-synth \
      --repo-id local/elfin5-mujoco-synth
"""

from __future__ import annotations

import os

# Configure headless GPU OpenGL before importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is importable even when invoked without PYTHONPATH="$PWD"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.datasets import LeRobotDataset

from mujoco_sim.expert_policy import TASK_TEXT, run_synthetic_episode
from mujoco_sim.scene_builder import CONTROL_HZ


ELFIN5_FEATURES = {
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper_pos_mm"],
    },
    "observation.images.top": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20, help="Number of verified episodes to generate")
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "data" / "elfin5-mujoco-synth",
        help="Output LeRobot dataset directory",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/elfin5-mujoco-synth",
        help="LeRobot repo_id for the synthetic dataset",
    )
    parser.add_argument("--task", type=str, default=TASK_TEXT, help="Language task instruction")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed")
    parser.add_argument(
        "--no-domain-rand",
        action="store_true",
        help="Disable visual, lighting, camera, and object-scale domain randomization",
    )
    parser.add_argument(
        "--gripper-obs-mode",
        choices=("commanded", "measured"),
        default="commanded",
        help="Gripper state source: 'commanded' matches real Elfin5 bridge; 'measured' uses true MuJoCo finger gap",
    )
    parser.add_argument(
        "--max-attempts-per-episode",
        type=int,
        default=5,
        help="Max simulation retries per episode before aborting",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing output directory before generating",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_root = args.root.expanduser().resolve()
    if out_root.exists():
        if not args.overwrite:
            print(
                f"Output directory already exists: {out_root}\n"
                "Pass --overwrite or choose a fresh --root.",
                file=sys.stderr,
            )
            return 2
        shutil.rmtree(out_root)

    domain_rand = not args.no_domain_rand
    rng = np.random.default_rng(args.seed)

    print(f"Creating LeRobot v3.0 dataset: {args.repo_id} -> {out_root}")
    print(
        f"Config: episodes={args.episodes}, fps={int(CONTROL_HZ)}, "
        f"domain_rand={domain_rand}, gripper_obs_mode={args.gripper_obs_mode}, seed={args.seed}"
    )

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(CONTROL_HZ),
        features=ELFIN5_FEATURES,
        root=out_root,
        robot_type="elfin5",
        use_videos=True,
        video_backend="pyav",
        image_writer_threads=4,
    )

    t_start = time.monotonic()
    total_frames = 0
    total_attempts = 0
    episode_reports: list[dict] = []

    try:
        for ep_idx in range(args.episodes):
            ep_res = None
            for attempt in range(1, args.max_attempts_per_episode + 1):
                total_attempts += 1
                cand = run_synthetic_episode(
                    rng=rng,
                    domain_rand=domain_rand,
                    render=True,
                    gripper_obs_mode=args.gripper_obs_mode,
                )
                if cand.success:
                    ep_res = cand
                    break
                print(
                    f"  [ep {ep_idx + 1}/{args.episodes} attempt {attempt}] "
                    f"rejected: {cand.reason}",
                    file=sys.stderr,
                )

            if ep_res is None:
                raise RuntimeError(
                    f"Failed to generate verified episode {ep_idx} after "
                    f"{args.max_attempts_per_episode} attempts"
                )

            n_frames = len(ep_res.states)
            for i in range(n_frames):
                dataset.add_frame(
                    {
                        "observation.state": ep_res.states[i],
                        "action": ep_res.actions[i],
                        "observation.images.top": ep_res.top_frames[i],
                        "observation.images.wrist": ep_res.wrist_frames[i],
                        "task": args.task,
                    }
                )
            dataset.save_episode()
            total_frames += n_frames
            episode_reports.append({"episode_index": ep_idx, **ep_res.metrics})
            elapsed = time.monotonic() - t_start
            print(
                f"  Saved episode {ep_idx + 1:3d}/{args.episodes} | "
                f"frames={n_frames:3d} ({ep_res.metrics['duration_sec']:4.1f}s) | "
                f"lift={ep_res.metrics['duck_lift_m']*100:4.1f}cm | "
                f"elapsed={elapsed:5.1f}s"
            )
    finally:
        dataset.finalize()

    summary = {
        "repo_id": args.repo_id,
        "root": str(out_root),
        "task": args.task,
        "episodes": args.episodes,
        "total_frames": total_frames,
        "total_attempts": total_attempts,
        "success_rate": round(args.episodes / max(1, total_attempts), 4),
        "domain_rand": domain_rand,
        "gripper_obs_mode": args.gripper_obs_mode,
        "seed": args.seed,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
    }
    (out_root / "meta" / "mujoco_gen_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nGeneration complete:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
