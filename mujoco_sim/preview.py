#!/usr/bin/env python3
"""Render visual & collision-overlay inspection sheets for the Elfin5 MuJoCo scene."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
from PIL import Image

from mujoco_sim.scene_builder import (
    DEFAULT_HOME_JOINTS_DEG,
    DEFAULT_OPEN_GRIPPER_MM,
    SceneConfig,
    compile_scene,
    make_render_options,
    sample_randomized_config,
    set_robot_state,
)


def render_contact_sheet(
    out_path: Path,
    seed: int = 0,
    domain_rand: bool = False,
    show_collisions: bool = False,
) -> Path:
    """Render a 2x2 contact sheet: top, wrist, collision-overlay top, randomized top."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cfg = sample_randomized_config(rng, domain_rand=True) if domain_rand else SceneConfig()
    model, data = compile_scene(cfg)
    set_robot_state(model, data, DEFAULT_HOME_JOINTS_DEG, DEFAULT_OPEN_GRIPPER_MM)
    mujoco.mj_forward(model, data)

    opt_vis = make_render_options(show_collisions=show_collisions, show_sites=False)
    opt_col = make_render_options(show_collisions=True, show_sites=True)

    with mujoco.Renderer(model, height=480, width=640) as r:
        r.update_scene(data, camera="top", scene_option=opt_vis)
        img_top = r.render().copy()
        r.update_scene(data, camera="wrist", scene_option=opt_vis)
        img_wrist = r.render().copy()
        r.update_scene(data, camera="top", scene_option=opt_col)
        img_top_col = r.render().copy()
        r.update_scene(data, camera="wrist", scene_option=opt_col)
        img_wrist_col = r.render().copy()

    top_row = np.concatenate([img_top, img_wrist], axis=1)
    bot_row = np.concatenate([img_top_col, img_wrist_col], axis=1)
    sheet = np.concatenate([top_row, bot_row], axis=0)
    Image.fromarray(sheet).save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/mujoco_preview.png"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--domain-rand", action="store_true")
    args = parser.parse_args()
    saved = render_contact_sheet(args.out, seed=args.seed, domain_rand=args.domain_rand)
    print(f"Saved MuJoCo preview sheet: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
