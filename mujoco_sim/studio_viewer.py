#!/usr/bin/env python3
"""Launch the Elfin5 MuJoCo scene in MuJoCo Studio WebViewer (Filament PBR + Dear ImGui).

Note: Browsers require a secure context (`http://localhost:<port>` or HTTPS) for
WebViewer's SharedArrayBuffer. From a remote machine, forward the port via SSH:
    ssh -L 8091:localhost:8091 <user>@<host>
and open http://localhost:8091 in your browser.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
from mujoco.studio import app as studio_app
from mujoco.studio import launch_web, viewer_protocol

from mujoco_sim.scene_builder import (
    DEFAULT_HOME_JOINTS_DEG,
    DEFAULT_OPEN_GRIPPER_MM,
    SceneConfig,
    compile_scene,
    set_robot_state,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8091, help="Studio WebViewer HTTP port")
    args = parser.parse_args()

    model, data = compile_scene(SceneConfig())
    set_robot_state(model, data, DEFAULT_HOME_JOINTS_DEG, DEFAULT_OPEN_GRIPPER_MM)
    mujoco.mj_forward(model, data)

    config = viewer_protocol.ViewerConfig(
        title="Elfin5 + Robotiq 2F-140 (MuJoCo Studio)",
        http_port=args.port,
        open_browser=False,
    )
    print(f"Starting MuJoCo Studio WebViewer on http://localhost:{args.port}/", flush=True)
    launch_web.run(
        config,
        model=model,
        data=data,
        plugins=[studio_app.App(), *studio_app.SIM_PLUGINS],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
