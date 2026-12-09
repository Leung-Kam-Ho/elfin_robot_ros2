# Elfin5 Robot ROS 2 & VLA Workspace

<p align="center">
  <img src="docs/images/elfin.png" alt="Elfin Robot" />
</p>

ROS 2 Foxy (Docker), HansRobot TCP control, Gazebo pre-flight simulation, MuJoCo physics simulation & synthetic data generation, and LeRobot / SmolVLA data collection, training, and rollout workspace for the **Elfin5** 6-DoF robotic arm with a **Robotiq 2F-140** gripper and dual UVC RGB cameras (`top` + `wrist`).

> [!IMPORTANT]
> **Single-controller rule & safety**: Never run the Docker MoveIt/TCP adapter, the VLA Web UI (`elfin5_vla_bridge`), `scripts/teleop_keyboard.py`, and `lerobot-record` concurrently against the same robot controller. Always keep the physical E-stop within reach when enabling hardware motion or gripper commands; software stop is **not** a safety-rated protective function.

---

## Index

- [1. Architecture & Ports Overview](#1-architecture--ports-overview)
- [2. Prerequisites & Installation](#2-prerequisites--installation)
  - [2.1 Python Environments (`uv`)](#21-python-environments-uv)
  - [2.2 USB Cameras & Permissions](#22-usb-cameras--permissions)
  - [2.3 Environment Configuration (`.env`)](#23-environment-configuration-env)
- [3. Docker Stack (Hardware MoveIt, RViz, TUI & Joint-State API)](#3-docker-stack-hardware-moveit-rviz-tui--joint-state-api)
  - [3.1 Build & Start the Hardware Container](#31-build--start-the-hardware-container)
  - [3.2 Host CLI (`elfin`) & Joint-State HTTP API](#32-host-cli-elfin--joint-state-http-api)
  - [3.3 Enabling Motion, Arm Speed & Robotiq Gripper](#33-enabling-motion-arm-speed--robotiq-gripper)
  - [3.4 Terminal UI (`elfin5_robot_tui`)](#34-terminal-ui-elfin5_robot_tui)
  - [3.5 Direct ROS 2 CLI Control (Actions, Topics & Services)](#35-direct-ros-2-cli-control-actions-topics--services)
- [4. Gazebo & MuJoCo Simulation (Off-Site Testing & Synthetic Data)](#4-gazebo--mujoco-simulation-off-site-testing--synthetic-data)
  - [4.1 Start & Verify Gazebo Sim](#41-start--verify-gazebo-sim)
  - [4.2 Mode 1 — Replay Recorded Episodes in Gazebo](#42-mode-1--replay-recorded-episodes-in-gazebo)
  - [4.3 Mode 2 — Hybrid Eval & Web UI (Real Recorded Video + Gazebo Arm)](#43-mode-2--hybrid-eval--web-ui-real-recorded-video--gazebo-arm)
  - [4.4 Mode 3 — Closed-Loop Gazebo Cameras + Web UI](#44-mode-3--closed-loop-gazebo-cameras--web-ui)
  - [4.5 Direct ROS 2 Topic Control (Gazebo Sim)](#45-direct-ros-2-topic-control-gazebo-sim)
  - [4.6 MuJoCo Simulation (Synthetic Data Generation & Live Web Viewer)](#46-mujoco-simulation-synthetic-data-generation--live-web-viewer)
- [5. Robot Control: VLA Web UI & Keyboard Teleop (15 Hz Direct TCP)](#5-robot-control-vla-web-ui--keyboard-teleop-15-hz-direct-tcp)
  - [5.1 Web UI Modes (`ServoJ`, `ServoP`, Gripper-Only)](#51-web-ui-modes-servoj-servop-gripper-only)
  - [5.2 Action, Unit & Safety Contract](#52-action-unit--safety-contract)
  - [5.3 Terminal Keyboard Teleop & 15 Hz Health Check](#53-terminal-keyboard-teleop--15-hz-health-check)
- [6. Data Recording, Merging & Replay](#6-data-recording-merging--replay)
  - [6.1 Option A — Web UI Passive Recording (Teach Pendant + Web Gripper)](#61-option-a--web-ui-passive-recording-teach-pendant--web-gripper)
  - [6.2 Option B — `lerobot-record` + Keyboard Teleop](#62-option-b--lerobot-record--keyboard-teleop)
  - [6.3 Merge, Clean (Compress Idle Frames) & Inspect Datasets](#63-merge-clean-compress-idle-frames--inspect-datasets)
  - [6.4 Replay a Recorded Episode](#64-replay-a-recorded-episode)
- [7. SmolVLA Training](#7-smolvla-training)
  - [7.1 CUDA Training (`smoke` & `full`)](#71-cuda-training-smoke--full)
  - [7.2 Apple Silicon (`MPS`) Training](#72-apple-silicon-mps-training)
  - [7.3 Transfer Initialization from LIBERO](#73-transfer-initialization-from-libero)
  - [7.4 Multi-Task Training & Sorting SOP](#74-multi-task-training--sorting-sop)
- [8. SmolVLA Testing & Rollout](#8-smolvla-testing--rollout)
  - [8.1 Offline & Gazebo Simulation Evaluation](#81-offline--gazebo-simulation-evaluation)
  - [8.2 Web UI Dry-Run & Live Physical Rollout](#82-web-ui-dry-run--live-physical-rollout)
- [9. Configuration Reference (`.env` & Ports)](#9-configuration-reference-env--ports)
- [10. Running Tests & Development](#10-running-tests--development)
- [11. Troubleshooting](#11-troubleshooting)
- [12. Future Plan / Roadmap](#12-future-plan--roadmap)
- [13. Additional Docs & Legacy Reference](#13-additional-docs--legacy-reference)

---

## 1. Architecture & Ports Overview

This repository separates **ROS 2 Foxy (Docker)** from **Host Python / LeRobot / SmolVLA (`uv`)**:

| Component | Runs Where | Default Endpoint / Port | Purpose |
| --- | --- | --- | --- |
| `elfin5` (`compose.yaml`) | Docker (ROS 2 Foxy) | noVNC `http://localhost:6080/` | MoveIt, RViz, `elfin_tcp_driver`, and TUI for hardware |
| `elfin_web_api` | Docker (`elfin5`) | `http://localhost:5001/` | Read-only Flask `/api/joint-state` & `/healthz` bridge |
| `elfin5-sim` (`compose.sim.yaml`) | Docker (ROS 2 Foxy) | noVNC `:6080`, TCP `:10004`, HTTP `:6082` | Off-site Gazebo Classic Elfin5 + gripper + dual cameras + HansRobot TCP shim |
| `mujoco_sim/web_viewer.py` | Host (`uv` + MuJoCo) | `http://0.0.0.0:8090/` | Live network-accessible MuJoCo 3D orbit + `top`/`wrist` viewer for synthetic pick-and-place |
| `mujoco_sim/studio_viewer.py` | Host (`uv` + MuJoCo) | `http://localhost:8091/` | Full MuJoCo Studio WebViewer (Filament PBR + Dear ImGui; use SSH tunnel remotely) |
| `elfin5_vla_bridge` Web UI | Host (`uv`) | `http://127.0.0.1:8080/` | 15 Hz ServoJ/ServoP control, camera previews, passive LeRobot recording, and SmolVLA rollout |
| `scripts/dataset_camera_server.py` | Host (`uv`) | `http://127.0.0.1:6083/` | Streams recorded LeRobot episode frames as MJPEG for hybrid Gazebo testing |
| `elfin_dev_tools` (`elfin` CLI) | Host (`uv`) | Talks to `:5001` | Read joint state and health status without ROS installed on host |

---

## 2. Prerequisites & Installation

- **Docker** with **Docker Compose** (for MoveIt/RViz or Gazebo simulation)
- **[uv](https://docs.astral.sh/uv/)** on the host
- **Physical robot (optional)**: Elfin5 control box reachable over TCP (default `192.168.1.63:10003`) and two UVC USB cameras
- **GPU (recommended for SmolVLA)**: NVIDIA CUDA GPU (or Apple Silicon MPS for best-effort training/inference)

### 2.1 Python Environments (`uv`)

This repo uses two isolated `uv` environments:

1. **Root environment** (host `elfin` CLI, FastAPI web test UI without LeRobot, unit tests):
   ```sh
   uv sync
   ```
2. **LeRobot / SmolVLA environment** (Python 3.12+ with PyTorch, LeRobot, SmolVLA, dataset recording/merging/replay, and Web UI policy rollout):
   ```sh
   uv sync --project lerobot_robot_elfin5 --python 3.12
   ```

> **Note:** ROS 2 packages (`elfin_tcp_driver`, `elfin5_ros2_gazebo`, `elfin5_ros2_moveit2`, etc.) are built with `colcon` inside Docker, not `uv`.

### 2.2 USB Cameras & Permissions

On the lab Linux host, `/dev/video0` and `/dev/video2` are image-capture nodes (`/dev/video1` and `/dev/video3` are metadata nodes and must not be used):

| Logical Camera | Default Capture Node | Example `by-path` Alias |
| --- | --- | --- |
| `wrist` (`camera2`) | `/dev/video0` | `/dev/v4l/by-path/platform-NVDA8000:02-usb-0:1:1.0-video-index0` |
| `top` / scene (`camera1`) | `/dev/video2` | `/dev/v4l/by-path/platform-NVDA8000:00-usb-0:1.2:1.0-video-index0` |

Verify access on the host:

```sh
id -nG                                          # should include 'video'
ls -l /dev/video*
test -r /dev/video0 -a -w /dev/video0 && echo video0-ok
test -r /dev/video2 -a -w /dev/video2 && echo video2-ok
```

If permission is denied, add your user to `video` and log out/back in:

```sh
sudo usermod -aG video "$USER"
```

Because both UVC cameras report generic names and Linux can renumber `/dev/video*` after replugging, confirm their roles in the Web UI preview and override `ELFIN_CAMERA_WRIST_DEVICE` / `ELFIN_CAMERA_TOP_DEVICE` if swapped.

### 2.3 Environment Configuration (`.env`)

Copy the template once at the repository root:

```sh
cp .env.example .env
```

`Elfin5Robot.from_env()` loads `.env` automatically; exported shell variables override `.env`. For initial read-only testing against hardware, set the motion and gripper gates to `false` until the workcell and E-stop are verified:

```dotenv
ELFIN_TCP_ROBOT_IP=192.168.1.63
ELFIN_TCP_ROBOT_PORT=10003
ELFIN_TCP_AUTOSTART=true
ELFIN_TCP_ALLOW_MOTION=false
ELFIN_TCP_ALLOW_GRIPPER=false
ELFIN_JOINT_API_AUTOSTART=true
ELFIN_JOINT_API_PORT=5001
ELFIN_JOINT_STATE_MAX_AGE=2.0
ELFIN_SERVO_ALLOW_MOTION=false
ELFIN_SERVO_ALLOW_GRIPPER=false
ELFIN_SERVO_HZ=15
ELFIN_SERVO_MAX_STEP_DEG=1.0
ELFIN_SERVO_WATCHDOG_SEC=0.1
```

---

## 3. Docker Stack (Hardware MoveIt, RViz, TUI & Joint-State API)

Use this stack when operating the physical robot through **MoveIt / RViz / TUI** or reading joint state via HTTP. Stop this container (or disable `ELFIN_TCP_AUTOSTART`) before running the direct-TCP VLA Web UI (`elfin5_vla_bridge`) against the physical controller.

### 3.1 Build & Start the Hardware Container

```sh
docker compose build
docker compose up -d
```

Open the browser desktop at **<http://localhost:6080/>** (default VNC password: `ubuntu`, configurable via `VNC_PASSWORD`). When `ELFIN_TCP_AUTOSTART=true`, MoveIt, RViz, and the robot TUI start automatically inside the desktop.

> **Important:** The TCP adapter never powers on servos. Enable servos from the teach pendant following your site safety procedure.

### 3.2 Host CLI (`elfin`) & Joint-State HTTP API

Read live joint angles from the host without ROS installed:

```sh
uv run elfin joint-state
uv run elfin joint-state --watch --interval 0.2
uv run elfin joint-state --json
uv run elfin health || echo "robot state is not ready"
```

Or query the Flask API directly:

```sh
curl -s http://localhost:5001/api/joint-state | python3 -m json.tool
curl -s http://localhost:5001/healthz
```

The API returns HTTP `503` until the first `/joint_states` message arrives or when the newest sample is older than `ELFIN_JOINT_STATE_MAX_AGE` seconds (default `2.0`). To query a remote host, set `ELFIN_API_URL=http://<host>:5001`.

### 3.3 Enabling Motion, Arm Speed & Robotiq Gripper

After clearing the workcell and verifying the physical E-stop, enable the gates in `.env` and recreate the container:

```dotenv
ELFIN_TCP_ALLOW_MOTION=true
ELFIN_TCP_ALLOW_GRIPPER=true
```

```sh
docker compose up -d --force-recreate
```

Inside a Docker desktop terminal, you can also call the ROS 2 services directly:

```sh
# Set controller speed override (1–100%, arm must be idle)
ros2 service call /elfin_arm/set_speed elfin_robot_msgs/srv/SetFloat64 "{data: 25.0}"

# Move Robotiq 2F-140 gripper: position 0–140 mm, speed 30–250 mm/s, force 10–125
ros2 service call /elfin_gripper/move elfin_robot_msgs/srv/SetRobotiq \
  "{position: 70.0, speed: 100.0, force: 25.0}"

# Reset Robotiq gripper
ros2 service call /elfin_gripper/reset std_srvs/srv/Trigger "{}"
```

To launch MoveIt/TCP manually instead of autostarting, set `ELFIN_TCP_AUTOSTART=false`, recreate, and run inside the desktop terminal:

```sh
ros2 launch elfin_tcp_driver elfin5_tcp_moveit.launch.py \
  robot_ip:=192.168.1.63 robot_port:=10003
```

### 3.4 Terminal UI (`elfin5_robot_tui`)

Start manually inside a Docker desktop terminal if not autostarted:

```sh
ros2 run elfin_tcp_driver elfin5_robot_tui --ros-args \
  -p enable_arm_commands:=true -p enable_gripper_commands:=true
```

| Key | Action |
| --- | --- |
| `j` | Enter 6 joint targets (degrees) and submit to MoveIt |
| `v` | Set robot speed override (`1–100%`) and MoveIt scaling |
| `g` | Move gripper: `position_mm [speed] [force]` (e.g. `70 100 25`) |
| `t` | Toggle gripper between `0 mm` and `140 mm` |
| `r` | Reset gripper |
| `s` | Cancel active arm goal |
| `q` | Quit TUI |

### 3.5 Direct ROS 2 CLI Control (Actions, Topics & Services)

In the hardware Docker stack, `elfin_tcp_adapter` exposes arm motion as a ROS 2 **Action** (not a topic), joint feedback as a **Topic**, and speed/gripper commands as **Services**:

| Interface | Kind | Type | Notes |
| --- | --- | --- | --- |
| `/joint_states` | Topic (pub) | `sensor_msgs/msg/JointState` | Live joint angles in **radians** (`elfin_joint1`..`elfin_joint6`) |
| `/elfin_arm_controller/follow_joint_trajectory` | Action | `control_msgs/action/FollowJointTrajectory` | Moves arm via `MoveJ`/`MoveBJ`; requires `ELFIN_TCP_ALLOW_MOTION=true` |
| `/elfin_arm/set_speed` | Service | `elfin_robot_msgs/srv/SetFloat64` | Speed override `1–100%` (see Section 3.3) |
| `/elfin_gripper/move` | Service | `elfin_robot_msgs/srv/SetRobotiq` | Robotiq position `0–140 mm` (see Section 3.3) |
| `/elfin_gripper/reset` | Service | `std_srvs/srv/Trigger` | Reset Robotiq gripper (see Section 3.3) |

Open a shell inside the running hardware container (or use a terminal inside the noVNC desktop):

```sh
docker compose exec elfin5 bash
source /opt/ros/foxy/setup.bash
source /app/install/setup.bash
```

**Read current joint positions (radians):**

```sh
ros2 topic echo /joint_states --once
```

**Move the arm via the `FollowJointTrajectory` action** *(verify the target pose is collision-free and servos are enabled on the teach pendant; positions are in **radians** and all six joint names are required)*:

```sh
ros2 action send_goal --feedback \
  /elfin_arm_controller/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  "{
    trajectory: {
      joint_names: ['elfin_joint1', 'elfin_joint2', 'elfin_joint3', 'elfin_joint4', 'elfin_joint5', 'elfin_joint6'],
      points: [
        {
          positions: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
          time_from_start: {sec: 2, nanosec: 0}
        }
      ]
    }
  }"
```

> **Note:** Topics documented in [docs/API_description_english.md](docs/API_description_english.md) (such as `/joint_goal`, `/cart_goal`, and `/elfin_arm_controller/joint_trajectory`) belong to the legacy EtherCAT / `elfin_basic_api` stack, not `elfin_tcp_adapter`. For direct topic-based arm control in simulation, see [Section 4.5](#45-direct-ros-2-topic-control-gazebo-sim).

---

## 4. Gazebo & MuJoCo Simulation (Off-Site Testing & Synthetic Data)

This repo includes **two complementary simulators** depending on your goal:

| Simulator | Best Used For | Physics / Grasping | Speed & Rendering |
| --- | --- | --- | --- |
| **Gazebo Classic** (`compose.sim.yaml`) | Pre-hardware **integration & safety testing** (`ElfinTcpTransport`, `SafetyController`, Web UI, replay, hybrid SmolVLA eval) | Visual-only table/duck/fingers (kinematic proxy; no physical grasping) | ~1× real-time inside ROS 2 Docker |
| **MuJoCo** (`mujoco_sim/`) | **Synthetic training data generation** (LeRobot v3.0), domain randomization, and sim+real co-training | Full dynamic `<freejoint/>` yellow duck + high-friction Robotiq 2F-140 grasping (`condim=4`) | ~40× real-time physics, GPU EGL `640×480` rendering (~6 s/ep with AV1 encoding) |

Use the isolated Gazebo simulation when you do not have access to the physical Elfin5. It reuses the existing `elfin5-ros2:foxy` image (no rebuild required), does not mount `/dev/video*`, and exposes Gazebo over the **exact same HansRobot TCP + MJPEG interfaces** as hardware so your unmodified `Elfin5Robot`, `SafetyController`, `SmolVLAPolicyRuntime`, Web UI, and replay scripts run untouched.

<p align="center">
  <img src="docs/images/gazebo_sim_gui.png" alt="Elfin5 Gazebo Simulation GUI" width="90%" />
</p>

| Virtual `top` Camera (`640×480 @ 15 Hz`) | Virtual `wrist` Camera (`640×480 @ 15 Hz`) |
| :---: | :---: |
| ![Gazebo Top Camera](docs/images/gazebo_sim_top.jpg) | ![Gazebo Wrist Camera](docs/images/gazebo_sim_wrist.jpg) |

See [docs/gazebo_vla_sim.md](docs/gazebo_vla_sim.md) for full details.

### 4.1 Start & Verify Gazebo Sim

1. Start the simulation container (stop `compose.yaml` first if it is using port `6080`, or override `SIM_NOVNC_PORT`):
   ```sh
   docker compose -f compose.sim.yaml up -d
   ```
   *(Set `SIM_GAZEBO_GUI=false` before starting if you want headless mode.)*

2. Check readiness (controllers subscribed, joint state fresh, both cameras streaming):
   ```sh
   curl -s http://127.0.0.1:6082/status | python3 -m json.tool
   ```

3. Open Gazebo GUI in your browser at **<http://localhost:6080/>** (password: `ubuntu`).
   - Sim TCP server: `127.0.0.1:10004`
   - Sim cameras & reset API: `http://127.0.0.1:6082/` (`/top.mjpg`, `/wrist.mjpg`, `/top.jpg`, `/wrist.jpg`, `POST /sim/reset`)

4. Stop the simulation when finished:
   ```sh
   docker compose -f compose.sim.yaml down
   ```

### 4.2 Mode 1 — Replay Recorded Episodes in Gazebo

Verify joint kinematics, 15 Hz pacing, overruns, safety clamping, and gripper open/close timing on any recorded episode:

```sh
set -a && source .env.sim.example && set +a
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/replay_episode.py \
  --repo-id local/elfin5-yellow-merged \
  --root ./data/elfin5-yellow-merged \
  --episode 0 \
  --sim-reset-url http://127.0.0.1:6082/sim/reset \
  --yes
```

*(Note: `--sim-reset-url` and `--yes` are strictly restricted to `localhost`/`127.0.0.1`.)*

### 4.3 Mode 2 — Hybrid Eval & Web UI (Real Recorded Video + Gazebo Arm)

Because checkpoints trained on office UVC footage see a visual domain gap on synthetic Gazebo renders, **Mode 2** feeds real recorded `top`/`wrist` frames while the simulated Elfin5 provides live joint state and executes predicted actions.

**Automated offline open-loop metrics** (per-joint MAE/RMSE, gripper MAE, chunk boundary jump, latency; add `--execute-sim` to replay predictions in Gazebo):

```sh
# List available local checkpoints
find outputs/train/smolvla_elfin5 -name "config.json" -path "*/pretrained_model/*" | sort

# Evaluate a specific checkpoint (omit --checkpoint to auto-select the latest default)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode offline \
  --checkpoint outputs/train/smolvla_elfin5/smolvla_base_yellow_object_full/checkpoints/020000/pretrained_model \
  --episode 0 \
  --max-frames 150 \
  --execute-sim
```

**Automated live 15 Hz hybrid rollout in Gazebo** (tests `SmolVLAPolicyRuntime` chunk alignment, `policy_speed`, `joint_speed`, and `SafetyController`):

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode hybrid \
  --checkpoint outputs/train/smolvla_elfin5/libero_transfer_yellow_object_full/checkpoints/020000/pretrained_model \
  --episode 0 \
  --max-frames 160 \
  --policy-speed 1.0 \
  --joint-speed 1.0
```

**Interactive Web UI in hybrid mode**:

```sh
# Terminal 1: serve recorded episode video as MJPEG on port 6083
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/dataset_camera_server.py \
  --root ./data/elfin5-yellow-merged \
  --episode 0 \
  --port 6083
```

```sh
# Terminal 2: start unmodified Web UI pointed at Gazebo TCP (10004) + dataset cameras (6083)
set -a && source .env.sim.example && set +a
export ELFIN_CAMERA_TOP_DEVICE=http://127.0.0.1:6083/top.mjpg
export ELFIN_CAMERA_WRIST_DEVICE=http://127.0.0.1:6083/wrist.mjpg
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

Open **<http://127.0.0.1:8080/>** alongside Gazebo at **<http://localhost:6080/>**.

### 4.4 Mode 3 — Closed-Loop Gazebo Cameras + Web UI

Tests the entire system end-to-end (live Gazebo `top`/`wrist` MJPEG streams + Web UI + async SmolVLA inference + Gazebo arm/gripper):

```sh
# Interactive Web UI with live Gazebo cameras
set -a && source .env.sim.example && set +a
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

```sh
# Automated closed-loop smoke rollout
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode closed-loop \
  --episode 0 \
  --max-frames 90
```

### 4.5 Direct ROS 2 Topic Control (Gazebo Sim)

Unlike the hardware TCP adapter, the Gazebo VLA simulation runs `position_controllers/JointGroupPositionController`, so you can move both the arm and gripper directly by publishing to ROS 2 topics.

Open a shell inside the running simulation container:

```sh
docker compose -f compose.sim.yaml exec elfin5-sim bash
source /opt/ros/foxy/setup.bash
```

**Read current joint state and inspect available topics:**

```sh
ros2 topic echo /joint_states --once
ros2 topic list
```

**Move the simulated arm via topic** *(6 joint targets in **radians** for `elfin_joint1`..`elfin_joint6`)*:

```sh
ros2 topic pub --once /elfin_arm_position_controller/commands \
  std_msgs/msg/Float64MultiArray \
  "{data: [1.29, -0.59, -2.26, 0.0, -1.48, -0.29]}"
```

**Move the simulated gripper via topic** *(2 finger positions in **meters**: `0.0` = closed `0 mm`, `0.07` = fully open `140 mm`, i.e. `opening_mm / 2000`)*:

```sh
# Open gripper to ~100 mm (0.05 m per finger)
ros2 topic pub --once /elfin_gripper_position_controller/commands \
  std_msgs/msg/Float64MultiArray \
  "{data: [0.05, 0.05]}"

# Close gripper (0 mm)
ros2 topic pub --once /elfin_gripper_position_controller/commands \
  std_msgs/msg/Float64MultiArray \
  "{data: [0.0, 0.0]}"
```

### 4.6 MuJoCo Simulation (Synthetic Data Generation & Live Web Viewer)

`mujoco_sim/` provides a physically calibrated **MuJoCo** digital twin of your Elfin5 + Robotiq 2F-140 tabletop workspace (`< 0.1 mm` FK error vs. the real Elfin5 URDF) for generating native **LeRobot v3.0** training datasets without physical robot access. See [docs/mujoco_synthetic_data.md](docs/mujoco_synthetic_data.md) for full details.

<p align="center">
  <img src="docs/images/mujoco_sim_preview.png" alt="Elfin5 MuJoCo Scene Preview (Visual and Collision Layers)" width="90%" />
</p>

#### How It Works (Scripted Teacher → VLA Student)

No neural network runs during synthetic data generation:
1. **Calibrated scene (`mujoco_sim/scene_builder.py`)**: Exact Elfin5 URDF kinematics, link inertias, and real STL meshes (`elfin_description/meshes/elfin5/`), an articulated high-friction Robotiq 2F-140 parallel gripper (`0–140 mm`), textured blue iFixit grid mat with raised black tray, white Rhodia notepad, dynamic `<freejoint/>` yellow rubber duck (~48 g), and calibrated `top` + `wrist` `640×480` RGB cameras.
2. **Privileged IK teacher (`mujoco_sim/ik_solver.py`, `mujoco_sim/expert_policy.py`)**: Reads the ground-truth duck and paper coordinates directly from MuJoCo, solves 6-DoF damped least-squares Jacobian IK waypoints (`approach → descend → grasp → lift → transport → lower → release → retract`), and executes them at **15 Hz** (`1/450 s` timestep = 30 substeps/frame).
3. **Automatic physical verification**: Every episode is checked after release + 0.5 s settle (duck lifted `>= 5.5 cm`, landed inside the white paper footprint, resting stably at `< 0.03 m/s`). Failed attempts are automatically discarded and retried.
4. **Domain randomization**: Randomizes duck `(x, y, yaw, scale, mass)`, arm starting pose, paper pose/yaw, pacing, camera pose/FOV jitter, lighting, and surface color tints.

#### Live Interactive Web Viewer (LAN / Tailscale / Localhost)

Watch live continuous pick-and-place episodes in any browser on your network (includes click-drag 3D orbit, `top` & `wrist` camera streams, pause/resume, next random episode, domain randomization toggle, and collision overlay):

```sh
MUJOCO_GL=egl uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/web_viewer.py --host 0.0.0.0 --port 8090
```

Open **`http://localhost:8090/`** locally or **`http://<host-ip>:8090/`** from another device on your LAN/Tailscale network.

For full native **MuJoCo Studio WebViewer** (Filament PBR + Dear ImGui; browsers require `localhost` or an SSH tunnel `ssh -L 8091:localhost:8091 <user>@<host>`):

```sh
uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/studio_viewer.py --port 8091
```

To save a static `2×2` visual + collision contact sheet without starting a server:

```sh
MUJOCO_GL=egl uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/preview.py --out outputs/mujoco_preview.png
```

#### Generate Synthetic LeRobot v3.0 Episodes

Generates the exact 15 Hz, 7-DoF (`[j1..j6 deg, gripper_pos_mm]`), dual `640×480` AV1 video schema used by `data/elfin5-yellow-merged` (~6 s/episode including SVT-AV1 encoding):

```sh
MUJOCO_GL=egl uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python scripts/generate_mujoco_dataset.py \
  --episodes 100 \
  --root ./data/elfin5-mujoco-synth \
  --repo-id local/elfin5-mujoco-synth \
  --seed 42
```

- Pass `--no-domain-rand` to keep canonical lighting/colors/cameras (still randomizes object & arm poses).
- Pass `--gripper-obs-mode measured` to log physical MuJoCo finger gap instead of the default `commanded` mode (which matches the real Elfin5 TCP bridge).
- Validate with the standard schema checker:
  ```sh
  uv run --project lerobot_robot_elfin5 python scripts/inspect_elfin5_dataset.py \
    ./data/elfin5-mujoco-synth --repo-id local/elfin5-mujoco-synth
  ```

#### Sim + Real Co-Training with SmolVLA

Merge your real recordings (`data/elfin5-yellow-merged`) with MuJoCo synthetic episodes so real footage anchors visual appearance while sim demos expand spatial generalization:

```sh
# 1. Merge real + MuJoCo synthetic datasets
uv run --project lerobot_robot_elfin5 python scripts/merge_elfin5_datasets.py \
  ./data/elfin5-yellow-merged ./data/elfin5-mujoco-synth \
  --output-root ./data/elfin5-yellow-cotrain \
  --repo-id local/elfin5-yellow-cotrain

# 2. Train SmolVLA on the merged dataset
DATASET_ROOT=./data/elfin5-yellow-cotrain \
DATASET_REPO_ID=local/elfin5-yellow-cotrain \
./scripts/train_smolvla.sh full
```

---

## 5. Robot Control: VLA Web UI & Keyboard Teleop (15 Hz Direct TCP)

The `elfin5_vla_bridge` package communicates directly with the controller over TCP at a standardized **15 Hz** rate (`StartServo` / `PushServoJ` / `PushServoP` / `SetRobotiq`). See [elfin5_vla_bridge/README.md](elfin5_vla_bridge/README.md) for architecture details.

### 5.1 Web UI Modes (`ServoJ`, `ServoP`, Gripper-Only)

Start the Web UI inside the LeRobot environment (recommended — enables recording and SmolVLA rollout in addition to teleop):

```sh
# Read-only / camera check (safest default)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server

# Gripper-only control (for teach-pendant passive recording)
ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
  uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server

# Full motion + gripper enabled (for teleop / live VLA rollout)
ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true \
  PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

*(If you only need manual teleop without LeRobot/VLA, `uv run python -m elfin5_vla_bridge.web_test.server` also works from the root environment.)*

Open **<http://127.0.0.1:8080/>** and follow this order:

1. Click **Connect (read-only)** — verifies DCS, reads joint positions, and opens `top`/`wrist` camera previews without starting motion.
2. Choose one mode (stop the active mode before switching):
   - **Joint · ServoJ**: absolute joint-angle sliders + keyboard jogs (`[j1..j6 deg, gripper_pos_mm]`).
   - **Cartesian · ServoP** *(manual teleop only — do not record as joint features)*: absolute controller TCP pose `[X_mm, Y_mm, Z_mm, RX_deg, RY_deg, RZ_deg, gripper_pos_mm]`, anchored to a local `±50 mm` / `±15°` box clamped to `1 mm` / `1°` per tick.
   - **Gripper-only mode**: check **Gripper area clear** → **Enable gripper-only control** so you can move the arm with the teach pendant while operating the gripper from the browser.
3. Click **SOFTWARE STOP** (or press `Space`) to send `GrpStop` and latch a software stop; click **Reset software stop** before starting another stream.

### 5.2 Action, Unit & Safety Contract

| Aspect | Specification |
| --- | --- |
| Action & state vector | 7-element float32 `[j1, j2, j3, j4, j5, j6, gripper_pos_mm]` (absolute targets, never deltas) |
| Units | Joints in **degrees**; gripper in **millimetres** (`0` = closed, `140` = fully open) |
| Control / camera / recording rate | Fixed at **15 Hz** (`ELFIN_SERVO_HZ=15`); cameras are `640×480` RGB `uint8` |
| Gripper feedback | Command echo only (no physical position sensor); normalized stub feedback in `[0, 1]` |
| Per-tick joint clamp | `ELFIN_SERVO_MAX_STEP_DEG` (default `1.0°` at 25 Hz reference → `~1.67°` per 15 Hz tick, i.e. `25°/s`) |
| Watchdog | `ELFIN_SERVO_WATCHDOG_SEC` (default `0.1 s` on hardware; `0.5 s` in sim) latches software stop on stale targets |

### 5.3 Terminal Keyboard Teleop & 15 Hz Health Check

**15 Hz loop & camera health check** (stop the Web UI first):

```sh
# Read-only observation & camera FPS check
uv run python scripts/check_15hz_loop.py --seconds 10

# Stationary ServoJ hold test (prompts you to type HOLD)
ELFIN_SERVO_ALLOW_MOTION=true uv run python scripts/check_15hz_loop.py --seconds 10 --hold-servo

# Also exercise Robotiq open/close (prompts you to type OPEN-CLOSE)
ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true \
  uv run python scripts/check_15hz_loop.py --seconds 10 --hold-servo --exercise-gripper
```

**Standalone terminal keyboard teleop** (stop the Web UI first; prompts for `HOLD`):

```sh
ELFIN_SERVO_ALLOW_MOTION=true uv run python scripts/teleop_keyboard.py
```

| Keys | Control (Web UI & Terminal Teleop) |
| --- | --- |
| `1`/`a`, `2`/`s`, `3`/`d`, `4`/`f`, `5`/`g`, `6`/`h` | Jog `J1`–`J6` by `±1°` |
| `[` / `]` | Jog gripper by `±5 mm` |
| `0` | Hold latest measured pose |
| `Space` / `Esc` | Latch software stop (`GrpStop`) |

---

## 6. Data Recording, Merging & Replay

All datasets are recorded in native **LeRobot v3.0** format at **15 FPS** with features `observation.state` (7 float32), `action` (7 float32), `observation.images.top` (`480×640×3`), and `observation.images.wrist` (`480×640×3`).

### 6.1 Option A — Web UI Passive Recording (Teach Pendant + Web Gripper)

This is the main workflow used to collect demonstrations (arm moved via teach pendant, gripper operated via browser slider):

1. Stop Docker MoveIt and any other TCP client.
2. Start the Web UI in the LeRobot environment:
   ```sh
   ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
     uv run --project lerobot_robot_elfin5 \
     python -m elfin5_vla_bridge.web_test.server
   ```
3. Open **<http://127.0.0.1:8080/>**, click **Connect (read-only)**, confirm **Gripper area clear**, and click **Enable gripper-only control**.
4. Place the physical gripper at its starting position (normally `0 mm` / closed or your standard open pose — `gripper_pos_mm` is a command echo).
5. Enter the task instruction (e.g. `Move the yellow object from the mat to the paper`) and click **Start episode**.
6. Perform the demonstration with the teach pendant + web gripper slider, then click **Stop and save episode**.
7. Repeat for additional episodes, then click **Finish dataset**. Datasets are saved under `data/web-recordings/<timestamp>/`.

### 6.2 Option B — `lerobot-record` + Keyboard Teleop

Requires an X11 desktop session (`pynput`). Stop the Web UI first:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 lerobot-record \
  --robot.type=elfin5 \
  --robot.id=elfin5-pilot \
  --robot.robot_ip=192.168.1.63 \
  --robot.robot_port=10003 \
  --robot.controller_robot_id=0 \
  --robot.wrist_camera_device=/dev/video0 \
  --robot.top_camera_device=/dev/video2 \
  --robot.camera_width=640 \
  --robot.camera_height=480 \
  --robot.camera_fps=15 \
  --robot.control_hz=15 \
  --robot.allow_motion=true \
  --robot.allow_gripper=true \
  --robot.confirm_motion=true \
  --teleop.type=elfin5_keyboard \
  --teleop.id=elfin5-keyboard \
  --dataset.repo_id=local/elfin5-pilot \
  --dataset.root=./data/elfin5-pilot \
  --dataset.push_to_hub=false \
  --dataset.fps=15 \
  --dataset.num_episodes=1 \
  --dataset.single_task="Move the yellow object from the mat to the paper" \
  --dataset.video=true \
  --display_data=true
```

### 6.3 Merge, Clean (Compress Idle Frames) & Inspect Datasets

Follow this 3-step data preparation pipeline before training:

#### Step 1 — Merge multiple recording sessions
LeRobot local training reads a single dataset root. Merge same-task sessions under `data/web-recordings/*` without modifying originals:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/merge_elfin5_datasets.py \
  --output-root "$PWD/data/elfin5-yellow-merged" \
  --repo-id local/elfin5-yellow-merged
```

*(Pass explicit source folder paths as positional arguments if you only want to merge a subset; `--output-root` must be a fresh directory.)*

#### Step 2 — Clean & compress idle frames (recommended before training)
Teach-pendant demonstrations often include long start/end pauses and mid-episode pauses while switching axes or clicking the gripper slider. If ~50% of frames are static, SmolVLA learns an `action ≈ observation.state` shortcut and stalls in place.

`scripts/clean_elfin5_dataset.py` creates a clean dataset (never modifying the merged source) by dropping aborted short episodes (`< 150` raw frames), trimming leading/trailing stillness, compressing mid-episode dead pauses (`< 0.05°` joint move and `< 1 mm` gripper change) down to `1` frame, and re-pairing `action` with the next kept frame:

```sh
# Preview before/after idle stats without writing files
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/clean_elfin5_dataset.py --dry-run

# Write cleaned dataset to data/elfin5-yellow-cleaned
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/clean_elfin5_dataset.py \
  --input-root "$PWD/data/elfin5-yellow-merged" \
  --input-repo-id local/elfin5-yellow-merged \
  --output-root "$PWD/data/elfin5-yellow-cleaned" \
  --output-repo-id local/elfin5-yellow-cleaned
```

#### Step 3 — Inspect & validate the finalized dataset
Validate FPS, feature shapes/order, video readability, and statistics before training:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/inspect_elfin5_dataset.py \
  "$PWD/data/elfin5-yellow-cleaned" \
  --repo-id local/elfin5-yellow-cleaned
```

### 6.4 Replay a Recorded Episode

**On the physical robot** (workcell clear, E-stop reachable; prompts you to type `REPLAY`):

```sh
ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true \
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/replay_episode.py \
  --repo-id local/elfin5-yellow-merged \
  --root ./data/elfin5-yellow-merged \
  --episode 0
```

**In Gazebo simulation**: see [Mode 1 — Replay Recorded Episodes in Gazebo](#42-mode-1--replay-recorded-episodes-in-gazebo).

---

## 7. SmolVLA Training

Training is wrapped by [scripts/train_smolvla.sh](scripts/train_smolvla.sh), which validates the dataset first, maps `observation.images.top` → `camera1` and `observation.images.wrist` → `camera2`, enables image augmentation (`IMAGE_TRANSFORMS=true` by default), auto-selects batch size & gradient accumulation from free GPU VRAM, and writes checkpoints under `outputs/train/smolvla_elfin5/<JOB_NAME>/checkpoints/<step>/pretrained_model`.

Set your target dataset (auto-selects `data/elfin5-yellow-cleaned` if present, otherwise `data/elfin5-yellow-merged`):

```sh
export DATASET_ROOT="$PWD/data/elfin5-yellow-cleaned"
export DATASET_REPO_ID="local/elfin5-yellow-cleaned"
```

### 7.1 CUDA Training (`smoke` & `full`)

```sh
# 5,000-step pipeline smoke run (starting from lerobot/smolvla_base)
JOB_NAME="smoke_$(date +%Y%m%d_%H%M%S)" \
  PYTHONPATH="$PWD" scripts/train_smolvla.sh smoke

# 20,000-step full fine-tune
JOB_NAME="full_$(date +%Y%m%d_%H%M%S)" \
  PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

Optional overrides: `TRAIN_STEPS`, `BATCH_SIZE`, `GRAD_ACCUM_STEPS`, `DEVICE`, `TRAIN_DTYPE`, `USE_AMP`, `IMAGE_TRANSFORMS`, `NUM_WORKERS`, `PRETRAINED_PATH`, `OUTPUT_DIR`.

### 7.2 Apple Silicon (`MPS`) Training

`train_smolvla.sh` detects PyTorch MPS automatically and defaults to `float32`, `BATCH_SIZE=1`, `GRAD_ACCUM_STEPS=16`, and `USE_AMP=false`:

```sh
DEVICE=mps TRAIN_DTYPE=float32 USE_AMP=false \
BATCH_SIZE=1 GRAD_ACCUM_STEPS=16 \
JOB_NAME="mps_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

If PyTorch hits an unsupported MPS op, prefix the command with `PYTORCH_ENABLE_MPS_FALLBACK=1` (slower due to CPU fallback).

### 7.3 Transfer Initialization from LIBERO

To initialize from `lerobot/smolvla_libero` while fine-tuning on your Elfin5 dataset:

```sh
PRETRAINED_PATH=lerobot/smolvla_libero \
JOB_NAME="libero_transfer_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

*(Note: LIBERO uses Franka Panda EEF deltas whereas Elfin5 uses absolute joint degrees + gripper mm; verify checkpoints offline / in dry-run before physical rollout.)*

### 7.4 Multi-Task Training & Sorting SOP

SmolVLA is natively language-conditioned (`max_state_dim=32`, `max_action_dim=32`, `chunk_size=50`) and supports multiple tasks inside one LeRobot dataset (`meta/tasks.parquet` maps each episode's language prompt to its `task_index`).

#### Current Repo Readiness
| Component | Multi-task Status |
| --- | --- |
| **Web Episode Recorder** (`05 / Episode Recorder`) | Ready — enter any task prompt per episode or recording session |
| **`scripts/clean_elfin5_dataset.py`** | Ready — trims idle frames while preserving each episode's own `task` string |
| **`scripts/train_smolvla.sh`** | Ready — trains across all tasks present in `DATASET_ROOT` |
| **Web Rollout UI** (`04 / SmolVLA Rollout`) | Ready — enter the desired prompt in **Task instruction** before clicking **Load checkpoint** *(changing prompts currently requires reloading the checkpoint)* |
| **`scripts/merge_elfin5_datasets.py`** | Currently enforces a single-task safety guard (`len(tasks) == 1`); relax or add `--allow-multi-task` before merging different task datasets |

#### Step-by-Step SOP (e.g. Keeping Duck Pick-and-Place + Adding Sorting Tasks)

1. **Design prompts & scene so the model actually obeys language**:
   - Use short, exact, consistent task strings (no typos or trailing spaces), e.g.:
     - `"Move the yellow duck from the mat to the paper"`
     - `"Put the red block into the left bin"`
     - `"Put the blue block into the right bin"`
   - **Include distractor / multiple objects on the table together during demos.** If Task A only ever shows a red block and Task B only ever shows a yellow duck, SmolVLA will ignore the text prompt and pick whichever object is visible.
   - Keep episode counts balanced across tasks (**30–50 clean demos per task**) with varied object positions and consistent camera mounting/settings.
2. **Record each new task**:
   - In the Web UI (**05 / Episode Recorder**), enter the exact task string, record 30–50 crisp demos (minimal dead pause at start/end, consistent starting area), and click **Finish dataset**.
3. **Merge old + new task datasets together (do NOT train sequentially on only the new task)**:
   - Fine-tuning your duck checkpoint on *only* new sorting demos will cause catastrophic forgetting of the duck task.
   - Instead, combine your existing duck dataset and new sorting datasets into one multi-task dataset (e.g., `data/elfin5-multitask-merged`) after enabling multi-task merging in `scripts/merge_elfin5_datasets.py`.
4. **Clean & inspect**:
   - Run `scripts/clean_elfin5_dataset.py` → `data/elfin5-multitask-cleaned` (preserves per-episode task strings while stripping dead pauses).
   - Run `scripts/inspect_elfin5_dataset.py` to confirm all task labels are spelled cleanly, episode counts per task are balanced, and idle frame % is low (`< 15%`).
5. **Train in `tmux`**:
   - Fine-tune from `lerobot/smolvla_base` on the combined cleaned dataset with `DATASET_ROOT=data/elfin5-multitask-cleaned` and `DATASET_REPO_ID=local/elfin5-multitask-cleaned`.
   - Keep `BATCH_SIZE=64`, `GRAD_ACCUM=1`, and GPU image transforms enabled; scale `TRAIN_STEPS` with task count (e.g., `10,000` for 1 task → **`15,000–20,000`** for 2–3 tasks, with `SAVE_FREQ=2500`).
6. **Deploy & switch tasks**:
   - In the Web UI, select the multi-task checkpoint, enter the **exact** task prompt used during training, load/start, and verify on the arm.

---

## 8. SmolVLA Testing & Rollout

### 8.1 Offline & Gazebo Simulation Evaluation

Before running a checkpoint on physical hardware (or whenever working off-site), evaluate it with `scripts/eval_vla_sim.py` (metrics are appended to `outputs/rollout_logs/gazebo_vla_eval.jsonl`). Pass `--checkpoint <path/to/pretrained_model>` to pick a specific checkpoint (omit it to auto-select the default):

```sh
# List available local checkpoints
find outputs/train/smolvla_elfin5 -name "config.json" -path "*/pretrained_model/*" | sort

# 1. Offline open-loop accuracy on a recorded episode (no Gazebo required; add --execute-sim to replay in Gazebo)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode offline \
  --checkpoint outputs/train/smolvla_elfin5/smolvla_base_yellow_object_full/checkpoints/020000/pretrained_model \
  --episode 0 \
  --max-frames 150

# 2. Live 15 Hz hybrid rollout in Gazebo (recorded images + live Gazebo joint state)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode hybrid \
  --checkpoint outputs/train/smolvla_elfin5/libero_transfer_yellow_object_full/checkpoints/020000/pretrained_model \
  --episode 0 \
  --max-frames 160 \
  --policy-speed 0.5 \
  --joint-speed 0.5
```

*(Tip: if your shell has the root `.venv` activated and `uv` prints a `VIRTUAL_ENV=.venv` warning when using `--project lerobot_robot_elfin5`, run `deactivate` first or prefix the command with `VIRTUAL_ENV=`.)*

### 8.2 Web UI Dry-Run & Live Physical Rollout

1. **Dry-run first (read-only, no arm motion)**:
   ```sh
   ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
     uv run --project lerobot_robot_elfin5 \
     python -m elfin5_vla_bridge.web_test.server
   ```
   Open **<http://127.0.0.1:8080/>**, click **Connect (read-only)**, select a checkpoint under **SmolVLA rollout**, confirm the task text and device (`Auto` picks CUDA → MPS → CPU), and click **Load checkpoint**. Choose **VLA playback speed** and **Joint step limit** (`25%`, `50%`, `75%`, or `100%`; defaults to `50%`), then click **Start dry-run** to inspect predicted vs. clamped targets without moving the arm.

2. **Live physical rollout** (stop MoveIt and all other clients, clear the workcell, keep E-stop in hand):
   ```sh
   ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true \
   PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
     python -m elfin5_vla_bridge.web_test.server
   ```
   Reconnect in the browser, load the checkpoint, verify **VLA playback speed** and **Joint step limit** (start conservatively at `50%`), check both safety confirmation boxes, and click **Enable VLA live**.

   - Prefetched chunks default to **30 actions** (2.0 s horizon at 15 Hz, matching the 2.0 s freshness limit) and are aligned to the observation tick and elapsed time; fractional playback speeds (`25%`/`50%`/`75%`) linearly interpolate across 15 Hz ticks, and chunk handoffs use cosine blending + EMA joint smoothing (`ELFIN_VLA_SMOOTHING_ALPHA`, `ELFIN_VLA_CHUNK_BLEND_TICKS`).
   - Gripper targets are rate-limited (`1 mm` deadband via `ELFIN_VLA_GRIPPER_DEADBAND_MM` / `0.5 s` minimum interval) and automatically retry on transient `SetRobotiq` timeouts with ServoJ `1036` recovery.
   - Stop the policy (`STOP VLA`, `STOP / LATCH`, or `Space`) before changing playback/joint speed settings or switching back to manual control.

---

## 9. Configuration Reference (`.env` & Ports)

| Variable | Default | Used By | Description |
| --- | --- | --- | --- |
| `ELFIN_TCP_ROBOT_IP` | `192.168.1.63` | Hardware / Bridge | Elfin controller IP (`127.0.0.1` for Gazebo sim) |
| `ELFIN_TCP_ROBOT_PORT` | `10003` | Hardware / Bridge | Controller TCP port (`10004` for Gazebo sim) |
| `ELFIN_TCP_ROBOT_ID` | `0` | Bridge / Driver | Robot index in HansRobot protocol |
| `ELFIN_TCP_AUTOSTART` | `true` | `compose.yaml` | Autostart MoveIt, RViz, and TUI in hardware Docker |
| `ELFIN_TCP_ALLOW_MOTION` | `false` | `compose.yaml` | Allow MoveIt `MoveBJ` commands in hardware Docker |
| `ELFIN_TCP_ALLOW_GRIPPER` | `false` | `compose.yaml` | Allow Robotiq ROS service in hardware Docker |
| `ELFIN_JOINT_API_PORT` | `5001` | `compose.yaml` | Joint-state HTTP API port |
| `ELFIN_JOINT_STATE_MAX_AGE` | `2.0` | `compose.yaml` | Max seconds before `/api/joint-state` returns `503` |
| `ELFIN_SERVO_ALLOW_MOTION` | `false` | `elfin5_vla_bridge` | Explicit opt-in for 15 Hz `ServoJ`/`ServoP` motion |
| `ELFIN_SERVO_ALLOW_GRIPPER` | `false` | `elfin5_vla_bridge` | Explicit opt-in for Robotiq TCP commands |
| `ELFIN_SERVO_HZ` | `15` | `elfin5_vla_bridge` | Fixed control/teleop/recording rate (must be `15`) |
| `ELFIN_SERVO_MAX_STEP_DEG` | `1.0` | `elfin5_vla_bridge` | Reference step cap at 25 Hz (scaled to `~1.67°` at 15 Hz) |
| `ELFIN_SERVO_WATCHDOG_SEC` | `0.1` | `elfin5_vla_bridge` | Max target age before latching software stop |
| `ELFIN_SERVO_LOOKAHEAD_SEC` | `0.18` | `elfin5_vla_bridge` | HansRobot `StartServo` internal spline lookahead (`0.05..0.20 s`) |
| `ELFIN_VLA_SMOOTHING_ALPHA` | `0.40` | `elfin5_vla_bridge` | EMA low-pass joint smoothing factor (`0.05..1.0`; `1.0` disables) |
| `ELFIN_VLA_CHUNK_BLEND_TICKS` | `5` | `elfin5_vla_bridge` | Cosine ease-in ticks on VLA chunk boundaries (`0..15`) |
| `ELFIN_VLA_GRIPPER_DEADBAND_MM` | `1.0` | `elfin5_vla_bridge` | Minimum gripper change (mm) before sending `SetRobotiq` |
| `ELFIN_CAMERA_WRIST_DEVICE` | `/dev/video0` | `elfin5_vla_bridge` | Wrist V4L2 path or HTTP MJPEG URL |
| `ELFIN_CAMERA_TOP_DEVICE` | `/dev/video2` | `elfin5_vla_bridge` | Top/scene V4L2 path or HTTP MJPEG URL |
| `ELFIN_CAMERA_HIGH_RES` | `true` | `elfin5_vla_bridge` | Capture max V4L2 MJPG resolution at 30 FPS and downsample with `INTER_AREA` to `640×480` |
| `ELFIN_WEB_HOST` / `ELFIN_WEB_PORT` | `0.0.0.0` / `8080` | `elfin5_vla_bridge` | Web UI bind address (`0.0.0.0` for LAN/Tailscale access; set `ELFIN_WEB_HOST=127.0.0.1` for loopback only) |
| `SIM_GAZEBO_GUI` | `true` | `compose.sim.yaml` | Enable Gazebo GUI in noVNC (`false` for headless) |
| `SIM_TCP_PORT` / `SIM_HTTP_PORT` | `10004` / `6082` | `compose.sim.yaml` | Gazebo Sim TCP & MJPEG/reset HTTP ports |
| `MUJOCO_GL` | `egl` | `mujoco_sim/` | Headless MuJoCo OpenGL backend (`egl` for GPU, `osmesa` for CPU fallback) |

---

## 10. Running Tests & Development

Run the host unit test suites (`elfin_dev_tools`, `elfin5_vla_bridge`, `elfin_tcp_driver`):

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
# Or target only the VLA bridge tests:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest elfin5_vla_bridge/tests
```

*(Prefixing `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids plugin conflicts if a host ROS 2 installation is sourced in your shell.)*

To apply ROS package changes to the hardware Docker image (`compose.yaml`), rebuild the image:

```sh
docker compose build
docker compose up -d --force-recreate
```

*(Note: `compose.sim.yaml` builds a fast local overlay of `elfin5_ros2_gazebo` from your mounted repo on container start, so Gazebo launch/world/xacro/bridge edits do not require rebuilding the Docker image.)*

---

## 11. Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `elfin joint-state` returns connection refused | Check `docker compose ps` and `docker compose logs elfin5`; confirm `ELFIN_JOINT_API_PORT` (default `5001`). |
| `elfin health` exits `1` or reports `stale` | TCP adapter cannot reach the controller; check `ELFIN_TCP_ROBOT_IP` and `~/.ros/elfin_tcp_moveit.log` inside the container. |
| Camera fails to open in Web UI | Verify `/dev/video0` and `/dev/video2` (not metadata nodes `video1`/`video3`) and membership in the `video` group (`id -nG`). |
| Controller rejects TCP connection | Close competing clients (Docker MoveIt, `nc`, Web UI, `lerobot-record`); the controller accepts one active session. |
| Gazebo `sim/reset` or TCP reports stale `/joint_states` | Check `curl -s http://127.0.0.1:6082/status` and `docker exec elfin5-gazebo-sim supervisorctl status`; restart with `docker compose -f compose.sim.yaml up -d --force-recreate`. |
| Gazebo or RViz window renders blank in noVNC | Confirm `LIBGL_ALWAYS_SOFTWARE=1` (already set in `compose.sim.yaml`), or add `security_opt: ["seccomp=unconfined"]` on trusted local setups if needed. |
| `pytest` fails importing `lark` / `launch_testing` | Run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest` so pytest ignores host ROS `launch_testing` entrypoints. |

---

## 12. Future Plan / Roadmap

Optional enhancements planned for later iterations:

1. **Inference Action Smoothing / Temporal Ensembling (Optional)**:
   - Add an optional EMA / low-pass filter or exponential temporal ensembling across overlapping SmolVLA chunks in `elfin5_vla_bridge/web_test/vla_policy.py` to dampen ±1–2° single-tick flow-matching jitter before `PushServoJ`.
2. **Faster, Continuous Teleoperation Hardware**:
   - Replace slow single-axis teach-pendant jogging with a SpaceMouse, gamepad, or leader-arm teleoperator to collect smoother, pause-free demonstrations at 15 Hz.
3. **Closed-Loop Sim-to-Real & Physics Grasping in Gazebo**:
   - Upgrade the kinematic visual gripper in `elfin5_vla_attachments.xacro` with contact-physics grasping and randomized object poses in `elfin5_vla.world` for automated closed-loop benchmark scoring.
4. **Vision-Sensitivity / State-Dropout Regularization**:
   - Evaluate adding mild proprioceptive state noise or unfreezing selected VLM projection layers if models over-rely on `observation.state` over camera images.

---

## 13. Additional Docs & Legacy Reference

- **Complete VLA Bridge Playbook**: [docs/vla_bridge_playbook.md](docs/vla_bridge_playbook.md)
- **Gazebo VLA Simulation Guide**: [docs/gazebo_vla_sim.md](docs/gazebo_vla_sim.md)
- **MuJoCo Synthetic Data & Live Viewer Guide**: [docs/mujoco_synthetic_data.md](docs/mujoco_synthetic_data.md)
- **ServoJ Bridge Internals & SOP**: [elfin5_vla_bridge/README.md](elfin5_vla_bridge/README.md)
- **Host CLI Reference**: [elfin_dev_tools/README.md](elfin_dev_tools/README.md)
- **Joint-State API Reference**: [elfin_web_api/README.md](elfin_web_api/README.md)
- **MoveIt Plugin Tutorial**: [docs/moveit_plugin_tutorial_english.md](docs/moveit_plugin_tutorial_english.md)
- **Elfin API & Protocol Docs**: [docs/API_description_english.md](docs/API_description_english.md), [docs/Elfin-TCPIP_Communication_Protocol.pdf](docs/Elfin-TCPIP_Communication_Protocol.pdf)

<details>
<summary>Legacy: Native Ubuntu 20.04 + ROS 2 Foxy & Direct EtherCAT Setup</summary>

The Docker workflows above are the recommended path. For a legacy native Ubuntu 20.04 + ROS 2 Foxy installation:

```sh
sudo apt-get update && sudo apt-get install -y \
  ros-foxy-joint-trajectory-controller ros-foxy-controller-manager \
  ros-foxy-trajectory-msgs ros-foxy-gazebo-ros2-control \
  ros-foxy-joint-state-controller ros-foxy-position-controllers \
  ros-foxy-moveit build-essential libgtk-3-dev
sudo pip3 install wxpython transforms3d

colcon build --packages-select \
  elfin_description elfin_robot_msgs soem_ros2 elfin_ethercat_driver \
  elfin_ros_control elfin_robot_bringup elfin5_ros2_gazebo \
  elfin5_ros2_moveit2 elfin_tcp_driver elfin_basic_api
source install/setup.bash
```

**Native Gazebo + MoveIt (Elfin5)**:
```sh
ros2 launch elfin5_ros2_gazebo elfin5_gazebo.launch.py
# Or full MoveIt demo:
ros2 launch elfin5_ros2_moveit2 elfin5.launch.py
```

**Direct EtherCAT hardware** *(requires PREEMPT_RT and connecting directly to the arm's EtherCAT port, not the cabinet TCP LAN port)*:
1. Place the vendor `elfin_drivers.yaml` in `elfin_robot_bringup/config/` and update `elfin_ethernet_name` in `elfin_robot_bringup/config/elfin_arm_control.yaml`.
2. Bring up the EtherCAT controller and GUI:
   ```sh
   sudo chrt 10 bash -lc 'source install/setup.bash && ros2 launch elfin5_ros2_moveit2 elfin5_moveit.launch.py'
   ros2 launch elfin5_ros2_moveit2 elfin5_moveit_rviz.launch.py
   ros2 launch elfin5_ros2_moveit2 elfin5_basic_api.launch.py
   ros2 launch elfin_basic_api elfin_gui.launch.py
   ```
</details>
