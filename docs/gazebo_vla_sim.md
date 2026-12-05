# Off-Site Elfin5 Gazebo Simulation for VLA & Dataset Testing

This setup lets you test `elfin5_vla_bridge`, recorded LeRobot datasets (`data/elfin5-yellow-merged`), and trained SmolVLA checkpoints (`outputs/train/smolvla_elfin5/`) without physical robot access.

Gazebo runs inside the existing `elfin5-ros2:foxy` Docker image (no rebuild needed) and exposes:
- **noVNC Desktop (Gazebo GUI)**: `http://localhost:6080/` (password: `ubuntu`)
- **Sim HansRobot ASCII TCP Server**: `127.0.0.1:10004` (`PushServoJ`, `ReadAcsActualPos`, `ReadPcsActualPos`, `SetRobotiq`, `GrpStop`, etc.)
- **Sim Camera & Reset HTTP Server**: `http://127.0.0.1:6082/` (`/top.mjpg`, `/wrist.mjpg`, `/top.jpg`, `/wrist.jpg`, `/status`, `POST /sim/reset`)

<p align="center">
  <img src="images/gazebo_sim_gui.png" alt="Elfin5 Gazebo Simulation GUI" width="90%" />
</p>

| Virtual `top` Camera (`640×480 @ 15 Hz`) | Virtual `wrist` Camera (`640×480 @ 15 Hz`) |
| :---: | :---: |
| ![Gazebo Top Camera](images/gazebo_sim_top.jpg) | ![Gazebo Wrist Camera](images/gazebo_sim_wrist.jpg) |

---

## 1. Start / Stop Gazebo Simulation

```sh
# Start Gazebo GUI + TCP/MJPEG bridge (isolated from compose.yaml hardware setup)
docker compose -f compose.sim.yaml up -d

# Check readiness (joints, controllers, and camera frame counters)
curl -s http://127.0.0.1:6082/status | python3 -m json.tool

# Stop simulation
docker compose -f compose.sim.yaml down
```

Set `SIM_GAZEBO_GUI=false` before `docker compose -f compose.sim.yaml up -d` if you want headless mode.

---

## 2. Mode 1: Replay a Recorded Episode in Gazebo

Replays a recorded LeRobot episode at 15 Hz through the unmodified `Elfin5Robot` + `SafetyController` + `ElfinTcpTransport` stack:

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

---

## 3. Mode 2: Test Trained SmolVLA Without Sim-to-Real Visual OOD

### 3A. Automated Offline + Hybrid Evaluation (`scripts/eval_vla_sim.py`)

**Offline open-loop accuracy** (per-joint MAE/RMSE, gripper MAE, chunk boundary jumps, inference latency — optionally replaying predicted actions in Gazebo with `--execute-sim`):

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode offline \
  --episode 0 \
  --max-frames 150 \
  --execute-sim
```

**Live 15 Hz hybrid rollout** (real recorded `top`/`wrist` frames + live Gazebo joint state + `SmolVLAPolicyRuntime` chunk alignment, `policy_speed`, `joint_speed`, and `SafetyController`):

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode hybrid \
  --episode 0 \
  --max-frames 150 \
  --policy-speed 1.0 \
  --joint-speed 1.0
```

```sh
# List available local checkpoints
find outputs/train/smolvla_elfin5 -name "config.json" -path "*/pretrained_model/*" | sort
```

Pass `--checkpoint outputs/train/smolvla_elfin5/<job>/checkpoints/<step>/pretrained_model` to evaluate a specific checkpoint (omit `--checkpoint` to auto-select the default). Rollout summaries are appended to `outputs/rollout_logs/gazebo_vla_eval.jsonl`.

### 3B. Interactive Web UI in Hybrid Mode (Real Recorded Video + Gazebo Arm)

Terminal 1 — serve recorded episode frames on port `6083`:
```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/dataset_camera_server.py \
  --root ./data/elfin5-yellow-merged \
  --episode 0 \
  --port 6083
```

Terminal 2 — launch the unmodified VLA web UI pointed at Gazebo TCP (`10004`) + dataset cameras (`6083`):
```sh
set -a && source .env.sim.example && set +a
export ELFIN_CAMERA_TOP_DEVICE=http://127.0.0.1:6083/top.mjpg
export ELFIN_CAMERA_WRIST_DEVICE=http://127.0.0.1:6083/wrist.mjpg
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

Open `http://127.0.0.1:8080/` alongside Gazebo in `http://localhost:6080/`.

---

## 4. Mode 3: Full Closed-Loop Gazebo (Live Gazebo Cameras + Gazebo Arm)

### Web UI (Closed-Loop Integration & UI Testing)
```sh
set -a && source .env.sim.example && set +a
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

### Automated Closed-Loop Smoke Test
```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/eval_vla_sim.py \
  --mode closed-loop \
  --max-frames 90
```
