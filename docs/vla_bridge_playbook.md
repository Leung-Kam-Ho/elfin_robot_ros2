# Building a VLA Bridge: Elfin5 Reference & Custom-Robot Playbook

This playbook documents the complete, battle-tested architecture and workflow for connecting a robotic arm to a Vision-Language-Action (VLA) policy: layered hardware adapters, off-site Gazebo simulation via protocol shims, cameras & gripper, demonstration recording, dataset merging & idle-frame cleaning, SmolVLA training, evaluation, safety, and hard-won debugging lessons.

Use the **Elfin5** implementation here as a concrete reference—and use [Section 11](#11-blueprint-checklist-for-building-your-own-robot-arm) as your checklist when building a custom robot arm from scratch.

> **Policy scope:** The current web runtime loads **SmolVLA checkpoints** via LeRobot. Other VLAs (e.g. $\pi_0$, OpenVLA, GR00T) need their own loader, observation/image preprocessor, and action-space adapter before entering the same safety-routed `Robot.send_action()` boundary.

---

## Index

- [1. System Overview & Core Design Rules](#1-system-overview--core-design-rules)
- [2. Establish the Robot Contract First](#2-establish-the-robot-contract-first)
- [3. Elfin5 Implementation Map](#3-elfin5-implementation-map)
- [4. Build the Hardware Adapter in Safe Layers](#4-build-the-hardware-adapter-in-safe-layers)
  - [4.1 Transport](#41-transport)
  - [4.2 Robot API & Safety Controller](#42-robot-api--safety-controller)
  - [4.3 Camera Adapter](#43-camera-adapter)
  - [4.4 Gripper Adapter: Command Echo vs. Measured Feedback](#44-gripper-adapter-command-echo-vs-measured-feedback)
- [5. Environment & Configuration](#5-environment--configuration)
- [6. Record, Merge, Clean & Validate Demonstrations](#6-record-merge-clean--validate-demonstrations)
  - [6.1 Passive Web Recording & Teleop Recording](#61-passive-web-recording--teleop-recording)
  - [6.2 Dataset Contract](#62-dataset-contract)
  - [6.3 The 3-Step Pipeline: Merge → Clean (Idle Compression) → Inspect](#63-the-3-step-pipeline-merge--clean-idle-compression--inspect)
- [7. Train a SmolVLA Policy](#7-train-a-smolvla-policy)
  - [7.1 CUDA Training, Batch Scaling & Intermediate Checkpoints](#71-cuda-training-batch-scaling--intermediate-checkpoints)
  - [7.2 Image Augmentation & ARM64 (`aarch64`) Pitfall](#72-image-augmentation--arm64-aarch64-pitfall)
  - [7.3 Running Overnight in `tmux` Safely](#73-running-overnight-in-tmux-safely)
  - [7.4 LIBERO Transfer Initialization & Apple Silicon (`MPS`)](#74-libero-transfer-initialization--apple-silicon-mps)
- [8. Off-Site Simulation & Automated Evaluation (3-Mode Pattern)](#8-off-site-simulation--automated-evaluation-3-mode-pattern)
  - [8.1 Zero-Modification Protocol-Shim Pattern](#81-zero-modification-protocol-shim-pattern)
  - [8.2 The Three Complementary Test Modes](#82-the-three-complementary-test-modes)
  - [8.3 Vision-Sensitivity Sanity Check](#83-vision-sensitivity-sanity-check)
- [9. Web UI Rollout, Chunk Timing & Runtime Lessons](#9-web-ui-rollout-chunk-timing--runtime-lessons)
  - [9.1 Dry-Run → Supervised Live Rollout](#91-dry-run--supervised-live-rollout)
  - [9.2 Lesson 1: Align Async Action Chunks to Their Observation](#92-lesson-1-align-async-action-chunks-to-their-observation)
  - [9.3 Lesson 2: Short Replanning Horizons Discard Motion](#93-lesson-2-short-replanning-horizons-discard-motion)
  - [9.4 Lesson 3: Continuous Policy Gripper Overshoot](#94-lesson-3-continuous-policy-gripper-overshoot)
  - [9.5 Lesson 4: Clean `Stop VLA` vs. Emergency Stop Latch & Restart Pose Sync](#95-lesson-4-clean-stop-vla-vs-emergency-stop-latch--restart-pose-sync)
- [10. Troubleshooting & Diagnostic Playbook](#10-troubleshooting--diagnostic-playbook)
- [11. Blueprint Checklist for Building Your Own Robot Arm](#11-blueprint-checklist-for-building-your-own-robot-arm)
- [12. Tests & Verification](#12-tests--verification)

---

## 1. System Overview & Core Design Rules

```text
Physical Robot (TCP :10003 + UVC /dev/video*)
   OR
Gazebo Sim Container (Sim TCP :10004 + Sim MJPEG :6082)   <-- identical contract!
   │
   ▼
Elfin5Robot  (single safety-routed driver)
   ├─ transport: protocol I/O & unit conversion
   ├─ SafetyController: bounds, per-tick joint clamp, watchdog, stop latch
   ├─ CameraStub: reconnecting RGB capture workers (V4L2 or HTTP MJPEG)
   └─ GripperStub: optional hardware callback + explicit command echo
   │
   ▼
FastAPI Server + Single Control WebSocket (/ws)
   ├─ Read-only telemetry & live MJPEG previews
   ├─ Compact sticky Operator Console UI (VLA / Recorder tabs + Gripper dock)
   ├─ Passive LeRobot episode recorder (no arm streaming)
   ├─ Manual Joint (ServoJ) / Cartesian (ServoP) controls
   └─ SmolVLAPolicyRuntime
        ├─ checkpoint & saved pre/postprocessors
        ├─ async inference worker (chunk prefetch + observation alignment)
        └─ gripper clamp/rate-limit + joint speed scaling → Elfin5Robot.send_action()
```

### Non-negotiable architectural rules
1. **The policy never talks directly to hardware.** Every action (manual, replay, or VLA) passes through one `Robot.send_action()` owning validation, slew-rate clamping, watchdog, and stop latch.
2. **One active arm controller at a time.** Never run MoveIt, the web bridge, keyboard teleop, and `lerobot-record` concurrently against the same controller.
3. **Simulator speaks the exact hardware wire contract.** Exposing Gazebo over the same TCP protocol + MJPEG streams lets you test 100% of your real bridge, safety logic, Web UI, and policy runtime off-site with zero production code forks.

---

## 2. Establish the Robot Contract First

Lock down this contract **before** writing drivers or collecting a single episode:

| Contract item | Elfin5 reference | What your custom robot must define |
| --- | --- | --- |
| **Action semantics** | **Absolute** joint target (never delta) | Explicitly pick absolute vs. delta and enforce everywhere |
| **Joint order** | `j1..j6` | Stable ordered joint names matching URDF, firmware, and dataset |
| **Joint units** | Degrees at adapter boundary (ROS converts to radians at ROS edge) | Convert once at the lowest boundary; never mix rad/deg |
| **Gripper command** | `gripper_pos_mm`, `0` closed / `140` open | Units, physical limits, and whether feedback is **measured** or **echo** |
| **State & action vector** | `float32[7] = [j1..j6, gripper_pos_mm]` | Identical feature names, order, shapes, and units across record/train/eval |
| **Cameras** | `top`, `wrist`; RGB `uint8` HWC, `480×640`, `15 FPS` | Fixed resolution, color order, mounting rigidity, and reconnect behavior |
| **Control cadence** | `15 Hz` (`ELFIN_SERVO_HZ=15`) | Sustainable by actuators, cameras, dataset writer, and policy inference |
| **Safety** | Joint limits, `~1.67°/tick` (`25°/s`) clamp, `0.1 s` watchdog, latched E-stop | Hardware-specific limits + independent physical E-stop |

> Matching vector length does **not** mean matching action semantics. A 7-DoF LIBERO vector (EEF delta + binary gripper) is completely different from 6 absolute joint degrees + gripper mm.

---

## 3. Elfin5 Implementation Map

| File | Responsibility |
| --- | --- |
| `elfin5_vla_bridge/robot/transport.py` | HansRobot ASCII TCP adapter (`ReadAcsActualPos`, `ReadPcsActualPos`, `StartServo`, `PushServoJ`/`PushServoP`, `SetRobotiq`, `GrpStop`) |
| `elfin5_vla_bridge/robot/safety.py` | Finite/range checks, per-tick joint clamp, Cartesian box, watchdog, stop latch |
| `elfin5_vla_bridge/robot/camera_stub.py` | Threaded V4L2 or HTTP MJPEG RGB workers, freshness/status, reconnect, MJPEG preview |
| `elfin5_vla_bridge/robot/gripper_stub.py` | Gripper target + optional hardware callback + explicit fake command echo |
| `elfin5_vla_bridge/robot/elfin5_robot.py` | Framework-independent robot API (`connect`, `get_observation`, `send_action`, `stop`, `disconnect`) |
| `elfin5_vla_bridge/web_test/web_recording.py` | Native LeRobot v3.0 video dataset writer for passive demonstrations |
| `elfin5_vla_bridge/web_test/vla_policy.py` | SmolVLA loader, pre/postprocessors, async worker, chunk alignment, gripper clamp/rate-limiter |
| `elfin5_vla_bridge/web_test/server.py` | FastAPI routes, single `/ws` loop, serialized `robot_io_lock`, safety gates, clean VLA stop |
| `elfin5_vla_bridge/web_test/index.html` | Compact sticky operator console (live cameras, Measured/Applied/Raw VLA diff inspector, tabbed VLA/Recorder, Gripper dock) |
| `elfin5/elfin5_ros2_gazebo/scripts/gazebo_vla_bridge.py` | Gazebo ↔ HansRobot TCP + HTTP MJPEG + `/sim/reset` bridge for off-site testing |
| `compose.sim.yaml` / `.env.sim.example` | Isolated Docker Gazebo simulation stack (`noVNC :6080`, Sim TCP `:10004`, Sim HTTP `:6082`) |
| `scripts/merge_elfin5_datasets.py` | Merge same-task recording roots without mutating sources |
| `scripts/clean_elfin5_dataset.py` | Drop aborted short episodes, trim start/end stillness, compress mid-episode idle pauses |
| `scripts/inspect_elfin5_dataset.py` | Validate finalized dataset FPS, schema, videos, and statistics |
| `scripts/train_smolvla.sh` | Dataset check, VRAM-aware batch sizing (`bs` up to `64`), GPU image transforms, `SAVE_FREQ` |
| `scripts/eval_vla_sim.py` | Automated `offline`, `hybrid`, and `closed-loop` SmolVLA evaluation + Gazebo execution |
| `scripts/dataset_camera_server.py` | Streams recorded LeRobot episode frames on `:6083` for interactive hybrid Web UI testing |
| `scripts/replay_episode.py` | 15 Hz safety-clamped episode replay (physical robot or localhost Gazebo with `--sim-reset-url`) |

---

## 4. Build the Hardware Adapter in Safe Layers

### 4.1 Transport
Wrap your controller or MCU protocol (TCP, CAN, USB-Serial, Dynamixel, EtherCAT) in one serialized transport class:
1. Perform read-only health/status checks on `connect()`—never enable motor torque on connect.
2. Serialize request/response traffic with a lock; attach the operation name to every protocol error.
3. Enforce explicit units at every method signature (e.g. `read_joint_positions_deg`, `push_servo_j`).
4. Keep UI, ROS, and policy logic completely out of the transport.

### 4.2 Robot API & Safety Controller
Expose one clean robot object (`connect`, `get_telemetry`, `get_observation`, `state_vector`, `start_streaming`, `send_action`, `stream_tick`, `stop`, `disconnect`):
- **Re-anchor on every stream start:** `_start_joint_stream()` and `_start_cartesian_stream()` both re-read live measured robot state and call `safety.initialize(...)` before enabling streaming. Never reuse a stale pre-stop `_last_action` after a stop or manual pendant jog.
- **Separate clean stop from emergency latch:** `stop(latch=False)` issues an immediate stop (`GrpStop`) and ends streaming cleanly; `stop(latch=True)` also latches `estop_latched = True` for emergency stops, watchdog timeouts, WebSocket drops, or transport failures.
- **Non-realtime disclaimer:** A Python web server over TCP/USB is not a safety-rated protective function; always pair software limits with a physical hardware E-stop.

### 4.3 Camera Adapter
- Run one background capture thread per camera, keeping only the latest timestamped RGB `uint8` HWC frame.
- Auto-reconnect on USB hiccups without tearing down robot control.
- Pass source strings directly to `cv2.VideoCapture(source)` so the **exact same `CameraStub`** seamlessly reads either local V4L2 devices (`/dev/video0`, `/dev/video2`) or remote/sim HTTP MJPEG streams (`http://127.0.0.1:6082/top.mjpg`).
- Verify physical camera mapping (`top` vs. `wrist`) visually on every hardware reconnect—generic UVC cameras can renumber across reboots.

### 4.4 Gripper Adapter: Command Echo vs. Measured Feedback
- Elfin5's Robotiq TCP interface does not stream measured finger position, so `GripperStub` records the **command echo** (`target_mm`). Never label a command echo as measured sensor feedback.
- **Design tip for your custom robot arm:** Pick a gripper/servo that returns **actual measured aperture** (e.g. Dynamixel / Feetech / Hall encoder) and optionally motor current/load. Real measured gripper state eliminates starting-pose ambiguity and helps VLAs detect successful grasps!

---

## 5. Environment & Configuration

Two isolated `uv` projects keep lightweight host tools separate from PyTorch/LeRobot:
- Root environment (`uv sync`): host `elfin` CLI, FastAPI server without LeRobot, unit tests.
- LeRobot environment (`uv sync --project lerobot_robot_elfin5 --python 3.12`): PyTorch, `lerobot[core_scripts,smolvla]`, dataset tools, training, and Web UI policy rollout.

`Elfin5Robot.from_env()` loads `.env` automatically; shell exports override `.env`:

```dotenv
ELFIN_TCP_ROBOT_IP=192.168.1.63      # 127.0.0.1 for Gazebo sim
ELFIN_TCP_ROBOT_PORT=10003           # 10004 for Gazebo sim
ELFIN_TCP_ROBOT_ID=0
ELFIN_SERVO_HZ=15
ELFIN_SERVO_MAX_STEP_DEG=1.0         # reference at 25 Hz -> ~1.67 deg/tick at 15 Hz
ELFIN_SERVO_WATCHDOG_SEC=0.1         # 0.5 recommended in Gazebo sim
ELFIN_SERVO_ALLOW_MOTION=false       # explicit opt-in for arm motion
ELFIN_SERVO_ALLOW_GRIPPER=false      # explicit opt-in for gripper commands
ELFIN_CAMERA_WRIST_DEVICE=/dev/video0
ELFIN_CAMERA_TOP_DEVICE=/dev/video2
ELFIN_WEB_HOST=0.0.0.0               # LAN/Tailscale access; set 127.0.0.1 for loopback only
ELFIN_WEB_PORT=8080
```

> The web UI has no authentication—only bind `0.0.0.0` on a trusted LAN or Tailscale tailnet.

---

## 6. Record, Merge, Clean & Validate Demonstrations

### 6.1 Passive Web Recording & Teleop Recording
- **Passive Web UI recording**: Start the server in the LeRobot venv with `ELFIN_SERVO_ALLOW_GRIPPER=true` (no `ServoJ`). Enable gripper-only mode, enter a consistent task instruction, move the arm with the teach pendant + web gripper slider, click **Stop + save** per episode, then **Finish dataset**.
- **Active teleop recording**: `lerobot-record` with `elfin5` + `elfin5_keyboard` (see [elfin5_vla_bridge/README.md](../elfin5_vla_bridge/README.md)).
- **Teleop ergonomics matter for VLA quality:** Teach-pendant jogging naturally creates multi-second pauses whenever you switch axes or click the gripper slider. On a custom arm, a **leader arm, SpaceMouse, or gamepad** produces smoother, pause-free trajectories that train dramatically better.

### 6.2 Dataset Contract
```text
fps: 15
observation.state:        float32[7] = [j1..j6 degrees, gripper_pos_mm]
action:                   float32[7] = [j1..j6 absolute targets, gripper_pos_mm]
observation.images.top:   RGB video, 480x640x3  --> renamed to observation.images.camera1
observation.images.wrist: RGB video, 480x640x3  --> renamed to observation.images.camera2
```
Never manually normalize vectors before saving—LeRobot computes and saves `MEAN_STD` dataset statistics inside the trained checkpoint's pre/postprocessors.

### 6.3 The 3-Step Pipeline: Merge → Clean (Idle Compression) → Inspect

**Why cleaning is critical (real Elfin5 post-mortem):**
Our initial merged dataset (`data/elfin5-yellow-merged`, 53 episodes / 25,887 frames) caused trained SmolVLA models to **stall and shake in place** in both real life and Gazebo. Quantitative inspection revealed:
- **50.3%** of all frames had `max |action - state| < 0.01°` (completely still).
- Median initial pause before moving `> 1°` was **51 frames (`3.4 s`)**—longer than SmolVLA's entire 50-step (`3.33 s`) action chunk!
- **5 aborted short episodes** (`34–129` frames) were mixed into training.
- As a result, copying `observation.state` gave low training MSE, and zeroing both cameras only changed predictions by `~0.6°`.

Running `scripts/clean_elfin5_dataset.py` (without modifying source data) dropped the 5 aborted episodes, trimmed leading/trailing stillness, collapsed mid-episode pauses (`< 0.05°` arm move & `< 1 mm` gripper change) to 1 frame, and re-paired `action` with the next kept frame:
- **Result (`data/elfin5-yellow-cleaned`)**: `48` clean episodes, `14,005` frames, idle frames cut **`50.3% → 8.9%`**, median start pause **`3.4 s → 0.4 s`**, max joint step **`1.092°/tick`** (smooth, safely under the `1.67°/tick` cap).

Run all three steps in order before training:

```sh
# 1. Merge same-task recording sessions (never modifies sources)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/merge_elfin5_datasets.py \
  --output-root "$PWD/data/elfin5-yellow-merged" \
  --repo-id local/elfin5-yellow-merged

# 2. Clean aborted episodes & compress dead pauses (--dry-run first to inspect stats)
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/clean_elfin5_dataset.py --dry-run

PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/clean_elfin5_dataset.py \
  --input-root "$PWD/data/elfin5-yellow-merged" \
  --input-repo-id local/elfin5-yellow-merged \
  --output-root "$PWD/data/elfin5-yellow-cleaned" \
  --output-repo-id local/elfin5-yellow-cleaned

# 3. Validate schema, FPS, video readability, and statistics
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/inspect_elfin5_dataset.py \
  "$PWD/data/elfin5-yellow-cleaned" \
  --repo-id local/elfin5-yellow-cleaned
```

---

## 7. Train a SmolVLA Policy

### 7.1 CUDA Training, Batch Scaling & Intermediate Checkpoints
[scripts/train_smolvla.sh](../scripts/train_smolvla.sh) automatically selects `data/elfin5-yellow-cleaned` if present, validates it, maps cameras (`top → camera1`, `wrist → camera2`), enables GPU image augmentation, and scales batch size from free VRAM (up to `batch=64, grad_accum=1` when `>= 80 GiB` is free—matching the official SmolVLA recipe).

**Critical budget rule — compare total samples & optimizer steps, not raw `--steps`:**
In LeRobot 0.7.0, `--steps` counts **micro-batches**, not optimizer updates:
- `batch=2, grad_accum=8, steps=20000` → only `2,500` optimizer updates / `40k` samples (~`2.9` epochs on 14k frames — **severely undertrained!**)
- `batch=64, grad_accum=1, steps=10000` → `10,000` full optimizer updates / `640k` samples (~`45.7` epochs), with clean flow-matching gradients!
- Because the GPU is compute-bound (~`20 samples/s` on GB10), wall-clock time scales linearly with `batch_size × steps`. Always set `SAVE_FREQ` (e.g. `2500`) on long runs so you can evaluate early checkpoints (`002500`, `005000`, `007500`, `010000`) and avoid overfitting.

```sh
# Recommended full training on high-VRAM GPU (e.g. GB10 / 80GB+):
VIRTUAL_ENV= \
DATASET_ROOT="$PWD/data/elfin5-yellow-cleaned" \
DATASET_REPO_ID="local/elfin5-yellow-cleaned" \
BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 TRAIN_STEPS=10000 SAVE_FREQ=2500 \
JOB_NAME="smolvla_cleaned_bs64_10k_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

### 7.2 Image Augmentation & ARM64 (`aarch64`) Pitfall
- Enabling image transforms (`ColorJitter`, `SharpnessJitter`, `RandomAffine`) reduces overfitting and encourages visual grounding.
- **ARM64 PyTorch pitfall:** On `aarch64` Linux (e.g. NVIDIA GB10 / Jetson), LeRobot's default `--dataset.image_transforms.backend=dataloader` runs `SharpnessJitter` (`conv2d`) on CPU and crashes with `RuntimeError: label is too far / bad err=3 in Xbyak::Error`.
- **Fix (already built into `train_smolvla.sh`):** On CUDA, automatically pass `--dataset.image_transforms.backend=gpu --dataset.image_transforms.gpu_compile=false` so all augmentations run cleanly and fast on the GPU.

### 7.3 Running Overnight in `tmux` Safely
Always run multi-hour training inside a host `tmux` session (so closing your editor/SSH/app cannot kill training), and **explicitly pass `DATASET_ROOT` and `DATASET_REPO_ID`** inside the tmux command so stale global tmux environment variables never silently point training at an old dataset:

```sh
JOB="smolvla_cleaned_bs64_10k_$(date +%Y%m%d_%H%M%S)"
LOG="outputs/train/smolvla_elfin5/${JOB}.log"
tmux new-session -d -s smolvla-train -c "$PWD" \
  "VIRTUAL_ENV= DATASET_ROOT='${PWD}/data/elfin5-yellow-cleaned' DATASET_REPO_ID='local/elfin5-yellow-cleaned' BATCH_SIZE=64 GRAD_ACCUM_STEPS=1 TRAIN_STEPS=10000 SAVE_FREQ=2500 JOB_NAME='${JOB}' PYTHONPATH='${PWD}' scripts/train_smolvla.sh full 2>&1 | tee '${LOG}'; exec bash"
```

### 7.4 LIBERO Transfer Initialization & Apple Silicon (`MPS`)
- **LIBERO transfer**: Set `PRETRAINED_PATH=lerobot/smolvla_libero` while keeping your **own robot's dataset**. Never train directly on `lerobot/libero` for a different arm/action space.
- **Apple Silicon (`MPS`)**: `train_smolvla.sh` defaults to `DEVICE=mps TRAIN_DTYPE=float32 USE_AMP=false BATCH_SIZE=1 GRAD_ACCUM_STEPS=16` (best-effort; `PYTORCH_ENABLE_MPS_FALLBACK=1` enables CPU fallback for missing MPS ops at a speed cost).

---

## 8. Off-Site Simulation & Automated Evaluation (3-Mode Pattern)

### 8.1 Zero-Modification Protocol-Shim Pattern
When you don't have physical robot access (or before risking hardware on a newly built arm), mirror your hardware's exact wire protocol inside Gazebo/MuJoCo/Isaac:
- For Elfin5, [gazebo_vla_bridge.py](../elfin5/elfin5_ros2_gazebo/scripts/gazebo_vla_bridge.py) runs inside ROS 2 Foxy Docker ([compose.sim.yaml](../compose.sim.yaml)) and exposes:
  - **Sim HansRobot TCP (`:10004`)**: `ReadDCSStatus`, `ReadRobotState`, `ReadAcsActualPos`, `ReadPcsActualPos` (URDF FK), `StartServo`, `PushServoJ`, `SetRobotiq`, `RobotiqStatus`, `GrpStop`, plus stale-state protection.
  - **Sim Cameras & Reset API (`:6082`)**: `/top.mjpg`, `/wrist.mjpg` (`640×480 @ 15 Hz`), `/status`, and `POST /sim/reset` to snap to any episode start pose cleanly.
- Point the **unmodified** host bridge/UI/scripts at sim via `.env.sim.example` (`ELFIN_TCP_ROBOT_IP=127.0.0.1`, `ELFIN_TCP_ROBOT_PORT=10004`, MJPEG camera URLs). Always use a **distinct port** (`10004` vs `10003`) so sim commands can never accidentally hit physical hardware.

### 8.2 The Three Complementary Test Modes
Be realistic about sim-to-real visual domain gap: a policy trained on real office cameras will see synthetic Gazebo renders as out-of-distribution. Use three complementary modes (see [docs/gazebo_vla_sim.md](gazebo_vla_sim.md)):

| Mode | Visual Input | Execution | What It Proves |
| --- | --- | --- | --- |
| **1. Dataset Replay** | Optional Gazebo cameras | `scripts/replay_episode.py --sim-reset-url ... --yes` | Joint signs/limits, 15 Hz timing, overruns, safety clamping, trajectory sanity |
| **2. Offline / Hybrid Eval** | **Real recorded** `top`/`wrist` frames | `scripts/eval_vla_sim.py --mode offline\|hybrid` or Web UI + `dataset_camera_server.py` (`:6083`) | Real-trained VLA accuracy on in-distribution images, chunk continuity, speed scaling, live Gazebo arm motion |
| **3. Closed-Loop Sim** | **Live Gazebo** `top`/`wrist` cameras | Web UI (`source .env.sim.example`) or `eval_vla_sim.py --mode closed-loop` | Full end-to-end UI, MJPEG freshness, async chunking, stop/restart, and recording pipeline |

> **Gripper sim tradeoff:** Start with a **kinematic 2-finger visual gripper** (zero contact explosions, crisp open/close verification). Add kinematic attach/detach via `/gazebo/set_entity_state` if you want visual pick-and-place without Gazebo Classic contact-physics headaches; reserve full contact-physics grasping for dedicated sim benchmarks.

### 8.3 Vision-Sensitivity Sanity Check
Before trusting a checkpoint on hardware, verify it is **actually using the cameras** and not just echoing `observation.state`:
- Run the policy on a held-out frame with (a) real images, (b) all-black images, and (c) images from a different stage of the task (e.g. object already grasped).
- If `mean |pred_real - pred_black|` is `< 1°` while the task requires large motion, your model has collapsed onto a proprioceptive shortcut—clean idle frames, add visual diversity/augmentation, or increase training budget before going to hardware.

---

## 9. Web UI Rollout, Chunk Timing & Runtime Lessons

### 9.1 Dry-Run → Supervised Live Rollout
1. Start the Web UI in the LeRobot environment (`0.0.0.0:8080`, accessible locally or over Tailscale).
2. Click **01 / Connect · read only**, verify fresh `top` and `wrist` previews.
3. In **04 / SmolVLA Rollout**, pick a checkpoint, confirm task text and speed settings (**VLA playback speed** & **Joint step limit**, default `50%` each; **Actions per chunk** default `30`), click **Load checkpoint**, and run **Start dry-run** first.
4. Inspect **02 / Live State & Action Inspector** (`now` measured vs. `raw` predicted vs. `applied`).
5. For supervised live hardware rollout, restart with `ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true`, check **both** top-bar safety confirmations (`Workcell + E-stop checked` & `Gripper area clear`), keep the physical E-stop in hand, and click **Enable VLA live**.

### 9.2 Lesson 1: Align Async Action Chunks to Their Observation
Prefetching a new chunk while executing the tail of the current chunk introduces ~`0.4 s` (`6` ticks at 15 Hz) of overlap. Playing action index `0` of the prefetched chunk at handoff pulls the arm backward toward the old observation, causing direction reversals and shaking.
- **Fix:** Tag every chunk with `(requested_at, requested_tick)` and skip already-elapsed indices at handoff using `max(elapsed_ticks, elapsed_wall_sec * CONTROL_HZ) * policy_speed`. Watch `skipped` (normal during prefetch) and `expired` (should be `0`; if non-zero, inference latency exceeds your chunk horizon).

### 9.3 Lesson 2: Short Replanning Horizons Discard Motion
SmolVLA outputs `chunk_size = 50` steps (`3.33 s`). When `Actions per chunk` was `16`, `vla_policy.py` discarded steps `16..49` (`drop_queued_actions()`)—which on slow-starting demos threw away the entire approaching motion (`0.65°` displacement in steps `0..15` vs. `14.64°` in steps `16..49`).
- **Fix:** Default `Actions per chunk = 30` (exact `2.0 s` horizon at 15 Hz matching `max_observation_age_sec = 2.0`), combined with idle-frame dataset cleaning so motion starts within `~0.4 s`.

### 9.4 Lesson 3: Continuous Policy Gripper Overshoot
Diffusion/flow-matching heads predict continuous floats around boundary values (e.g. `-2.4 mm` when trained on `0.0 mm` closed). Passing raw predictions directly to `SafetyController.validate_target()` triggers `SafetyError: Gripper target must be in the range 0..140 mm`.
- **Fix:** Clamp finite gripper predictions to `GRIPPER_LIMITS_MM` (`0..140 mm`) inside `SmolVLAPolicyRuntime.rate_limit_gripper()` (and in `eval_vla_sim.py` while still logging `out_of_range_gripper_predictions`). Never silence non-finite values or out-of-range arm joints!

### 9.5 Lesson 4: Clean `Stop VLA` vs. Emergency Stop Latch & Restart Pose Sync
Previously, clicking normal **Stop VLA** (`POST /api/policy/stop`) called `driver.stop(True)` (latching E-stop) and cleared `vla_active` *after* awaiting I/O—causing both a WebSocket mid-tick race (`Streaming is not enabled`) and `409 Conflict` when trying to start another VLA run.
- **Fix:** Clear `vla_active`/`vla_live` *before* awaiting `driver.stop(latch=False)` under `robot_io_lock`, re-check flags in the WebSocket loop before `send_action()`, and re-read measured joints in `_start_joint_stream()` on every restart. Keep **STOP / LATCH** (`Space` / `/api/stop`), watchdog, and errors calling `driver.stop(latch=True)`.

---

## 10. Troubleshooting & Diagnostic Playbook

| Symptom | First Check & Root Cause |
| --- | --- |
| Policy shakes in place and won't approach object (both real & sim) | Check dataset idle-frame % (`clean_elfin5_dataset.py --dry-run`), vision sensitivity (black-image diff), and `Actions per chunk` (use `30`, not `16`). |
| `POST /api/policy/start` returns `409 Conflict` after stopping | If E-stop is latched (red `STOP LATCHED` pill), click **Reset stop**. Normal **Stop VLA** no longer latches E-stop. |
| `SafetyError: Gripper target must be in the range 0..140 mm` | Raw policy predicted slightly `< 0` or `> 140 mm`; ensure actions route through `rate_limit_gripper()` / clamped eval path. |
| `POST /api/connect` returns `503` in Gazebo (`ReadPcsActualPos` error 999) | Ensure latest `gazebo_vla_bridge.py` (with URDF FK `ReadPcsActualPos`) is running inside `elfin5-gazebo-sim`. |
| Training crashes on ARM64 with `Xbyak::Error` / `label is too far` | Switch image transforms to GPU: `--dataset.image_transforms.backend=gpu --dataset.image_transforms.gpu_compile=false`. |
| `tmux` training uses wrong dataset | Your host `tmux` server may have old `DATASET_ROOT`/`DATASET_REPO_ID` exported globally—pass them explicitly inline. |
| Training finishes fast but model underfits | Check `smpl` and `epch` in logs: LeRobot `--steps` counts micro-batches (`batch=2, accum=8, steps=20k` is only `2.9` epochs!). |
| `pytest` fails with `ModuleNotFoundError: lark` | Host ROS 2 `launch_testing` plugin collided with `uv` venv—run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest`. |
| Episode stops early without clicking Stop | Control WebSocket closed (server auto-saves); inspect server logs for close code/reason and `web_recording.error`. |

---

## 11. Blueprint Checklist for Building Your Own Robot Arm

When you build your own arm later this year, follow this order—these hardware and software choices save weeks of debugging:

### Hardware choices that make VLA 10× easier
1. **Real gripper position sensor**: Use an actuator/encoder that reports **actual measured aperture** (and ideally current/load), not just command echo.
2. **Rigid, repeatable camera mounts**: Lock down a fixed overhead/scene camera and a low-mass, rigid wrist camera with clear sightlines between the fingers and zero dangling cables in frame.
3. **Continuous teleoperation input**: Plan a **leader arm**, **SpaceMouse**, or **gamepad** from Day 1 so demos are brisk and smooth instead of full of pendant pauses.
4. **Hardware safety independent of Python**: Include a physical E-stop relay cutting actuator power, mechanical/firmware joint limits, and a firmware watchdog timeout on the arm controller itself.

### Software build order
5. **Write the robot contract**: Joint order, units, absolute vs. delta semantics, ranges, gripper units, camera resolution/FPS, and control cadence (`15–30 Hz`).
6. **Build layered driver**: `transport.py` (serialized, read-only connect) → `safety.py` (bounds, slew clamp, watchdog, latch) → `robot.py` (re-anchors to live measured pose on every stream start).
7. **Build the simulator protocol shim early**: Wrap URDF + Gazebo/MuJoCo in a thin shim speaking your transport's exact wire protocol + HTTP MJPEG cameras + `/sim/reset`. Validate `replay_episode.py` and the Web UI before touching real motors.
8. **Implement reconnecting camera workers**: Separate thread per camera, RGB `uint8` HWC, monotonic timestamps, freshness status, works with both V4L2 and HTTP MJPEG.
9. **Add deterministic unit tests**: Mocked transport/cameras/gripper testing bounds, clamping, watchdog, E-stop latch vs. clean stop, chunk alignment, and gripper overshoot clamping.
10. **Record diverse, varied demonstrations**: Vary object positions, orientations, and start poses; keep `10–20%` as held-out episodes for offline evaluation.
11. **Always run Merge → Clean → Inspect**: Drop aborted episodes, trim start/end stillness, compress dead mid-episode pauses to `< 10%` idle, and verify `max_step` stays below your safety clamp.
12. **Train with real batch budget & augmentation**: Target effective batch `32–64`, `20–45` epochs, GPU image augmentation, `SAVE_FREQ` intermediate checkpoints, and persistent `tmux` sessions.
13. **Evaluate offline & in hybrid sim first**: Check per-joint MAE, chunk boundary jumps, gripper overshoot, and **vision sensitivity** (black-image / swapped-image diff) before touching hardware.
14. **Commission live hardware incrementally**: Dry-run → `50%` playback & joint step limit → supervised live with E-stop in hand → iterate on data quality (and optional future inference smoothing / temporal ensembling if flow-matching jitter remains noticeable).

---

## 12. Tests & Verification

Run all repository unit tests from the project root:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

The test suite (**73 tests** across `elfin_dev_tools`, `elfin_tcp_driver`, and `elfin5_vla_bridge`) verifies protocol parsing, read-only connect, joint/Cartesian safety limits, passive recording, dry-run isolation, live `send_action()` gating, clean `Stop VLA` restart vs. latched `STOP`, transient telemetry recovery, asynchronous chunk alignment, playback/joint speed scaling, and gripper overshoot clamping. Passing mocked tests does not certify physical safety—always commission hardware one layer at a time.
