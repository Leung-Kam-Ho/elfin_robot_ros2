# MuJoCo Synthetic Data Generation for Elfin5 (LeRobot v3.0 & SmolVLA)

This setup provides a physically calibrated **MuJoCo** digital twin of your Elfin5 + Robotiq 2F-140 tabletop workspace (`mujoco_sim/`) and a scripted synthetic dataset generator (`scripts/generate_mujoco_dataset.py`) that outputs native **LeRobot v3.0** datasets directly compatible with `data/elfin5-yellow-merged`, `scripts/merge_elfin5_datasets.py`, and `scripts/train_smolvla.sh`.

<p align="center">
  <img src="images/mujoco_sim_preview.png" alt="Elfin5 MuJoCo Scene Preview (Visual and Collision Layers)" width="90%" />
</p>

## What's Modeled

- **Robot (`mujoco_sim/scene_builder.py`)**: Exact Elfin5 URDF joint kinematics, link inertias, and real STL visual meshes (`elfin_description/meshes/elfin5/`), paired with an articulated **Robotiq 2F-140** parallel gripper (`0–140 mm`) with high-friction (`condim=4`) rubber grasping pads and force-limited position servos (`implicitfast` integrator, elliptic friction cones, `1/450 s` timestep = exactly 30 substeps per `15 Hz` frame).
- **Workspace & Dynamic Object**: Black worktable, textured blue iFixit project mat with raised black parts tray, textured white Rhodia notepad target, and a movable `<freejoint/>` yellow rubber duck (~48 g) that physically settles, grasps, lifts, and rests on the paper.
- **Calibrated Cameras (`640×480 @ 15 Hz`)**: Overhead/side `top` camera and end-effector `wrist` camera matched to the viewpoints of your real Elfin5 recordings, rendered offscreen via GPU EGL (`MUJOCO_GL=egl`).
- **Physics-Verified Expert (`mujoco_sim/ik_solver.py`, `mujoco_sim/expert_policy.py`)**: 6-DoF MuJoCo Jacobian IK + smooth minimum-jerk joint interpolation. Every episode is verified after release and settle (clean lift `>= 5.5 cm`, resting stably inside the white paper footprint); failed attempts are automatically discarded and retried.
- **Domain Randomization**: Randomizes duck `(x, y, yaw, scale, mass)`, arm starting pose, paper pose/yaw, pick/place timing, camera pose/FOV jitter, lighting direction/intensity, and surface color tints.

---

## 1. Live Interactive Web Viewer & Scene Preview

### Live Browser Viewer (Works Directly Over LAN / Tailscale)
Stream the live physics loop (`orbit` 3D drag-to-rotate view + `top` + `wrist` VLA cameras) over plain HTTP:

```sh
MUJOCO_GL=egl uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/web_viewer.py --host 0.0.0.0 --port 8090
```

Open `http://<host-ip>:8090/` in any browser on your network.

### Full MuJoCo Studio WebViewer (Filament PBR + Dear ImGui)
For full native MuJoCo Studio controls (requires `localhost` or an SSH tunnel `ssh -L 8091:localhost:8091 <user>@<host>`):

```sh
uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/studio_viewer.py --port 8091
```

### Static `2×2` Visual + Collision Contact Sheet

Generate a `2×2` visual + collision-overlay contact sheet (`top` and `wrist` cameras):

```sh
MUJOCO_GL=egl PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python mujoco_sim/preview.py \
  --out outputs/mujoco_preview.png
```

Pass `--domain-rand --seed 7` to inspect randomized lighting/poses.

---

## 2. Generate Synthetic LeRobot v3.0 Episodes

Generate 100 physics-verified synthetic episodes at 15 Hz (~6 seconds per episode including SVT-AV1 video encoding):

```sh
MUJOCO_GL=egl PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  --with mujoco --with scipy \
  python scripts/generate_mujoco_dataset.py \
  --episodes 100 \
  --root ./data/elfin5-mujoco-synth \
  --repo-id local/elfin5-mujoco-synth \
  --seed 42
```

Useful flags:
- `--no-domain-rand`: Keep canonical lighting, colors, duck scale, and camera poses (still randomizes duck/arm/place positions).
- `--gripper-obs-mode {commanded,measured}`: Defaults to `commanded` to match the physical Elfin5 TCP bridge (which reports last commanded gripper target); switch to `measured` if you enable real gripper feedback.
- `--overwrite`: Replace an existing output folder.

Validate the generated dataset with the standard Elfin5 schema checker:

```sh
uv run --project lerobot_robot_elfin5 python scripts/inspect_elfin5_dataset.py \
  ./data/elfin5-mujoco-synth --repo-id local/elfin5-mujoco-synth
```

---

## 3. Sim + Real Co-Training with SmolVLA (Recommended)

Because VLAs rely heavily on RGB appearance, **co-training** your real episodes (`data/elfin5-yellow-merged`) together with randomized MuJoCo synthetic episodes gives the strongest sim-to-real transfer: real footage anchors visual appearance while MuJoCo demos teach broad spatial generalization.

### Step A: Merge Real + Synthetic Datasets

```sh
uv run --project lerobot_robot_elfin5 python scripts/merge_elfin5_datasets.py \
  ./data/elfin5-yellow-merged ./data/elfin5-mujoco-synth \
  --output-root ./data/elfin5-yellow-cotrain \
  --repo-id local/elfin5-yellow-cotrain
```

### Step B: Train SmolVLA

```sh
DATASET_ROOT=./data/elfin5-yellow-cotrain \
DATASET_REPO_ID=local/elfin5-yellow-cotrain \
./scripts/train_smolvla.sh full
```

Or train on pure MuJoCo synthetic data first (`smoke` = 5,000 steps) to test policy learning before mixing real data:

```sh
DATASET_ROOT=./data/elfin5-mujoco-synth \
DATASET_REPO_ID=local/elfin5-mujoco-synth \
./scripts/train_smolvla.sh smoke
```

---

## 4. Pre-Hardware Check

After training, you can still evaluate checkpoints safely in Gazebo hybrid mode (`docs/gazebo_vla_sim.md`) or replay synthetic episodes before running on the physical Elfin5 arm.
