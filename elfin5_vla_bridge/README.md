# Elfin5 ServoJ bridge

This package separates robot hardware I/O from the web test client so the same
`Elfin5Robot` can later be adapted to a LeRobot `Robot` implementation for
`lerobot-record` and SmolVLA. The current driver is a manual streaming test tool;
it does not load or run a policy.

## Install and run locally

From the repository root:

```sh
uv sync
uv run python -m elfin5_vla_bridge.web_test.server
```

Open <http://127.0.0.1:8080/>. The app binds to localhost by default. Configure
the TCP endpoint if it is not the repository default:

```sh
export ELFIN_TCP_ROBOT_IP=192.168.1.63
export ELFIN_TCP_ROBOT_PORT=10003
```

`Elfin5Robot.from_env()` loads the repository-root `.env` automatically;
variables explicitly exported in the shell take precedence.

Connecting only checks DCS and reads actual joint positions; it does not enable
servos or move. Motion is **disabled by default**. After you have independently
verified the physical workcell, pendant state, and physical E-stop, start the
server with this explicit opt-in for arm motion:

```sh
ELFIN_SERVO_ALLOW_MOTION=true uv run python -m elfin5_vla_bridge.web_test.server
```

The UI also requires checking a safety-confirmation box before it requests
`StartServo`. Servo power-on is not issued by this app: enable servos through the
teach pendant using the robot's approved procedure. The red UI stop button asks
the controller for `GrpStop` and latches a software stop. It is **not** a
certified safety function or replacement for the physical E-stop. Closing the
control WebSocket also requests a latched software stop. Keep the physical E-stop
within reach and never test unattended.

Physical Robotiq commands have a separate opt-in and remain disabled by default.
Only enable them after checking the gripper's workspace, mounting, and people or
objects near its fingers:

```sh
ELFIN_SERVO_ALLOW_GRIPPER=true uv run python -m elfin5_vla_bridge.web_test.server
```

This enables only the gripper command gate; ServoJ arm motion remains disabled
unless `ELFIN_SERVO_ALLOW_MOTION=true` is also set.

With `ELFIN_SERVO_ALLOW_GRIPPER=true`, each complete action is dispatched in
order on the same TCP session: six `PushServoJ` joint targets first, then a
`SetRobotiq` target if the gripper position changed. Repeated gripper targets do
not send duplicate commands. This preserves the `[j1..j6, gripper_mm]` action
contract for LeRobot/VLA clients. The WebSocket keeps only the latest pending
action while TCP I/O is busy, dropping stale updates rather than building a
command backlog. Slider changes are only sent through the full action vector;
when ServoJ is stopped, they are staged until the stream is enabled. The
configured speed/force default
to 250 mm/s and 10. Fake feedback is normalized to `[0, 1]` from the commanded
`0..140 mm` target immediately (after the TCP acknowledgement when hardware is
enabled); it is not sensor feedback. When the gate is disabled, slider changes
only affect the stub and cannot move physical hardware. The TCP protocol offers
no gripper stop command, so do not issue commands without a clear, supervised
workspace.

## 15 Hz keyboard/web teleop and checks

The arm loop, WebSocket target refresh, camera capture, and recording rate are
all fixed at 15 Hz. The camera images exposed to robot observations are RGB
`uint8` arrays with shape `(480, 640, 3)`. In the browser, sliders and keyboard
jogs are a stand-in for a VLA outputting the same absolute seven-value action.

Start the terminal keyboard teleoperator from the repository root:

```sh
uv run python scripts/teleop_keyboard.py
```

It requires `ELFIN_SERVO_ALLOW_MOTION=true` and asks you to type `HOLD` before
starting. Keys jog joints by 1 degree: `1/a` J1, `2/s` J2, `3/d` J3, `4/f` J4,
`5/g` J5, and `6/h` J6. These avoid LeRobot's `q`/`r`/`n` recording hotkeys.
`[` / `]` jog the gripper by 5 mm. `0` holds the latest measured pose. Space or
Escape requests a latched software stop. All targets pass through
`Elfin5Robot.send_action()` and its shared safety controller.

The web UI uses the same keys when the page body has focus; sliders remain
available for absolute targets. Its WebSocket runs at 15 Hz and keeps only the
latest pending action when TCP I/O is busy. The action panel shows the raw
`[j1, j2, j3, j4, j5, j6, gripper_pos_mm]` vector.

Read-only loop/camera check:

```sh
uv run python scripts/check_15hz_loop.py --seconds 10
```

To also exercise a stationary ServoJ hold, enable the motion gate and use
`--hold-servo`; the script asks you to type `HOLD`. To exercise the physical
gripper too, add `ELFIN_SERVO_ALLOW_GRIPPER=true` and `--exercise-gripper`; it
will ask you to type `OPEN-CLOSE`, then command 140 mm and 0 mm after stopping
the arm stream. It reports loop frequency/period, frame freshness/FPS, RGB
shape/dtype, TCP gripper acknowledgement time, and Robotiq moving status. The
gripper has no position sensor: its normalized observation state is the fake
command echo, while the seven-element `observation.state` uses raw millimetres.

## LeRobot pilot record and replay

The optional `lerobot_robot_elfin5/` plugin exposes robot type `elfin5` and
teleoperator type `elfin5_keyboard`. Use a separate Python 3.12+ LeRobot
environment, because LeRobot has its own Torch/OpenCV dependency set:

```sh
uv sync --project lerobot_robot_elfin5 --python 3.12
```

From the repository root, record one pilot episode (replace `YOUR_HF_USER`):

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
  --dataset.repo_id=YOUR_HF_USER/elfin5-pilot \
  --dataset.root=./data/elfin5-pilot \
  --dataset.fps=15 \
  --dataset.num_episodes=1 \
  --dataset.single_task="Teleoperate the Elfin5 arm and gripper" \
  --dataset.video=true \
  --display_data=true
```

Both plugin config flags and the `.env` gates are required for hardware writes.
The plugin prompts you to type `RECORD` before starting ServoJ. It registers
the scalar features in this order: `j1..j6` in degrees, then
`gripper_pos_mm` in millimetres. LeRobot packs them as 7-element float32
`observation.state` and `action` vectors without normalization. Camera keys map
to dataset features `observation.images.top` (camera1, `/dev/video2`) and
`observation.images.wrist` (camera2, `/dev/video0`), both RGB uint8
`480x640x3` at 15 FPS. Since no gripper position sensor is available, place the
physical gripper at the intended starting position (normally 0 mm/closed) before
recording; `gripper_pos_mm` in `observation.state` is the bridge's command echo,
not measured position.

Replay and validate the pilot episode at 15 Hz with safety clamping enabled:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/replay_episode.py \
  --repo-id YOUR_HF_USER/elfin5-pilot \
  --root ./data/elfin5-pilot \
  --episode 0
```

The replay script checks dataset FPS, vector lengths/finite values, and camera
frame shapes before asking you to type `REPLAY`. Each action is passed through
`Elfin5Robot.send_action()` and per-tick safety clamping. Start with one short
episode; inspect its frames and state/action alignment before collecting more.

For a trusted-network bind only, explicitly set both `ELFIN_WEB_HOST` and
`ELFIN_WEB_ALLOW_REMOTE=true`; the local app has no authentication and must not
be exposed to an untrusted network.

## Action and unit contract

`Elfin5Robot.send_action(action)` takes an **absolute target**, not a delta:

```text
[j1, j2, j3, j4, j5, j6, gripper_position_mm]
 joint angles: degrees      gripper command: millimetres (0..140)
 fake feedback: normalized position [0, 1]
```

The robot TCP `ReadAcsActualPos` and `PushServoJ` protocol values are degrees.
The existing ROS adapter converts its published `/joint_states` values to
radians, as ROS requires. The browser displays degrees and uses the same software
limits from the Elfin5 xacro / existing adapter. `SafetyController` rejects
non-finite and out-of-limit target values, then limits **each** joint change to
`ELFIN_SERVO_MAX_STEP_DEG` per stream tick. This variable is the reference clamp
at 25 Hz (default 1 degree); the 15 Hz bridge scales it to about 1.67 degrees
per tick to preserve the same 25 degrees/second cap. Set `ELFIN_SERVO_HZ=15`;
other values are rejected. Gripper commands
are absolute millimetre targets: `0` is fully closed and `140` is fully open.
The stub reports fake position feedback normalized as `target_mm / 140`
immediately for each changed command. TCP command/response latency still affects
the stream tick when the physical gripper gate is enabled. Control, teleop,
recording, and cameras are standardized at 15 Hz; `ELFIN_SERVO_HZ` must be 15.
The shared watchdog defaults to 0.1 seconds (`ELFIN_SERVO_WATCHDOG_SEC`) and latches a
software stop on stale targets. The controller's online servo mode also drops
out if it misses more than two configured update cycles.

This uses request/response TCP and a normal Python web server, not a hard
real-time loop. Do not treat the watchdog or joint limits as a safety-rated
protective system. Stay at a safe speed and workspace, inspect clearances, and
be ready to use the physical E-stop.

## Layers

- `robot/transport.py`: wraps this repository's `HansRobotTcpClient`; reads joint
  state, preflights DCS/robot state, and sends `StartServo` / `PushServoJ`.
- `robot/safety.py`: shared degree limits, absolute-target validation,
  per-tick clamping, watchdog, and software-stop latch.
- `robot/camera_stub.py`: threaded top/wrist UVC RGB capture and MJPEG preview,
  targeting 15 FPS at 640x480.
- `robot/gripper_stub.py`: 1-DoF millimetre command, serialized optional TCP
  command callback, and immediate normalized fake feedback.
- `robot/elfin5_robot.py`: transport-independent LeRobot-shaped methods:
  `connect`, `get_observation`, `send_action`, and `disconnect`.
- `web_test/`: FastAPI + WebSocket test UI. It calls only `Elfin5Robot`.

The gripper command is sent to Robotiq hardware only with the explicit
`ELFIN_SERVO_ALLOW_GRIPPER=true` opt-in. The reported normalized gripper state
is always fake, not hardware feedback. The camera layer captures the latest RGB
images in background threads and the web UI previews them as MJPEG. Its 15 FPS
value is a requested target; actual frame rate depends on camera mode and USB
bandwidth. The software joint limits are not a substitute for checking the real
robot configuration, tool, payload, installation, and workspace.

### Cameras

On the current host, `/dev/video0` and `/dev/video2` advertise video capture;
`/dev/video1` and `/dev/video3` are metadata interfaces and should not be used
for images. The defaults follow the existing wrist-first convention:

```text
wrist = /dev/video0
top/scene = /dev/video2
```

The `/dev/v4l/by-path/...video-index0` links currently point to those same
capture nodes, but the bridge defaults to the simpler `/dev/videoN` paths. Linux
may renumber them after reconnecting cameras. Both cameras report generic UVC
names, so verify their physical roles in the preview and swap them with
`ELFIN_CAMERA_WRIST_DEVICE` / `ELFIN_CAMERA_TOP_DEVICE` if needed. The process
user needs permission to open both nodes (normally membership in the
`video` group; log out and back in after changing group membership). Camera
open failures are reported in `/api/status` and retried without blocking joint
state or robot connection.

## Useful settings

| Environment variable | Default | Description |
| --- | --- | --- |
| `ELFIN_TCP_ROBOT_IP` | `192.168.1.63` | Elfin controller address |
| `ELFIN_TCP_ROBOT_PORT` | `10003` | Controller TCP port |
| `ELFIN_TCP_ROBOT_ID` | `0` | Robot index in controller protocol |
| `ELFIN_SERVO_ALLOW_MOTION` | `false` | Explicitly permit ServoJ start |
| `ELFIN_SERVO_ALLOW_GRIPPER` | `false` | Explicitly permit Robotiq TCP commands |
| `ELFIN_SERVO_HZ` | `15` | Fixed action, teleop, and recording rate |
| `ELFIN_SERVO_MAX_STEP_DEG` | `1.0 at 25 Hz` | Reference joint step, scaled for 15 Hz |
| `ELFIN_SERVO_WATCHDOG_SEC` | `0.1` | Maximum age of latest target |
| `ELFIN_WEB_HOST` | `127.0.0.1` | Local server bind address |
| `ELFIN_WEB_PORT` | `8080` | Local server port |
| `ELFIN_CAMERA_WRIST_DEVICE` | `/dev/video0` | Wrist camera V4L2 node |
| `ELFIN_CAMERA_TOP_DEVICE` | `/dev/video2` | Top/scene camera V4L2 node |

Run the unit tests with `uv run pytest elfin5_vla_bridge/tests`.
