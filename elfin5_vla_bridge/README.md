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
command backlog. In joint/Cartesian arm mode, slider changes are sent through
the full action vector; when the arm stream is stopped, they are staged unless
the separate gripper-only mode is enabled. The
configured speed/force default
to 250 mm/s and 10. Fake feedback is normalized to `[0, 1]` from the commanded
`0..140 mm` target immediately (after the TCP acknowledgement when hardware is
enabled); it is not sensor feedback. When the gate is disabled, slider changes
only affect the stub and cannot move physical hardware. The TCP protocol offers
no gripper stop command, so do not issue commands without a clear, supervised
workspace.

For teach-pendant arm operation, use the separate read-only gripper path: click
**Connect (read-only)**, check **Gripper area clear**, then **Enable gripper-only
control**. This does not start ServoJ/ServoP. The gripper slider sends the latest
target live at the same 15 Hz cadence as normal mode and returns after the
controller accepts each command; it does not wait for the full gripper movement
to finish. It can run while the teach pendant moves the arm; the web app itself
will not start an arm stream until gripper-only mode is disabled. Disable this
mode before starting a bridge arm stream.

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

## Manual Cartesian ServoP mode

The web UI also has a separate **Cartesian · ServoP** mode for mouse sliders
and keyboard jogs. It sends absolute controller TCP targets in this order:

```text
[X_mm, Y_mm, Z_mm, RX_deg, RY_deg, RZ_deg, gripper_pos_mm]
```

The controller's `StartServo`/`PushServoP` performs its own inverse kinematics.
`RX/RY/RZ` are the controller's orientation angles in degrees, not ROS
quaternions and not transformed to another reference frame. Cartesian safety is
anchored at the measured starting pose, limits XYZ to a local +/-50 mm box and
rotation to +/-15 degrees, and clamps each 15 Hz tick to 1 mm / 1 degree. These
are conservative jog bounds, not collision checking; inspect the workcell and
keep the physical E-stop within reach. Stop the active mode before switching
between ServoJ and ServoP.

Cartesian ServoP is a **manual control mode only**. Pilot recording/replay and
LeRobot/SmolVLA continue to use joint-space `[j1..j6 degrees,
gripper_pos_mm]`; do not record Cartesian targets as if they were the seven joint
features.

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

From the repository root, record one pilot episode locally:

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
  --dataset.single_task="Teleoperate the Elfin5 arm and gripper" \
  --dataset.video=true \
  --display_data=true
```

`--dataset.repo_id` is required even for local-only recording; `local/elfin5-pilot`
is an identifier, not a Hugging Face account. `--dataset.root` sets the local
output directory, and `--dataset.push_to_hub=false` prevents an upload. To publish
to the Hugging Face Hub instead, change `repo_id` to
`YOUR_HF_USER/elfin5-pilot`, omit `--dataset.push_to_hub=false`, and make sure
you are logged in to Hugging Face.

The LeRobot keyboard plugin uses Pynput global capture and requires an X11
session. The standalone curses teleop works in an interactive terminal; the web
UI keyboard/sliders work in the browser. The LeRobot recording command above
uses the `elfin5_keyboard` teleoperator.

### Record pendant motion and web gripper targets

The web app also has a passive LeRobot recording mode. It does **not** start
ServoJ: the teach pendant can move the arm while the web app controls the
gripper. Start the server inside the LeRobot environment so the web process can
write native LeRobot datasets:

```sh
ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
  uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

In the UI, connect read-only, confirm the gripper area is clear, enable
gripper-only control, enter the task instruction, and click **Start episode**.
Move the arm with the teach pendant and use the web gripper slider as needed.
Click **Stop and save episode** at the end; repeat for more episodes, then click
**Finish dataset**. The UI displays the local dataset directory. Samples are
collected at 15 Hz with joint-state and camera observations. Because pendant
joint setpoints are not available over this interface, each joint action is
approximated by the next measured joint pose. Gripper state/action uses the web
command echo; it is **not measured physical gripper position** because there is
no gripper position sensor. Do not treat those values as sensor feedback.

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
| `ELFIN_WEB_HOST` | `0.0.0.0` | Server bind address (set `127.0.0.1` for loopback only) |
| `ELFIN_WEB_PORT` | `8080` | Local server port |
| `ELFIN_CAMERA_WRIST_DEVICE` | `/dev/video0` | Wrist camera V4L2 node |
| `ELFIN_CAMERA_TOP_DEVICE` | `/dev/video2` | Top/scene camera V4L2 node |

Run the unit tests with `uv run pytest elfin5_vla_bridge/tests`.

## SOP: boot, teleoperate, record, replay

This procedure uses the bridge's **direct TCP** driver. Do not run Docker's
MoveIt/TCP arm controller, the web bridge, and the LeRobot recorder as competing
arm-control clients at the same time.

### 1. Check host and configuration

From the repository root, confirm camera access and capture nodes:

```sh
id -nG
ls -l /dev/video*
test -r /dev/video0 -a -w /dev/video0 && echo video0-ok
test -r /dev/video2 -a -w /dev/video2 && echo video2-ok
```

Use the capture nodes `/dev/video0` (wrist) and `/dev/video2` (top/scene), not
metadata nodes `/dev/video1` or `/dev/video3`. If access fails, add the login to
the `video` group and log out/back in. In the repository-root `.env`, verify:

```dotenv
ELFIN_TCP_ROBOT_IP=192.168.1.63
ELFIN_TCP_ROBOT_PORT=10003
ELFIN_SERVO_HZ=15
# Keep false for camera-only/read-only inspection; enable explicitly for use.
ELFIN_SERVO_ALLOW_MOTION=true
ELFIN_SERVO_ALLOW_GRIPPER=true
```

The host app reads `.env` on startup, while exported shell values override it.
Set `ELFIN_SERVO_ALLOW_GRIPPER=false` if you only want fake gripper feedback.
Servos must still be enabled from the teach pendant; this app never powers them
on. It does not move on connect.

### 2. Start the web teleop and verify cameras

```sh
uv sync
uv run python -m elfin5_vla_bridge.web_test.server
```

Open <http://127.0.0.1:8080/> and click **Connect (read-only)**. Check that the
wrist and top/scene views are live and show fresh-frame status. The action panel
is the 7-value teleop/VLA stand-in: `[j1, j2, j3, j4, j5, j6, gripper_pos_mm]`.
It uses degrees for joints and 0–140 mm for the gripper. Web keyboard jogs are
`1/a` J1, `2/s` J2, `3/d` J3, `4/f` J4, `5/g` J5, `6/h` J6, `[`/`]` gripper,
`0` measured-pose hold, and Space for software stop.

Before enabling: clear the workspace, verify the pendant and physical E-stop,
and remain at the robot. Select joint ServoJ or manual Cartesian ServoP, check
the confirmation box, and click the matching **Enable** button. The arm starts
by holding its measured pose; use small jogs for the pilot. The UI sends at 15 Hz.
Press **SOFTWARE STOP** to stop/latch, then **Reset software
stop** before starting another arm stream. The stop is not a safety-rated E-stop.

For standalone terminal keyboard teleop, stop the web server first and run:

```sh
uv run python scripts/teleop_keyboard.py
```

It asks you to type `HOLD` before streaming. Its key bindings match the web UI.
Do not run the web server and this keyboard process together; both would control
the same robot.

### 3. Run the 15 Hz health check

Read-only observation/camera test (no ServoJ commands):

```sh
uv run python scripts/check_15hz_loop.py --seconds 10
```

To test the actual ServoJ hold loop, stop the web server, set
`ELFIN_SERVO_ALLOW_MOTION=true`, and use `--hold-servo`; it prompts for `HOLD`.
To also test Robotiq open/close response, set
`ELFIN_SERVO_ALLOW_GRIPPER=true` and add `--exercise-gripper`. The script asks
for `OPEN-CLOSE`, sends 140 mm then 0 mm with the arm stopped, and reports TCP
acknowledgement plus `RobotiqStatus` busy state. There is no gripper position
sensor, so the state value in recorded observations is the commanded position,
not measured feedback.

### 4. Record one pilot episode with LeRobot

Install the optional LeRobot plugin in its own Python 3.12+ environment from the
repository root. This keeps LeRobot's Torch/OpenCV dependencies separate from
the ROS/host bridge environment:

```sh
uv sync --project lerobot_robot_elfin5 --python 3.12
```

Stop the web server and other arm-control clients. With the motion/gripper gates
set in `.env`, record one episode (replace `YOUR_HF_USER`):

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

The plugin also asks you to type `RECORD`. Its feature order is `j1..j6`
degrees, then `gripper_pos_mm` millimetres. LeRobot packs these raw values into
float32 7-element `observation.state` and `action` vectors without manual
normalization. Camera dataset keys are `observation.images.top` (camera1,
video2) and `observation.images.wrist` (camera2, video0), both RGB
`uint8 (480,640,3)` at 15 FPS. Ensure the physical gripper is at its intended
starting position (normally 0 mm/closed); the observation is a command echo.

### 5. Replay and check the pilot

After recording, replay only with the workcell clear and the motion gate enabled:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/replay_episode.py \
  --repo-id YOUR_HF_USER/elfin5-pilot \
  --root ./data/elfin5-pilot \
  --episode 0
```

The script checks dataset FPS, seven-value finite state/action vectors, camera
frame shape/dtype, and timestamp spacing before asking you to type `REPLAY`. It
replays through `Elfin5Robot.send_action()` at 15 Hz with `safety.py` clamping,
and reports overruns and the largest clamp applied. Inspect the pilot before
collecting a larger dataset or using it for SmolVLA training.
