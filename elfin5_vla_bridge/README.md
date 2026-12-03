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
command backlog. A gripper-only UI change while ServoJ is stopped uses the same
TCP command directly. The configured speed/force default
to 250 mm/s and 10. Fake feedback is normalized to `[0, 1]` from the commanded
`0..140 mm` target immediately (after the TCP acknowledgement when hardware is
enabled); it is not sensor feedback. When the gate is disabled, slider changes
only affect the stub and cannot move physical hardware. The TCP protocol offers
no gripper stop command, so do not issue commands without a clear, supervised
workspace.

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
`ELFIN_SERVO_MAX_STEP_DEG` per stream tick (default 1 degree). Gripper commands
are absolute millimetre targets: `0` is fully closed and `140` is fully open.
The stub reports fake position feedback normalized as `target_mm / 140`
immediately for each changed command. TCP command/response latency still affects
the stream tick when the physical gripper gate is enabled. The default stream is 25 Hz; configure
`ELFIN_SERVO_HZ` from 20–30 Hz. The shared
watchdog defaults to 0.15 seconds (`ELFIN_SERVO_WATCHDOG_SEC`) and latches a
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
  targeting 30 FPS.
- `robot/gripper_stub.py`: 1-DoF millimetre command, serialized optional TCP
  command callback, and immediate normalized fake feedback.
- `robot/elfin5_robot.py`: transport-independent LeRobot-shaped methods:
  `connect`, `get_observation`, `send_action`, and `disconnect`.
- `web_test/`: FastAPI + WebSocket test UI. It calls only `Elfin5Robot`.

The gripper command is sent to Robotiq hardware only with the explicit
`ELFIN_SERVO_ALLOW_GRIPPER=true` opt-in. The reported normalized gripper state
is always fake, not hardware feedback. The camera layer captures the latest RGB
images in background threads and the web UI previews them as MJPEG. Its 30 FPS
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
| `ELFIN_SERVO_HZ` | `25` | Online update rate (20–30 Hz) |
| `ELFIN_SERVO_MAX_STEP_DEG` | `1.0` | Maximum joint change per tick |
| `ELFIN_SERVO_WATCHDOG_SEC` | `0.15` | Maximum age of latest target |
| `ELFIN_WEB_HOST` | `127.0.0.1` | Local server bind address |
| `ELFIN_WEB_PORT` | `8080` | Local server port |
| `ELFIN_CAMERA_WRIST_DEVICE` | `/dev/video0` | Wrist camera V4L2 node |
| `ELFIN_CAMERA_TOP_DEVICE` | `/dev/video2` | Top/scene camera V4L2 node |

Run the unit tests with `uv run pytest elfin5_vla_bridge/tests`.
