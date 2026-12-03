# Current Elfin setup handoff

This document records the working direction for the next session: **use the
camera stream, Docker-hosted MoveIt GUI, and the TUI for arm/gripper control**.
The SmolVLA exploration has been removed from the current source tree. No VLA
policy or autonomous motion bridge is part of this setup.

## What is running

- Docker Compose service `elfin5` runs ROS 2 Foxy, the Elfin TCP adapter,
  MoveIt/RViz, the robot console TUI, and the joint-state HTTP API.
- The desktop is at <http://localhost:6080/>.
- The joint-state API is at <http://localhost:5001/>. Check it with:

  ```sh
  uv run elfin health
  ```

- The host camera server is `utils/camera_stream.py`. It uses OpenCV to serve
  MJPEG on port `6081`; the browser page is <http://localhost:6081/>.
- The established stream ordering is **camera 0 = wrist, camera 1 = scene**.
- The ServoJ web test also has wrist and top/scene RGB previews. It reads the
  same V4L2 devices through `elfin5_vla_bridge/robot/camera_stub.py` after
  connecting to the robot.

## Resume the setup

From the repository root:

```sh
docker compose ps
docker compose up -d
uv run elfin health
```

Open <http://localhost:6080/> for the Docker desktop. MoveIt's MotionPlanning
panel is available in RViz; use it for planning and executing arm motion with
your normal safety procedure.

Start the camera server in a host terminal:

```sh
ls -l /dev/video*
uv run python utils/camera_stream.py --devices \
  /dev/v4l/by-path/platform-NVDA8000:02-usb-0:1:1.0-video-index0 \
  /dev/v4l/by-path/platform-NVDA8000:00-usb-0:1.2:1.0-video-index0
```

Those links currently resolve to `/dev/video0` (wrist) and `/dev/video2`
(scene/top), the two **capture** interfaces. `/dev/video1` and `/dev/video3`
are metadata interfaces, not image streams. The by-path links survive normal
`/dev/videoN` renumbering, but verify the preview after reconnecting or moving a
camera. Both UVC devices have generic names; swap the two paths if the physical
roles appear reversed. The process user needs permission to open the nodes
(normally membership in the host `video` group). Check both images at
<http://localhost:6081/>.

## TUI controls

The TUI is launched in the Docker desktop. Its key bindings are:

- `j` — enter six arm-joint targets in degrees and submit to MoveIt.
- `v` — set arm speed percentage.
- `g` — command gripper position in mm, optionally with speed and force.
- `t` — toggle gripper between 0 and 140 mm.
- `r` — reset the gripper.
- `s` — request cancellation of the active arm goal.
- `q` — quit the TUI.

The current `.env` has `ELFIN_TCP_ALLOW_MOTION=true` and
`ELFIN_TCP_ALLOW_GRIPPER=true`, so commands are enabled. Verify the work area,
controller status, speed, and physical emergency stop before moving. This TCP
adapter is not a hard-real-time servo controller. Do not start a container
rebuild/recreate while the robot is moving; changing its configuration or
restarting interrupts the MoveIt/TUI session.

The gripper is operated separately from MoveIt through the Robotiq service.
Its TUI display shows the **last commanded target**, not measured gripper
position; position feedback is not enabled. The software model uses a dummy
gripper link, so it does not provide collision checking for the physical
gripper or surrounding workspace.

## Current status notes

- The camera streaming script is OpenCV-based and remains in `utils/`.
- The robot controls remain the existing MoveIt/TCP adapter and TUI.
- The joint-state API and TUI are started by Docker Compose autostart.
- Camera streaming is a separate host process and must be started manually.
- The Docker Compose file currently maps host camera devices for the desktop;
  the host stream script still needs the real capture-node paths.
