# SmolVLA: Elfin observation and dry run

This is a **read-only starting point**, not autonomous control. No motion or
gripper commands are sent. The base checkpoint has not been trained for this
Elfin arm: its outputs have unknown action semantics and must not be sent to a
robot. The inference integration is experimental and has not been verified
against the real model on this machine.

## Start the sources

Start the existing joint-state API (see [the project README](../README.md)) and
check `http://localhost:5001/api/joint-state` reports a fresh state. Start the
camera server on the host in another terminal:

```sh
uv run python utils/camera_stream.py --devices /dev/video0 /dev/video2
```

On this machine `/dev/video0` and `/dev/video2` were the two capture nodes;
verify this after reconnecting cameras because device numbers can change. If
opening them fails, give your user access to the devices (for example join the
`video` group and log in again). Restart the camera server after updating this
repository: its snapshot responses must include frame freshness headers.

## Record a MoveIt demonstration

The adapter now publishes read-only telemetry for accepted trajectory goals,
TCP waypoint acknowledgements, unconfirmed commands, and final outcomes. The
joint API buffers it so the host recorder can save it alongside observations.
Updating these container-side components requires a rebuild and restart. **Wait
until the robot is idle**, then run:

```sh
docker compose build
docker compose up -d --force-recreate
uv run elfin health
```

The restart interrupts the ROS/MoveIt session. Do not restart during motion; use
your normal site safety procedure. This change does not enable motion or change
the existing motion/gripper gates. Before attempting a demonstration, verify
the controller, speed, work area and emergency stop through your normal process.
Restart the camera server separately if it was running before these changes.

Start the recorder **before** executing a trajectory in MoveIt:

```sh
uv run python utils/smolvla_elfin.py record \
  --task "Move the arm to the marked position" \
  --output recordings/episode_003 --duration 60 --fps 5 --capture-actions
```

Wait for `Trajectory telemetry connected`, then plan and execute the motion in
MoveIt. After execution has finished in the GUI, wait a moment for the outcome
to arrive, then press Ctrl+C. A recording stopped while a goal is active may
not include its outcome. The recorder refuses to start if a goal is already
active or the updated telemetry publisher is unavailable.

Choose a **new** directory for each episode; an existing directory is never
overwritten. Files include `metadata.json`, `frames.jsonl`, and a JPEG per
camera per sample. The expected camera order is **wrist first, scene second**:
`camera1` is wrist (snapshot 0), and `camera2` is scene (snapshot 1). Confirm
the views in the browser, and swap the device order passed to the camera server
if necessary. The role mapping is recorded in `metadata.json` and used for the
model's camera keys. Each row contains six measured joint
positions in radians, the original joint-state message and timestamps, frame
sequence and age, and acquisition duration. The recorder stops on unavailable,
invalid, or stale data (`--max-age`, default 0.5 seconds). Already recorded
samples remain on error or Ctrl+C; review them before use.

These are raw observations and, optionally, command events—not a LeRobotDataset
or a trainable demonstration dataset. There are no aligned per-frame action
labels or measured gripper state. They cannot be used directly for SmolVLA
fine-tuning. Before training, choose the action representation and units, align
command events with observations, collect gripper information if needed, and
convert the result to LeRobotDataset. Do not silently substitute joint feedback for commanded
actions. The HTTP snapshots are sampled sequentially, not hardware-synchronized;
the recorded ages and acquisition duration are only approximate freshness
information. Repeated frames, irregular sampling, camera latency, and source
clock differences must be assessed before using recordings for training.

When `--capture-actions` is present, `trajectory_events.jsonl` additionally
contains raw, ordered events from the TCP adapter:

- `goal_started`: accepted goal ID, original trajectory joint order, planned
  positions in radians and `time_from_start` values. Acceptance does not mean
  the controller was ready, that any waypoint was sent, or that motion succeeded.
- `waypoint_acknowledged`: an actual `MoveJ` or `MoveBJ` sent to the controller,
  with joint names, commanded positions in radians and send time (`sent_at_unix_ns`).
  The event timestamp (`time_unix_ns`) is after the TCP reply. An acknowledgement
  is not proof that the arm physically reached the target.
- `waypoint_unconfirmed`: the request failed; the controller may or may not have
  received it. `goal_finished` records success, cancellation or failure, plus
  the action result. Initial no-op waypoints skipped by the adapter are not sent.

The API uses a bounded in-memory event buffer and sequence checks; recording
stops on detected gaps, publisher loss, or API restart. These checks cannot
guarantee delivery in every ROS/network failure. Compare event times with the
observation timestamps, inspect `trajectory_recording_error`,
`trajectory_active_goals_at_stop`, the event count, and goal outcomes before
using an episode. Event times use the adapter's wall clock; synchronize clocks
if the recorder and container run on different machines. An empty event file or
an incomplete/failed goal is not a valid command demonstration. ROS topics
and this API are not authenticated; only use them on a trusted network.

Omitting `--capture-actions` records observations only. Earlier recordings do
not contain commands and cannot be retroactively populated from this event log.

## Experimental model dry run

LeRobot 0.7 requires Python 3.12+ and versions of NumPy and OpenCV that conflict
with this project's current environment. Install it separately, without running
`uv sync` in that environment:

```sh
uv venv .venv-smolvla --python 3.12
uv pip install --python .venv-smolvla/bin/python 'lerobot[smolvla]==0.7.0' httpx
.venv-smolvla/bin/python utils/smolvla_elfin.py dry-run \
  --task "Move the arm to the marked position" --device cpu
```

For GPU inference use `--device cuda` after verifying that your PyTorch build
supports the machine's GPU (`.venv-smolvla/bin/python -c 'import torch; print(torch.cuda.is_available())'`).
GPU wheel/driver compatibility on the GB10 is platform-specific; the commands
above have not been verified here. The first run downloads model weights and a
tokenizer from Hugging Face. The command loads checkpoint preprocessing and
postprocessing, supplies ordered six-joint state and two RGB camera frames,
prints one prediction, and exits. Checkpoint state shape and camera keys must
match this adapter. The base model's normalization and action space originate
from other robots: numerical output is **not an Elfin action**, and no motion
bridge is provided. For a fine-tuned checkpoint pass `--policy PATH_OR_HUB_ID`;
ensure its state units, joint order and camera placements match this adapter.

See the [LeRobot SmolVLA guide](https://huggingface.co/docs/lerobot/en/smolvla)
for dataset and training guidance. The repository's TCP adapter is not a
high-rate servo interface; any future execution path needs independent safety
design and validation.
