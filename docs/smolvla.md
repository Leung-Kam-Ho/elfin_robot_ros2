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

## Record observations

```sh
uv run python utils/smolvla_elfin.py record \
  --task "Move the arm to the marked position" \
  --output recordings/episode_001 --duration 30 --fps 5
```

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

These are **observations only**, not a LeRobotDataset or a trainable
demonstration dataset. There are no action labels or measured gripper state.
They cannot be used directly for SmolVLA fine-tuning. Before training, define
and record demonstration actions and gripper observations, align them with the
observations, choose the action representation and units, and convert the result
to LeRobotDataset. Do not silently substitute joint feedback for commanded
actions. The HTTP snapshots are sampled sequentially, not hardware-synchronized;
the recorded ages and acquisition duration are only approximate freshness
information. Repeated frames, irregular sampling, camera latency, and source
clock differences must be assessed before using recordings for training.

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
