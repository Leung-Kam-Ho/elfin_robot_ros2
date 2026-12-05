# Building a VLA Bridge: Elfin5 Reference and Custom-Robot Playbook

This document records the end-to-end workflow used to connect a robot to a
vision-language-action (VLA) policy: hardware adapters, cameras and gripper,
demonstration recording, LeRobot dataset preparation, fine-tuning, inference,
safety, and troubleshooting. Use the Elfin5 implementation as a reference, not
as a set of assumptions that every robot shares.

The current web runtime supports **SmolVLA checkpoints**. Other policies need
their own loader, preprocessing, observation/action adapter, and validation; a
checkpoint for another VLA is not a drop-in replacement.

## 1. System overview

```text
Robot TCP / hardware
  └─ Elfin5Robot
       ├─ transport: protocol I/O and units
       ├─ SafetyController: validation, joint step clamp, watchdog, stop latch
       ├─ CameraStub: one reconnecting capture worker per camera
       └─ GripperStub: hardware command callback + explicitly fake command echo

Browser UI ── HTTP + one WebSocket ── FastAPI server
                                      ├─ read-only telemetry and MJPEG
                                      ├─ passive LeRobot episode recorder
                                      ├─ manual ServoJ / ServoP controls
                                      └─ SmolVLA runtime
                                           ├─ checkpoint + processors
                                           ├─ asynchronous inference worker
                                           └─ safe action dispatch through Elfin5Robot
```

Important design rule: **the policy never talks directly to the robot**. It
produces an action in the robot adapter's declared action space; a single driver
owns validation, limiting, the watchdog, and physical command dispatch. Keep
only one robot-control client active at a time.

## 2. Establish the robot contract before collecting data

Write these down before implementing a new robot adapter:

| Contract item | Elfin5 reference | What a new robot must define |
| --- | --- | --- |
| Action semantics | Absolute target, not a delta | Explicitly choose absolute or relative actions and encode it everywhere |
| Joint order | `j1..j6` | Exact stable joint order and names |
| Joint units | Degrees at this adapter boundary | Convert once at the hardware boundary; do not mix radians and degrees |
| Gripper command | `gripper_pos_mm`, 0 closed / 140 open | Units, range, command speed/force, and whether it is a target or measured value |
| State/action vector | `[j1..j6, gripper_pos_mm]`, float32, length 7 | Same feature order, shapes, names, and units in recording, training, and inference |
| Cameras | `top`, `wrist`; RGB uint8 HWC, 480×640, 15 FPS | Camera identity, color order, shape, rate, crop/resize, and reconnect behavior |
| Control cadence | 15 Hz | Choose a cadence the hardware, camera, policy, and dataset can all sustain |
| Safety | Joint ranges, step clamp, watchdog, latched stop | Hardware-specific limits and a tested fail-safe policy |

Do not assume matching vector length means matching meaning. A seven-value
LIBERO action, for example, is not automatically equivalent to six absolute
Elfin joint angles plus millimetres of gripper opening.

## 3. Elfin5 implementation map

| File | Responsibility |
| --- | --- |
| `elfin5_vla_bridge/robot/transport.py` | HansRobot TCP protocol adapter; joint/TCP reads, ServoJ/ServoP, Robotiq commands |
| `elfin5_vla_bridge/robot/safety.py` | Finite/range validation, per-tick joint clamp, Cartesian envelope, watchdog, stop latch |
| `elfin5_vla_bridge/robot/camera_stub.py` | UVC capture workers, RGB conversion, latest-frame cache, freshness/status, reconnect, MJPEG |
| `elfin5_vla_bridge/robot/gripper_stub.py` | Gripper command target and optional hardware callback; normalized **fake** echo |
| `elfin5_vla_bridge/robot/elfin5_robot.py` | Robot-facing connect/observe/action/stop API used by web, LeRobot, tests |
| `elfin5_vla_bridge/web_test/web_recording.py` | LeRobot video dataset creation and passive episode writing |
| `elfin5_vla_bridge/web_test/vla_policy.py` | SmolVLA load, processors, async inference worker, action chunking, gripper retarget limiter |
| `elfin5_vla_bridge/web_test/server.py` | FastAPI routes, one control WebSocket, recording/policy state, safety gates and logging |
| `elfin5_vla_bridge/web_test/index.html` | Operator UI, camera previews, task/checkpoint selection, dry-run/live controls |
| `scripts/merge_elfin5_datasets.py` | Validate/merge same-task datasets without mutating sources |
| `scripts/inspect_elfin5_dataset.py` | Validate finalized local dataset schema, stats, FPS and metadata |
| `scripts/train_smolvla.sh` | Dataset check, device/batch selection, SmolVLA fine-tune launcher |

The web bridge uses direct TCP to the robot and does not require the ROS 2 stack
to run. Do not run it alongside MoveIt, `lerobot-record`, another web server, or
another TCP client that can command the same controller.

## 4. Build the hardware adapter in safe layers

### 4.1 Transport

Wrap the vendor protocol in a transport layer. It should:

1. Connect and perform read-only health/state checks first.
2. Serialize request/response traffic on one session.
3. Validate response fields and report protocol errors with the operation name.
4. Keep units explicit at each method boundary.
5. Expose vendor commands without embedding UI or policy logic.

For Elfin5, `ReadAcsActualPos` and `PushServoJ` use degrees; Cartesian
`ReadPcsActualPos`/`PushServoP` use millimetres and controller degrees. ROS
`JointState` conversion to radians belongs at the ROS boundary, not inside the
VLA action vector.

### 4.2 Robot API and safety

Implement a small, framework-independent robot object. The reference methods
include `connect()`, `get_telemetry()`, `get_observation()`, `state_vector()`,
`start_streaming()`, `send_action()`, `stream_tick()`, `stop()`, and
`disconnect()`.

Elfin5 `send_action()` accepts **absolute** targets:

```text
[j1_deg, j2_deg, j3_deg, j4_deg, j5_deg, j6_deg, gripper_pos_mm]
```

The default joint ranges are J1 ±180°, J2 ±134.6°, J3 ±149.5°, J4 ±180°, J5
±146.7°, J6 ±180°. The default joint slew cap is about 1.67° per 15 Hz tick
(25°/second). The watchdog is 0.1 seconds. Gripper targets are validated in
0..140 mm but are not joint-step-clamped. These values are Elfin-specific; never
copy limits to a different arm without validating its manuals and workcell.

`send_action()` must be the one safety-routed path for policy actions. Do not let
a model call the raw transport or bypass the watchdog/stop latch. A normal Python
web server and TCP are not hard real-time or safety-rated. The software stop is
not a physical E-stop.

### 4.3 Camera adapter

The camera adapter should run capture independently from policy inference and
robot I/O. Keep only the newest frame, timestamp it, expose health/freshness, and
reopen a failed camera without bringing down the robot connection. Return a
stable format such as RGB `uint8` HWC. Verify actual physical camera identities
in the UI—the device index may not match the presumed top/wrist role.

Elfin defaults are wrist `/dev/video0`, top `/dev/video2`; this host's `/dev/video1`
and `/dev/video3` are metadata nodes, not capture streams. Override with:

```sh
ELFIN_CAMERA_WRIST_DEVICE=/dev/video0
ELFIN_CAMERA_TOP_DEVICE=/dev/video2
```

The schema is fixed at 640×480 RGB and 15 FPS. A future robot can choose a
different mode, but must update capture, recorder metadata, training features,
runtime validation, and UI together.

### 4.4 Gripper adapter: target is not feedback

The Elfin stub can call hardware only when `ELFIN_SERVO_ALLOW_GRIPPER=true`.
After a successful command it stores the target and reports a synthetic
normalized value `target_mm / 140`. That is a **command echo**, not a position
sensor, movement-complete signal, or grasp detector. The recorder stores the
millimetre command echo in `observation.state`; it does not store measured
aperture.

If the robot has an actual position sensor, expose measured position separately
from command target and record both as separate named features. Do not label an
echo as measured state. Keep a last-command/error field so rejected commands
(for example a Robotiq protocol error) are visible.

## 5. Environment and dependencies

The main web/control process can run in the repository's normal `uv` environment.
Policy loading and native LeRobot recording need the separate Python 3.12 project:

```sh
uv sync --project lerobot_robot_elfin5 --python 3.12
```

The project depends on `lerobot[core_scripts,smolvla]`, FastAPI, and Uvicorn.
`Elfin5Robot.from_env()` reads the repository-root `.env` without overriding
explicit shell exports. Relevant settings are:

```text
ELFIN_TCP_ROBOT_IP=192.168.1.63
ELFIN_TCP_ROBOT_PORT=10003
ELFIN_TCP_ROBOT_ID=0
ELFIN_SERVO_HZ=15
ELFIN_SERVO_MAX_STEP_DEG=1.0       # reference tick at 25 Hz; scaled to 15 Hz
ELFIN_SERVO_WATCHDOG_SEC=0.1
ELFIN_SERVO_ALLOW_MOTION=false     # keep false during setup/dry-run
ELFIN_SERVO_ALLOW_GRIPPER=false    # keep false unless physical gripper is intended
ELFIN_CAMERA_WRIST_DEVICE=/dev/video0
ELFIN_CAMERA_TOP_DEVICE=/dev/video2
ELFIN_WEB_HOST=127.0.0.1
ELFIN_WEB_PORT=8080
```

Remote binding is refused unless `ELFIN_WEB_ALLOW_REMOTE=true`; the UI has no
authentication, so keep it on localhost or a trusted isolated network.
Explicitly set both hardware gates to `false` during setup/dry-run and verify
`GET /api/status` reports the intended `motion_allowed` value. The repository's
example environment file may opt into arm motion; `.env` values are read by the
driver and take effect even if the Python constructor's fallback is false.

## 6. Record demonstrations

### Passive web recording

The web recorder does not start ServoJ. It samples pendant-driven joint state,
the web gripper target, and camera frames from the connected robot. Start it in
the LeRobot environment with hardware gripper control enabled, but leave arm
motion disabled unless separately needed:

```sh
ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
  uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

Then in the browser:

1. Connect read-only; verify top and wrist previews show fresh frames.
2. Confirm the gripper workspace is clear and enable gripper-only control.
3. Enter one consistent task instruction (default: `Move the yellow object from the mat to the paper`).
4. Click **Start episode**; move the arm with the teach pendant and use the web gripper if needed.
5. Click **Stop + save** after the demonstration. Repeat successful, varied episodes.
6. Click **Finish dataset** to finalize the LeRobot dataset.

Keep the browser control WebSocket connected while recording. The server samples
in that loop and automatically saves an active episode if the WebSocket closes.
Current server logs include the close code/reason, auto-save status, frame count,
and output root. A read-only telemetry error is logged and skipped; a real motion
stream still fails safe on telemetry errors. Gripper and telemetry TCP calls are
serialized to avoid overlapping requests. A `409` gripper response means a
previous command is still active; do not flood the slider with overlapping
commands.

The web recorder approximates pendant joint actions as the next measured pose;
the pendant's target stream is unavailable. Gripper values are command echoes.
Review action/state alignment before treating a dataset as a high-quality
demonstration set. A dataset recorded from a different LeRobot recorder may have
different temporal action semantics—inspect it rather than assuming it matches.
The optional `lerobot_robot_elfin5` project also exposes an `elfin5` robot type
and `elfin5_keyboard` teleoperator for the CLI `lerobot-record` workflow; its
full pilot command and X11 limitation are documented in
[`elfin5_vla_bridge/README.md`](../elfin5_vla_bridge/README.md).

### Dataset contract and validation

The Elfin5 SmolVLA dataset uses:

```text
fps: 15
observation.state: float32[7] = [j1..j6 degrees, gripper_pos_mm]
action:            float32[7] = [j1..j6 absolute targets, gripper_pos_mm]
observation.images.top:   RGB video, 480x640x3
observation.images.wrist: RGB video, 480x640x3
```

Camera names are renamed at the policy boundary:
`observation.images.top → observation.images.camera1` and
`observation.images.wrist → observation.images.camera2`. Preserve component
ordering and units. Do not normalize these vectors manually; LeRobot's saved
pre/postprocessors and dataset statistics perform normalization/unnormalization.

Validate every finalized dataset before training:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/inspect_elfin5_dataset.py "$DATASET_ROOT" \
  --repo-id "$DATASET_REPO_ID"
```

If combining same-task local roots, merge to a **new** output root. Source roots
remain untouched:

```sh
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python scripts/merge_elfin5_datasets.py \
  /path/to/source-1 /path/to/source-2 \
  --output-root "$PWD/data/my-merged-dataset" \
  --repo-id local/my-merged-dataset
```

The helper validates compatible task labels, features and FPS, and uses temporary
copies to repair a small missing trailing episode-metadata suffix only when the
stored frames/videos prove that recovery is safe. It refuses to overwrite an
existing output directory. In the Elfin5 project, the original pilot data merged
to 25 episodes / 10,887 frames; that is a pilot, not a guarantee of generalization.

Aim for diverse successful demonstrations (different object locations, starting
poses, grasp approaches, and placements). Episode diversity is more valuable
than merely increasing the number of near-identical frames. The existing guide
uses ~50 good episodes as an initial target, not a guarantee of success.

## 7. Train a policy

Set dataset identifiers and task text:

```sh
export DATASET_ROOT="$PWD/data/elfin5-yellow-merged"
export DATASET_REPO_ID="local/elfin5-yellow-merged"
export VLA_TASK="Move the yellow object from the mat to the paper"
```

The launcher defaults to `PRETRAINED_PATH=lerobot/smolvla_base` and offers a
5,000-step smoke profile and 20,000-step full profile:

```sh
JOB_NAME="smoke_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh smoke

JOB_NAME="full_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

The smoke run checks the pipeline; do not judge task performance from it. The
launcher validates the dataset, detects CUDA/MPS/CPU, chooses a conservative
micro-batch/gradient-accumulation pair, sets a fresh output directory, and saves
the final checkpoint under:

```text
outputs/train/smolvla_elfin5/<job>/checkpoints/<numeric-step>/pretrained_model
```

`outputs/` is git-ignored; keep weights, optimizer state, and rollout logs out of
normal source commits. Back up model artifacts separately if required.

### Starting from LIBERO

For a transfer experiment, use `PRETRAINED_PATH=lerobot/smolvla_libero` but keep
the **Elfin dataset** as the fine-tuning dataset:

```sh
PRETRAINED_PATH=lerobot/smolvla_libero \
JOB_NAME="libero_transfer_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

Do not train directly on `lerobot/libero` for an Elfin task. LIBERO is simulated
Franka Panda data with different state/action semantics (EEF deltas), while this
Elfin dataset uses absolute joint-degree targets and gripper millimetres. A
pretrained LIBERO checkpoint may transfer visual/task priors; it is not an Elfin
controller, and identical vector sizes do not mean identical actions. Use a
short compatibility run first, then inspect the saved feature config and test
offline/dry-run.

### Training on Apple Silicon (MPS)

The launcher detects PyTorch MPS and defaults to `float32`, batch 1, gradient
accumulation 16, AMP off. MPS kernel coverage and speed vary by PyTorch/macOS;
this is best-effort. Inference supports explicit MPS and `auto` prefers CUDA,
then MPS, then CPU. MPS inference is forced to float32 with AMP disabled.

Example:

```sh
DEVICE=mps TRAIN_DTYPE=float32 USE_AMP=false \
BATCH_SIZE=1 GRAD_ACCUM_STEPS=16 \
PRETRAINED_PATH=lerobot/smolvla_libero \
JOB_NAME="libero_mps_$(date +%Y%m%d_%H%M%S)" \
PYTHONPATH="$PWD" scripts/train_smolvla.sh full
```

`PYTORCH_ENABLE_MPS_FALLBACK=1` can route unsupported operators to CPU, often at
a substantial speed cost. It is not enabled automatically.

**Compare training budgets correctly.** In the installed LeRobot training loop,
the progress `step` counts batches/micro-batches. With batch 1 and accumulation
16, 20,000 displayed steps are about 1,250 optimizer updates; with batch 16 and
accumulation 1, they are 20,000 optimizer updates. Compare samples/sec and
optimizer updates/sec, not only the progress-bar rate. Scheduler and save
intervals also need to match the intended optimizer-update budget.

## 8. Load, dry-run, then consider live rollout

Start the web app in the LeRobot environment. Dry-run does not require the arm
motion gate:

```sh
ELFIN_SERVO_ALLOW_GRIPPER=true PYTHONPATH="$PWD" \
  uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

The UI lists numeric SmolVLA checkpoints under
`outputs/train/smolvla_elfin5/`. Select a checkpoint, verify the dataset root,
repo ID, and exact task instruction, choose CUDA/MPS/CPU/Auto, and click
**Load selected checkpoint**. Then:

1. Connect read-only and verify both cameras are fresh.
2. Start **Dry-run**. Inspect the predicted and applied action vectors while the
   arm remains stopped. Verify units and direction before physical control.
3. Check that the selected task/checkpoint are correct and no other robot client
   is active.
4. Only for a supervised hardware test, restart with both server gates enabled,
   keep a person at the robot with the physical E-stop reachable, check the
   workcell and gripper-area confirmations, and explicitly click **Enable VLA live**.

Live launch:

```sh
ELFIN_SERVO_ALLOW_MOTION=true ELFIN_SERVO_ALLOW_GRIPPER=true \
PYTHONPATH="$PWD" uv run --project lerobot_robot_elfin5 \
  python -m elfin5_vla_bridge.web_test.server
```

The app requires both environment gates and both UI confirmations. The policy
worker infers asynchronously and provides action chunks; the WebSocket applies
one action at 15 Hz through `Elfin5Robot.send_action()`. Camera freshness, stale
inference, and watchdog checks are enforced. The current SmolVLA gripper retarget
limiter is 5 mm deadband and 0.5 seconds between accepted target changes; the
robot safety layer validates 0..140 mm but does not joint-step-clamp the gripper.
Do not remove or weaken these protections to compensate for a poorly trained
policy.

Before starting dry-run or live mode, the UI offers separate **VLA playback
speed** and **Joint step limit** settings (25%, 50%, 75%, 100%; UI default 50%
each). Playback speed stretches the policy action timeline and generally
reduces replanning frequency. The joint setting scales the existing per-tick
joint-step cap down only; the original robot safety checks still run. The
WebSocket/servo loop and cameras remain at 15 Hz, and the 0.1-second watchdog
and two-second observation-age limit are not relaxed. Stop the run to change
settings. The joint setting does not reduce gripper speed or alter its existing
deadband/interval. Slower motion may reduce camera blur, but is not a guarantee
of smoothness, stability, or task success.

### Lesson learned: align asynchronous action chunks to their observation

When multiple trained policies shook instead of completing the task, an offline
review found a common rollout defect—not evidence that every model had the same
training problem. The original runtime requested a new 16-action chunk when six
actions remained in the current chunk, then played the **first** action of the
new chunk after those six actions had already been executed. That new chunk was
conditioned on the earlier observation, approximately 0.4 seconds in the past
at 15 Hz. Its first target could pull the arm back toward where it had been.
Per-tick safety clamping limits the size of a command; it does not prevent
repeated direction reversals.

Offline reproduction with recorded trajectories and a trained checkpoint found
chunk-boundary jumps of roughly 1.7–4.1 degrees on the largest joint across four
selected moving segments. This made chunk timing a strong candidate for the
observed shaking; it was not a live action trace and did not prove the defect was
the sole cause.

The runtime now tags each chunk with its request tick and monotonic request time.
At handoff and subsequent dispatch, it skips actions whose expected control
ticks have already elapsed, accounting for tick count, wall-clock delay, and
the selected playback speed. Reduced-speed playback repeats a target while the
15 Hz servo loop continues; it can prefetch and switch early to stay within the
unchanged observation-age limit.
Fully elapsed or stale chunks are discarded; the controller holds while fresh
inference is requested. The UI shows **elapsed actions skipped** and **chunks
expired**. Skips are normal during prefetch: with the default six-action
overlap, starting the next chunk around index 6 is expected. Frequent expired
chunks or long holds mean inference/control latency may exceed the chunk horizon;
inspect latency and select an appropriate chunk length rather than weakening
safety limits. Very short chunks can expire before asynchronous inference
returns.

An offline static-frame test with the trained base checkpoint confirmed chunk
handoffs began at index 6 after the initial inference warm-up. Deterministic
regression tests cover overlap, delayed inference/control, stale chunks, and
camera outages in `elfin5_vla_bridge/tests/test_vla_chunk_alignment.py`. This
fix was validated offline; it does **not** establish physical smoothness or task
success. Use dry-run and inspect a timestamped raw/applied action trace before
any supervised hardware test.

The web UI/API currently supports SmolVLA only. A different VLA needs a policy
adapter that loads its checkpoint and processors, produces the expected
observation format, and converts its action space into the robot's declared
target space before entering the same safety-routed dispatch path.

Useful API routes are `GET /api/status`, `POST /api/connect`,
`GET /api/policy/checkpoints`, `POST /api/policy/load`,
`POST /api/policy/start`, `POST /api/policy/stop`, `POST /api/policy/unload`,
`POST /api/record/start`, `POST /api/record/stop`, `POST /api/record/finish`,
and the single-client `/ws` control socket.

## 9. Troubleshooting and operational lessons

### An episode ends without clicking Stop

Recording samples are collected from the control WebSocket. If it disconnects,
the server auto-saves the active episode. Check server logs for
`Web recording auto-stopped because control WebSocket ended`, including close
code/reason, frame count, and output root. Recorder sample exceptions also log a
traceback and stop the episode. The UI/API exposes `web_recording.error`.

The robot TCP client is serialized. The web server additionally serializes
gripper transactions and telemetry reads. A transient empty/malformed joint
read while in read-only recording mode is logged and skipped; it should not kill
the WebSocket or episode. During an arm/VLA motion stream, a telemetry failure
remains fail-safe and stops the stream.

### Camera shows no frames or goes stale

Check `GET /api/status` camera device, `running`, frame count, age, and
`last_error`. Verify the capture node (not a metadata node), access permissions,
USB bandwidth, and the top/wrist physical mapping. Capture threads reconnect;
recording only begins after both cameras have produced at least one frame.

### Gripper will not open/close

Check `GET /api/status` fields `gripper.target_mm` and `gripper.last_error`.
`0` means closed, `140` open. `fake_feedback_normalized` is target/140, not
measured position. A `409` means an overlapping command was rejected. A vendor
error such as Robotiq error 1019 means the controller rejected a command, not
that the VLA safety clamp converted it. The dataset's sample actions only span
what demonstrations showed; the Elfin pilot data observed gripper targets up to
112 mm, not the full 140 mm.

### Policy output or robot motion shakes / fails the task

Stop live control. Compare the UI's raw `policy [deg/mm]` vector with `applied`:

- Raw gripper predictions remain near the current target: likely data/model
  behavior.
- Raw prediction changes but applied target does not: inspect the 5 mm / 0.5 s
  retarget limiter.
- Applied values change but the physical gripper does not: inspect hardware
  errors/acknowledgements.
- Raw joint actions oscillate: focus on demonstration consistency, task
  variation, visual setup, chunk handoff timing, and dry-run predictions before
  hardware.

When several models behave alike, inspect the **shared** recording, processor,
and control paths before retraining. In the Elfin investigation:

- The then-current merged dataset reported **53 episodes / 25,887 frames**.
  Two recent full checkpoints had saved seven-element feature configurations,
  camera rename maps, and state/action mean/std tensors matching that dataset.
  An offline check confirmed state normalization and action unnormalization;
  this made a simple radians/degrees or missing-processor mismatch unlikely for
  those checkpoints. Repeat the check for the checkpoint actually selected;
  metadata from a different run or a dataset replaced at the same path can
  differ.
- All 25,887 recorded gripper action values equaled the corresponding observation's
  gripper command echo, and approximately 97% of consecutive gripper states were
  unchanged. Joint actions were approximated from the next measured pose; about
  53% of frames had every joint action within 0.1 degrees of its observed joint
  position. Low per-frame loss can therefore reward holding or copying state.
- Do not conclude that the model can *only* copy the gripper value: in a small
  offline test at selected points before gripper transitions, later predictions
  in the action chunk often anticipated changes better than a hold baseline.
  Those points were from training episodes, not held-out success evaluation.
- The two recent full runs used batch 8, gradient accumulation 2, and 20,000
  displayed batch steps—about 10,000 optimizer updates in the installed training
  loop. Their saved configs had no held-out evaluation. A low training loss is
  not proof of generalization or physical task success.

Add varied successful episodes and held-out evaluation; more training steps
alone cannot supply missing behavior. Do not diagnose model quality by
repeatedly trying live hardware.

### Training appears faster on MPS

Compare batch size, accumulation, dtype, samples/sec, and optimizer updates/sec.
The progress bar counts batches, so a batch-1 / accumulation-16 MPS run reports
many more displayed steps per optimizer update than batch-16 / accumulation-1
CUDA. `uv`'s `VIRTUAL_ENV does not match` warning means `uv run --project` chose
the declared LeRobot environment; it is not itself a training error.

### Training saved a checkpoint but shell reports an error

If LeRobot prints `End of training` and confirms the model was saved, verify
`config.json`, `train_config.json`, and `model.safetensors` under the numeric step
checkpoint. A later Bash message such as `--rename_map: command not found` is a
shell continuation/stray-line issue after the training command; it does not undo
the saved checkpoint.

## 10. Checklist for adding another robot

1. **Write a robot contract:** joint names/order, units, absolute/delta action
   semantics, ranges, gripper range, camera features, cadence, and task text.
2. **Implement and test transport:** read-only connect, finite state reads,
   serialized request/response, useful vendor errors, and explicit disconnect.
3. **Implement robot adapter:** connect/observe/send/stop; route all live policy
   actions through one safety layer and watchdog.
4. **Implement cameras:** reconnecting workers, stable RGB format, timestamps,
   freshness/status, and tested physical camera mapping.
5. **Implement gripper honestly:** distinguish command echo from measured
   position; add a sensor feature if one exists; bound/serialize commands.
6. **Test with fakes:** mocked transport/cameras/gripper, range rejection,
   per-tick clamping, watchdog, stop latch, and no movement during connect/dry-run.
7. **Record demonstrations:** lock schema/order/task/camera mode; validate
   success and state-action timing; keep held-out episodes.
8. **Validate and merge data:** check FPS, feature names/shapes, units, task
   labels, camera videos, and episode metadata before training.
9. **Fine-tune a compatible pretrained policy:** use the robot dataset and saved
   dataset statistics; verify pretrained feature configuration, normalization,
   action space, and checkpoint files.
10. **Write a policy adapter:** observation mapping, camera rename/resize,
    preprocessing, inference/chunk handling, unnormalization, robot action
    conversion, and stale-inference behavior.
11. **Dry-run first:** compare raw, applied, and measured values. Only after
    review, test live with explicit gates, a single robot client, a clear workcell,
    supervision, and a physical E-stop.
12. **Document platform limits:** CUDA/MPS/CPU support, camera access, controller
    networking, and which hardware tests were actually completed.

## 11. Tests and verification

Run the repository tests from the project root:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest
```

The web bridge tests use fake transport/cameras and verify read-only connect,
joint/Cartesian routes, passive recording, dry-run with no ServoJ, mocked live
actions through `send_action()`, live confirmation gates, WebSocket-disconnect
recording logs, transient telemetry-read recovery, and asynchronous action-chunk
alignment. Passing mocked tests does not certify real hardware behavior;
commission one interface at a time.
