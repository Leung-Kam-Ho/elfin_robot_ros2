#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROFILE="${1:-smoke}"
PRETRAINED_PATH="${PRETRAINED_PATH:-lerobot/smolvla_base}"
case "$PROFILE" in
  smoke) DEFAULT_STEPS=5000 ;;
  full) DEFAULT_STEPS=20000 ;;
  *) echo "Usage: $0 [smoke|full]" >&2; exit 2 ;;
esac

if [[ -z "${DATASET_ROOT:-}" ]]; then
  DATASET_ROOT=""
  if [[ -d "$ROOT_DIR/data/elfin5-yellow-cleaned/meta/episodes" ]]; then
    DATASET_ROOT="$ROOT_DIR/data/elfin5-yellow-cleaned"
  elif [[ -d "$ROOT_DIR/data/elfin5-yellow-merged/meta/episodes" ]]; then
    DATASET_ROOT="$ROOT_DIR/data/elfin5-yellow-merged"
  fi
  for candidate in "$ROOT_DIR"/data/web-recordings/*; do
    if [[ -z "$DATASET_ROOT" && -d "$candidate/meta/episodes" && -f "$candidate/meta/info.json" ]]; then
      DATASET_ROOT="$candidate"
    fi
  done
  if [[ -z "$DATASET_ROOT" && -d "$ROOT_DIR/data/elfin5-pilot/meta/episodes" ]]; then
    DATASET_ROOT="$ROOT_DIR/data/elfin5-pilot"
  fi
fi
if [[ -z "${DATASET_ROOT:-}" || ! -d "$DATASET_ROOT" ]]; then
  echo "Set DATASET_ROOT to a finalized Elfin5 LeRobot dataset directory." >&2
  exit 2
fi
DATASET_ROOT="$(realpath "$DATASET_ROOT")"

if [[ -z "${DATASET_REPO_ID:-}" ]]; then
  dataset_name="$(basename "$DATASET_ROOT")"
  if [[ "$DATASET_ROOT" == */data/web-recordings/* ]]; then
    DATASET_REPO_ID="local/elfin5-web-${dataset_name}"
  elif [[ "$dataset_name" == "elfin5-yellow-cleaned" ]]; then
    DATASET_REPO_ID="local/elfin5-yellow-cleaned"
  elif [[ "$dataset_name" == "elfin5-yellow-merged" ]]; then
    DATASET_REPO_ID="local/elfin5-yellow-merged"
  elif [[ "$dataset_name" == "elfin5-pilot" ]]; then
    DATASET_REPO_ID="local/elfin5-pilot"
  else
    echo "Set DATASET_REPO_ID for this dataset root (example: local/my-elfin5-data)." >&2
    exit 2
  fi
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
uv run --project lerobot_robot_elfin5 python scripts/inspect_elfin5_dataset.py \
  "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID"

read -r AUTO_DEVICE AUTO_DTYPE AUTO_BATCH AUTO_ACCUM AUTO_AMP < <(
  uv run --project lerobot_robot_elfin5 python - <<'PY'
import torch

if torch.cuda.is_available():
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gib = free_bytes / (1024 ** 3)
    if free_gib >= 80:
        batch, accum = 64, 1
    elif free_gib >= 50:
        batch, accum = 32, 1
    elif free_gib >= 36:
        batch, accum = 16, 1
    elif free_gib >= 32:
        batch, accum = 8, 2
    elif free_gib >= 20:
        batch, accum = 4, 4
    elif free_gib >= 12:
        batch, accum = 2, 8
    else:
        batch, accum = 1, 16
    bf16 = torch.cuda.is_bf16_supported()
    print("cuda", "bfloat16" if bf16 else "float16", batch, accum, "true")
else:
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        # MPS memory is shared with macOS and its support for mixed precision
        # varies; start conservatively and let users override batch settings.
        print("mps float32 1 16 false")
    else:
        print("cpu float32 2 8 false")
PY
)

STEPS="${TRAIN_STEPS:-$DEFAULT_STEPS}"
SAVE_FREQ="${SAVE_FREQ:-$STEPS}"
BATCH_SIZE="${BATCH_SIZE:-$AUTO_BATCH}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-$AUTO_ACCUM}"
DEVICE="${DEVICE:-$AUTO_DEVICE}"
TRAIN_DTYPE="${TRAIN_DTYPE:-$AUTO_DTYPE}"
USE_AMP="${USE_AMP:-$AUTO_AMP}"
IMAGE_TRANSFORMS="${IMAGE_TRANSFORMS:-true}"
if [[ -z "${IMAGE_TRANSFORMS_BACKEND:-}" ]]; then
  if [[ "$DEVICE" == "cuda" ]]; then
    IMAGE_TRANSFORMS_BACKEND="gpu"
  else
    IMAGE_TRANSFORMS_BACKEND="dataloader"
  fi
fi
IMAGE_TRANSFORMS_GPU_COMPILE="${IMAGE_TRANSFORMS_GPU_COMPILE:-false}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
JOB_NAME="${JOB_NAME:-${PROFILE}_${TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/train/smolvla_elfin5/$JOB_NAME}"

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Output directory already exists: $OUTPUT_DIR" >&2
  echo "Choose a fresh JOB_NAME or OUTPUT_DIR; LeRobot will create the run directory." >&2
  exit 2
fi
mkdir -p "$(dirname "$OUTPUT_DIR")"
echo "Training profile: $PROFILE"
echo "Dataset: $DATASET_REPO_ID ($DATASET_ROOT)"
echo "Device/dtype: $DEVICE / $TRAIN_DTYPE; batch=$BATCH_SIZE; gradient accumulation=$GRAD_ACCUM_STEPS; image_transforms=$IMAGE_TRANSFORMS ($IMAGE_TRANSFORMS_BACKEND)"
echo "Starting checkpoint: $PRETRAINED_PATH"
echo "Steps: $STEPS (save every $SAVE_FREQ); output: $OUTPUT_DIR"
if [[ "$DEVICE" == "mps" ]]; then
  echo "MPS is best-effort; using conservative float32 settings unless overridden."
fi

PYTHONPATH="$PYTHONPATH" uv run --project lerobot_robot_elfin5 lerobot-train \
  --policy.type=smolvla \
  --policy.pretrained_path="$PRETRAINED_PATH" \
  --policy.device="$DEVICE" \
  --policy.dtype="$TRAIN_DTYPE" \
  --policy.use_amp="$USE_AMP" \
  --policy.push_to_hub=false \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable="$IMAGE_TRANSFORMS" \
  --dataset.image_transforms.backend="$IMAGE_TRANSFORMS_BACKEND" \
  --dataset.image_transforms.gpu_compile="$IMAGE_TRANSFORMS_GPU_COMPILE" \
  --rename_map='{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' \
  --batch_size="$BATCH_SIZE" \
  --accelerator.gradient_accumulation.steps="$GRAD_ACCUM_STEPS" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --num_workers="${NUM_WORKERS:-4}" \
  --eval_steps=0 \
  --env_eval_freq=0 \
  --save_checkpoint=true

echo "Training finished. Loadable checkpoint: $OUTPUT_DIR/checkpoints/last/pretrained_model"
