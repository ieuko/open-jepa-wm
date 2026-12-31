#!/usr/bin/env bash
# Download and prepare 48x48 grayscale datasets for LeWorldModel benchmarks.
# Usage: bash scripts/prepare_data.sh <pusht|tworoom|reacher|cube|all>
set -euo pipefail

TARGET="${1:-}"
if [ "$TARGET" != "pusht" ] && [ "$TARGET" != "tworoom" ] && [ "$TARGET" != "reacher" ] && [ "$TARGET" != "cube" ] && [ "$TARGET" != "all" ]; then
  echo "Usage: $0 <pusht|tworoom|reacher|cube|all>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"
mkdir -p "$DATA_DIR"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

prepare_pusht() {
  local main_npz="$DATA_DIR/pusht_48x48_gray.npz"
  local ood_npz="$DATA_DIR/pusht_ood_eval.npz"
  if [ ! -f "$main_npz" ]; then
    echo "=== Downloading PushT dataset ==="
    python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='quentinll/lewm-pusht', filename='pusht_expert_train.h5.zst', repo_type='dataset', local_dir='$DATA_DIR')
"
    zstd -d -f "$DATA_DIR/pusht_expert_train.h5.zst" -o "$DATA_DIR/pusht_expert_train.h5"
    rm -f "$DATA_DIR/pusht_expert_train.h5.zst"
    python3 -m jepa_wm.data.prepare_pusht convert \
      --h5 "$DATA_DIR/pusht_expert_train.h5" \
      --out "$main_npz" \
      --img-size 48 \
      --seed 42
    rm -f "$DATA_DIR/pusht_expert_train.h5"
  fi
  if [ ! -f "$ood_npz" ]; then
    echo "=== Generating PushT OOD evaluation episodes ==="
    python3 -m jepa_wm.data.prepare_pusht generate-ood \
      --out "$ood_npz" \
      --num-episodes 256 \
      --ep-len 60 \
      --img-size 48 \
      --seed 12345
  fi
}

prepare_tworoom() {
  local main_npz="$DATA_DIR/tworoom_48x48_gray.npz"
  local ood_npz="$DATA_DIR/tworoom_ood_eval.npz"
  if [ ! -f "$main_npz" ]; then
    echo "=== Downloading TwoRoom dataset ==="
    python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='quentinll/lewm-tworooms', filename='tworoom.tar.zst', repo_type='dataset', local_dir='$DATA_DIR')
"
    tar --zstd --no-same-owner --no-same-permissions -xf "$DATA_DIR/tworoom.tar.zst" -C "$DATA_DIR"
    rm -f "$DATA_DIR/tworoom.tar.zst"
    python3 -m jepa_wm.data.prepare_tworoom convert \
      --h5 "$DATA_DIR/tworoom.h5" \
      --out "$main_npz" \
      --img-size 48 \
      --seed 42
    rm -f "$DATA_DIR/tworoom.h5"
  fi
  if [ ! -f "$ood_npz" ]; then
    echo "=== Generating TwoRoom OOD evaluation episodes ==="
    python3 -m jepa_wm.data.prepare_tworoom generate-ood \
      --out "$ood_npz" \
      --num-episodes 256 \
      --ep-len 60 \
      --img-size 48 \
      --seed 12345
  fi
}

prepare_streamed_env() {
  local env_tag="$1"
  local hf_url="$2"
  local h5_pattern="$3"
  local prep_mod="$4"
  local main_npz="$DATA_DIR/${env_tag}_48x48_gray.npz"
  local ood_npz="$DATA_DIR/${env_tag}_ood_eval.npz"

  if [ ! -f "$main_npz" ]; then
    echo "=== Downloading and converting ${env_tag} dataset ==="
    curl -fSL --no-progress-meter --retry 5 --retry-delay 5 "$hf_url" \
      | tar --zstd --no-same-owner --no-same-permissions -xf - -C "$DATA_DIR"
    local h5_file
    h5_file="$(find "$DATA_DIR" -maxdepth 3 -type f -name "$h5_pattern" | head -n1 || true)"
    if [ -z "$h5_file" ] || [ ! -f "$h5_file" ]; then
      echo "ERROR: Could not locate extracted HDF5 matching '$h5_pattern' under $DATA_DIR" >&2
      exit 1
    fi
    python3 -m "$prep_mod" convert \
      --h5 "$h5_file" \
      --out "$main_npz" \
      --img-size 48 \
      --seed 42
    rm -f "$h5_file"
  fi

  if [ ! -f "$ood_npz" ]; then
    echo "=== Generating ${env_tag} OOD evaluation episodes ==="
    python3 -m "$prep_mod" generate-ood \
      --out "$ood_npz" \
      --num-episodes 256 \
      --ep-len 60 \
      --img-size 48 \
      --seed 12345
  fi
}

if [ "$TARGET" = "pusht" ] || [ "$TARGET" = "all" ]; then
  prepare_pusht
fi
if [ "$TARGET" = "tworoom" ] || [ "$TARGET" = "all" ]; then
  prepare_tworoom
fi
if [ "$TARGET" = "reacher" ] || [ "$TARGET" = "all" ]; then
  prepare_streamed_env \
    "reacher" \
    "https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/main/reacher.tar.zst" \
    "*reacher*.h5" \
    "jepa_wm.data.prepare_reacher"
fi
if [ "$TARGET" = "cube" ] || [ "$TARGET" = "all" ]; then
  prepare_streamed_env \
    "cube" \
    "https://huggingface.co/datasets/quentinll/lewm-cube/resolve/main/cube_single_expert.tar.zst" \
    "*cube*.h5" \
    "jepa_wm.data.prepare_cube"
fi

echo "=== Dataset preparation complete ==="
ls -lh "$DATA_DIR"/*.npz
