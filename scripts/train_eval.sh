#!/usr/bin/env bash
# Train OpenJEPA-WM (15k steps) and run 200-episode CEM + rollout probe evaluation.
# Usage: bash scripts/train_eval.sh <pusht|tworoom|reacher|cube> [seed=42]
set -euo pipefail

ENV_NAME="${1:-}"
SEED="${2:-42}"

case "$ENV_NAME" in
  pusht)
    DATA="${DATA:-data/pusht_48x48_gray.npz}"
    OOD_DATA="${OOD_DATA:-data/pusht_ood_eval.npz}"
    OUT_DIR="${OUT_DIR:-runs/pusht/seed_${SEED}}"
    ;;
  tworoom)
    DATA="${DATA:-data/tworoom_48x48_gray.npz}"
    OOD_DATA="${OOD_DATA:-data/tworoom_ood_eval.npz}"
    OUT_DIR="${OUT_DIR:-runs/tworoom/seed_${SEED}}"
    ;;
  reacher)
    DATA="${DATA:-data/reacher_48x48_gray.npz}"
    OOD_DATA="${OOD_DATA:-data/reacher_ood_eval.npz}"
    OUT_DIR="${OUT_DIR:-runs/reacher/seed_${SEED}}"
    ;;
  cube)
    DATA="${DATA:-data/cube_48x48_gray.npz}"
    OOD_DATA="${OOD_DATA:-data/cube_ood_eval.npz}"
    OUT_DIR="${OUT_DIR:-runs/ogbench_cube/seed_${SEED}}"
    ;;
  *)
    echo "Usage: $0 <pusht|tworoom|reacher|cube> [seed=42]" >&2
    exit 1
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

GPU_CACHE_ARGS=()
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)"
if [ "${VRAM_MIB:-0}" -ge 20000 ]; then
  GPU_CACHE_ARGS=(--gpu-cache)
fi

PYTHONUNBUFFERED=1 python3 -m jepa_wm.train \
  --data "$DATA" \
  --output-dir "$OUT_DIR" \
  --seed "$SEED" \
  "${GPU_CACHE_ARGS[@]}"

OOD_ARGS=()
if [ -f "$OOD_DATA" ]; then
  OOD_ARGS=(--ood-data "$OOD_DATA")
fi

PYTHONUNBUFFERED=1 python3 -m jepa_wm.eval.evaluate \
  --ckpt "$OUT_DIR/ckpt_final.pt" \
  --data "$DATA" \
  "${OOD_ARGS[@]}" \
  --out-dir "$OUT_DIR/eval" \
  --eval-split val \
  --seed 42 \
  --num-cem-tasks 200
