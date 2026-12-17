#!/usr/bin/env bash
# Build and launch the ComfyUI container on either x86_64 (RTX PRO 6000 Blackwell) or ARM64 (DGX Spark / GB10).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$ROOT_DIR"

GPU_DEVICE="${GPU_DEVICE:-0}"
PORT="${PORT:-8188}"
IMAGE_NAME="${IMAGE_NAME:-comfyui-flux-wan-fast:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-comfyui-flux-wan-fast}"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"

if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Container $CONTAINER_NAME exists. Start it with docker start, or remove it explicitly before recreating."
  exit 1
fi
mkdir -p "$MODELS_DIR" "${ROOT_DIR}/output" "${ROOT_DIR}/input" "${ROOT_DIR}/user/default/workflows"
for workflow in "${ROOT_DIR}"/assets/workflows/*.json; do
  dest="${ROOT_DIR}/user/default/workflows/$(basename "$workflow")"
  [[ -e "$dest" ]] || cp "$workflow" "$dest"
done

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  echo "==> Building Docker image ${IMAGE_NAME} ..."
  docker build -t "$IMAGE_NAME" -f assets/Dockerfile .
fi

# On unified-memory ARM64 platforms (DGX Spark / GB10), flush clean page cache before starting
ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" && "${DROP_CACHES:-0}" == 1 ]]; then
  echo "==> Detected ARM64 (DGX Spark / Grace): flushing Linux page cache to maximize unified memory..."
  sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || true
fi



echo "==> Starting container ${CONTAINER_NAME} on GPU ${GPU_DEVICE}, port ${PORT} ..."
docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus "\"device=${GPU_DEVICE}\"" \
  --ipc host \
  --ulimit memlock=-1 \
  -p "${PORT}:8188" \
  -v "${MODELS_DIR}:/opt/ComfyUI/models" \
  -v "${ROOT_DIR}/output:/opt/ComfyUI/output" \
  -v "${ROOT_DIR}/input:/opt/ComfyUI/input" \
  -v "${ROOT_DIR}/user:/opt/ComfyUI/user" \
  "$IMAGE_NAME"

echo "==> Waiting for ComfyUI on http://127.0.0.1:${PORT} ..."
for i in {1..30}; do
  if curl --connect-timeout 2 --max-time 5 -sI "http://127.0.0.1:${PORT}" | grep -q "200 OK"; then
    echo "==> ComfyUI is READY at http://$(hostname -I | awk '{print $1}'):${PORT}"
    exit 0
  fi
  sleep 2
done

echo "WARNING: ComfyUI did not respond within 60s. Check logs with: docker logs ${CONTAINER_NAME}"
exit 1
