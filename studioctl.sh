#!/usr/bin/env bash
# Unified control script to start, stop, restart, or check status of both:
#   1. The ComfyUI Docker container (:8188)
#   2. The Video Generation Studio UI (:8080)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONTAINER_NAME="${CONTAINER_NAME:-comfyui-flux-wan-fast}"
STUDIO_PORT="${STUDIO_PORT:-8080}"
COMFY_PORT="${COMFY_PORT:-8188}"
PID_FILE="${SCRIPT_DIR}/.studio-ui.pid"
LOG_FILE="${SCRIPT_DIR}/studio-ui.log"

has_systemd_service() {
  systemctl list-unit-files comfyui-studio.service 2>/dev/null | grep -q comfyui-studio.service
}

start_comfy() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "[ComfyUI] Container '${CONTAINER_NAME}' is already running on :${COMFY_PORT}."
  elif docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "[ComfyUI] Starting existing container '${CONTAINER_NAME}'..."
    if [[ "$(uname -m)" == "aarch64" ]]; then
      sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
    fi
    docker start "$CONTAINER_NAME" >/dev/null
  else
    echo "[ComfyUI] Launching new container '${CONTAINER_NAME}'..."
    DROP_CACHES=1 bash "${SCRIPT_DIR}/assets/scripts/launch-comfyui.sh"
  fi
}

stop_comfy() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "[ComfyUI] Stopping container '${CONTAINER_NAME}'..."
    docker stop "$CONTAINER_NAME" >/dev/null
  else
    echo "[ComfyUI] Container '${CONTAINER_NAME}' is not running."
  fi
}

start_ui() {
  if has_systemd_service; then
    echo "[Studio UI] Starting systemd service 'comfyui-studio.service' on :${STUDIO_PORT}..."
    sudo systemctl start comfyui-studio.service
  else
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "[Studio UI] Already running (PID $(cat "$PID_FILE")) on :${STUDIO_PORT}."
      return 0
    fi
    echo "[Studio UI] Starting background process on :${STUDIO_PORT}..."
    STUDIO_PORT="$STUDIO_PORT" COMFY_PORT="$COMFY_PORT" nohup python3 "${SCRIPT_DIR}/ui/server.py" >"$LOG_FILE" 2>&1 &
    echo $! >"$PID_FILE"
  fi
}

stop_ui() {
  if has_systemd_service; then
    echo "[Studio UI] Stopping systemd service 'comfyui-studio.service'..."
    sudo systemctl stop comfyui-studio.service
  fi
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "[Studio UI] Stopping PID ${pid}..."
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  pkill -f "${SCRIPT_DIR}/ui/server.py" 2>/dev/null || true
}

status_all() {
  local host_ip
  host_ip="$(hostname -I | awk '{print $1}')"
  echo "=================================================================="
  echo " Application Status (${host_ip})"
  echo "=================================================================="
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "  [RUNNING] ComfyUI Backend   -> http://${host_ip}:${COMFY_PORT} (container: ${CONTAINER_NAME})"
  else
    echo "  [STOPPED] ComfyUI Backend   -> (container: ${CONTAINER_NAME})"
  fi

  if curl -s --max-time 2 "http://127.0.0.1:${STUDIO_PORT}/api/telemetry" >/dev/null; then
    echo "  [RUNNING] Video Studio UI   -> http://${host_ip}:${STUDIO_PORT}"
  else
    echo "  [STOPPED] Video Studio UI   -> :${STUDIO_PORT}"
  fi
  echo "=================================================================="
}

ACTION="${1:-status}"
case "$ACTION" in
  start)
    start_comfy
    start_ui
    sleep 1
    status_all
    ;;
  stop)
    stop_ui
    stop_comfy
    status_all
    ;;
  restart)
    stop_ui
    stop_comfy
    start_comfy
    start_ui
    sleep 2
    status_all
    ;;
  status)
    status_all
    ;;
  *)
    echo "Usage: bash $0 {start|stop|restart|status}"
    exit 1
    ;;
esac
