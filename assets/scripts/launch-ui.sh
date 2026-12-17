#!/usr/bin/env bash
# Launch the standalone ComfyUI Video Generation Studio UI on port 8080 (default).
# Proxies API + WebSocket traffic to the local ComfyUI container on port 8188.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export STUDIO_PORT="${STUDIO_PORT:-8080}"
export COMFY_HOST="${COMFY_HOST:-127.0.0.1}"
export COMFY_PORT="${COMFY_PORT:-8188}"

exec python3 "${ROOT_DIR}/ui/server.py"
