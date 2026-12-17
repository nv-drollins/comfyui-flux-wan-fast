#!/usr/bin/env bash
# Ubuntu 24.04 installer: amd64 (RTX) and arm64 (DGX Spark).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<EOF
Usage: bash "$SCRIPT_DIR/install.sh" [--help | --check | --setup-host]

  --help        Show this help; make no changes.
  --check       Read-only prerequisite checks; no sudo, installs, downloads,
                containers, builds, daemon restarts, or group changes.
  --setup-host  Explicitly modify the LOCAL host using sudo (or root): install
                Docker from its official apt repository if absent, install
                NVIDIA Container Toolkit if absent, configure its Docker
                runtime, restart Docker, and grant the invoking user access.
                Does NOT download models, build, or launch ComfyUI.
  (no option)   Check prerequisites, run a disposable GPU smoke test, then
                download models and build/launch ComfyUI. No host setup.

Supported: Ubuntu 24.04, amd64 or arm64, with a working NVIDIA host driver.
Install the appropriate NVIDIA driver separately; this script never replaces it.
WARNING: --setup-host restarts Docker (may interrupt running containers).
WARNING: Membership in the docker group grants root-equivalent host access.
After host setup, log out completely and log back in, then rerun without sudo.

--check confirms driver availability and runtime registration, not GPU access
inside a container. Default installation also runs nvidia-smi in ubuntu:24.04
(pulling that small multi-architecture image if needed) BEFORE model downloads
or the ComfyUI build. GPU_DEVICE (default: 0) selects the GPU(s), as for launch.
EOF
}

error() { printf 'ERROR: %s\n' "$*" >&2; }
die() { error "$*"; exit 1; }
ok() { printf '[OK] %s\n' "$*"; }

MODE=install
if (( $# > 1 )); then
  error 'Choose only one option.'
  usage >&2
  exit 2
fi
case "${1:-}" in
  '') ;;
  --help|-h) usage; exit 0 ;;
  --check) MODE=check ;;
  --setup-host) MODE=setup ;;
  *) error "Unknown option: $1"; usage >&2; exit 2 ;;
esac

check_platform() {
  if [[ ! -r /etc/os-release ]]; then
    error 'Cannot identify the OS: /etc/os-release is missing.'
    return 1
  fi
  # OS metadata only; never source user configuration or credentials.
  local ID='' VERSION_ID=''
  . /etc/os-release
  if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
    error "Supported OS is Ubuntu 24.04; found $ID $VERSION_ID."
    return 1
  fi
  if ! command -v dpkg >/dev/null 2>&1; then
    error 'dpkg is required to identify the Ubuntu package architecture.'
    return 1
  fi
  ARCH="$(dpkg --print-architecture)"
  case "$ARCH" in
    amd64|arm64) ok "Ubuntu 24.04 ($ARCH)" ;;
    *) error "Unsupported architecture: $ARCH (expected amd64 or arm64)."; return 1 ;;
  esac
}

check_prerequisites() {
  local failed=0 cmd runtimes gpu_list
  check_platform || failed=1
  for cmd in curl python3; do
    if command -v "$cmd" >/dev/null 2>&1; then
      ok "$cmd available"
    else
      error "$cmd is missing; run --setup-host or install it manually."
      failed=1
    fi
  done
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    error 'nvidia-smi is missing. Install the appropriate NVIDIA host driver first.'
    failed=1
  elif ! gpu_list="$(nvidia-smi -L)" || [[ "$gpu_list" != *GPU* ]]; then
    error 'No working NVIDIA GPU detected. Repair the host driver before continuing.'
    failed=1
  else
    ok 'NVIDIA host driver can enumerate GPUs'
  fi
  if ! command -v docker >/dev/null 2>&1; then
    error 'Docker is missing. Run --setup-host or install Docker manually.'
    failed=1
  elif ! runtimes="$(docker info --format '{{range $name, $runtime := .Runtimes}}{{$name}} {{end}}')"; then
    error 'Cannot access the Docker daemon as the current user. Check the daemon and Docker context.'
    error 'For local Docker setup, run --setup-host; then log out completely and log back in.'
    failed=1
  else
    ok 'Docker daemon accessible as current user (no sudo or sg)'
    if [[ " $runtimes " != *' nvidia '* ]]; then
      error 'Docker has no registered NVIDIA runtime. Run --setup-host (also repairs existing toolkit configuration).'
      failed=1
    else
      ok 'NVIDIA runtime registered with Docker'
    fi
  fi
  for cmd in assets/scripts/download-models.sh assets/scripts/launch-comfyui.sh assets/Dockerfile; do
    if [[ ! -r "$SCRIPT_DIR/$cmd" ]]; then
      error "Missing repository file: $SCRIPT_DIR/$cmd"
      failed=1
    fi
  done
  if (( failed )); then
    error 'Prerequisites failed; no models were downloaded and no build or launch was attempted.'
    return 1
  fi
  ok 'Read-only prerequisite checks passed (container GPU access not yet tested)'
}

setup_host() {
  check_platform || exit 1
  command -v systemctl >/dev/null 2>&1 || die '--setup-host requires systemd.'
  local target_user package status
  local -a root=()
  if (( EUID != 0 )); then
    command -v sudo >/dev/null 2>&1 || die 'sudo is required for --setup-host, or invoke it as root.'
    root=(sudo)
    target_user="$(id -un)"
  else
    target_user="${SUDO_USER:-root}"
  fi
  id "$target_user" >/dev/null 2>&1 || die "Cannot identify setup user: $target_user"
  printf '%s\n' \
    'WARNING: Explicit host setup will install packages and modify Docker configuration.' \
    'WARNING: Docker will be restarted; running containers may be interrupted.' \
    'WARNING: The docker group grants root-equivalent host access.' \
    'The NVIDIA host driver will not be installed or changed.'

  # Do not silently uninstall distribution packages or replace an existing engine.
  if ! command -v docker >/dev/null 2>&1; then
    for package in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do
      status="$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)"
      if [[ "$status" == 'install ok installed' ]]; then
        die "Package $package may conflict with Docker CE. Review/remove it manually, then rerun --setup-host."
      fi
    done
  fi

  "${root[@]}" apt-get update
  "${root[@]}" apt-get install -y ca-certificates curl gnupg python3
  if ! command -v docker >/dev/null 2>&1; then
    "${root[@]}" install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
      | "${root[@]}" tee /etc/apt/keyrings/docker.asc >/dev/null
    "${root[@]}" chmod a+r /etc/apt/keyrings/docker.asc
    printf '%s\n' \
      'Types: deb' \
      'URIs: https://download.docker.com/linux/ubuntu' \
      'Suites: noble' \
      'Components: stable' \
      "Architectures: $ARCH" \
      'Signed-By: /etc/apt/keyrings/docker.asc' \
      | "${root[@]}" tee /etc/apt/sources.list.d/docker.sources >/dev/null
    "${root[@]}" apt-get update
    "${root[@]}" apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  else
    ok 'Keeping existing Docker installation'
  fi

  if ! command -v nvidia-ctk >/dev/null 2>&1 || ! command -v nvidia-container-runtime >/dev/null 2>&1; then
    "${root[@]}" install -m 0755 -d /usr/share/keyrings
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | "${root[@]}" gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    "${root[@]}" chmod a+r /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | "${root[@]}" tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    "${root[@]}" apt-get update
    "${root[@]}" apt-get install -y nvidia-container-toolkit
  fi

  # Always configure: having nvidia-ctk installed does not register the runtime.
  "${root[@]}" nvidia-ctk runtime configure --runtime=docker
  "${root[@]}" systemctl enable --now docker
  printf '%s\n' 'WARNING: Restarting Docker now to activate the NVIDIA runtime.'
  "${root[@]}" systemctl restart docker
  "${root[@]}" docker info --format 'Docker runtimes: {{json .Runtimes}}'

  if [[ "$target_user" != root ]]; then
    "${root[@]}" groupadd -f docker
    "${root[@]}" usermod -aG docker "$target_user"
    id -nG "$target_user"
    printf 'User %s is now in the docker group (root-equivalent access).\n' "$target_user"
  else
    printf '%s\n' 'Running directly as root: no non-root account was added to the docker group.'
    printf '%s\n' 'To grant your login account access, rerun --setup-host from that account using sudo.'
  fi
  printf '\n%s\n' \
    'Host setup finished. No models downloaded and no ComfyUI container launched.' \
    'Log out completely and log back in to activate group membership.' \
    'Then run as your normal user (without sudo):'
  printf '  bash %q --check\n  bash %q\n' "$SCRIPT_DIR/install.sh" "$SCRIPT_DIR/install.sh"
}

if [[ "$MODE" == setup ]]; then
  setup_host
  exit 0
fi

check_prerequisites || exit 1
[[ "$MODE" != check ]] || exit 0

printf '%s\n' '==> Testing container GPU access (may pull ubuntu:24.04; no model downloads yet)...'
if ! docker run --rm --runtime=nvidia --gpus "\"device=${GPU_DEVICE:-0}\"" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility ubuntu:24.04 nvidia-smi -L; then
  die 'Container GPU test failed. Check GPU_DEVICE, the host driver and NVIDIA runtime; no model download/build/launch was attempted.'
fi

bash "$SCRIPT_DIR/assets/scripts/download-models.sh"
bash "$SCRIPT_DIR/assets/scripts/launch-comfyui.sh"
