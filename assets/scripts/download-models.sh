#!/usr/bin/env bash
# Download all models required for the Fast FLUX.1-dev -> Wan 2.1 I2V (4-step LightX2V) pipeline.
# Verify each .safetensors header after download so truncated files are caught immediately.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"

cat <<'NOTICE'
Model license / Hugging Face access notice:
Review https://huggingface.co/black-forest-labs/FLUX.1-dev and accept
its access conditions in your own HF account before downloading gated files.
FLUX.1-dev has a non-commercial model license; review commercial/demo use.
Also review the Wan and LightX2V model cards linked by this script.
Create a read token at https://huggingface.co/settings/tokens with permission
for these repositories. Authentication can improve rate limits; it does not
promise higher transfer speeds. Tokens are not saved by this script.
Weights total approximately 71 GiB; allow additional space for Docker.
NOTICE
if [[ "${1:-}" != '--help' && -z "${HF_TOKEN:-}" && -t 0 ]]; then
  read -r -s -p 'HF_TOKEN (Enter to skip; gated files may fail): ' HF_TOKEN
  printf '\n'
  export HF_TOKEN
fi
if [[ "${1:-}" == '--help' ]]; then
  printf 'Usage: HF_TOKEN=<read-token> MODELS_DIR=<path> bash %s\n' "$0"
  exit 0
fi

mkdir -p \
  "${MODELS_DIR}/diffusion_models" \
  "${MODELS_DIR}/text_encoders" \
  "${MODELS_DIR}/vae" \
  "${MODELS_DIR}/clip_vision" \
  "${MODELS_DIR}/loras" \
  "${ROOT_DIR}/output" \
  "${ROOT_DIR}/input"

verify_safetensors() {
  local filepath="$1"
  python3 - "$filepath" <<'PY'
import sys, os, struct, json
p = sys.argv[1]
if not os.path.isfile(p):
    sys.exit(1)
size = os.path.getsize(p)
if size < 16:
    sys.exit(1)
with open(p, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    if hlen > min(size - 8, 100_000_000):
        sys.exit("Invalid safetensors header length")
    hdr = json.loads(f.read(hlen))
max_off = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
expected = 8 + hlen + max_off
if size != expected:
    print(f"ERROR: {p} size mismatch (actual={size}, expected={expected})", file=sys.stderr)
    sys.exit(1)
print(f"  [OK] Verified {os.path.basename(p)} ({size / (1024**3):.2f} GiB, {len(hdr)-1} tensors)")
PY
}

download_file() {
  local url="$1"
  local dest="$2"
  local legacy="$dest"
  legacy="${legacy/\/diffusion_models\//\/unet\/}"
  legacy="${legacy/\/text_encoders\//\/clip\/}"
  if [[ "$legacy" != "$dest" && -f "$legacy" ]] && verify_safetensors "$legacy"; then
    echo "==> Reusing legacy ComfyUI path: $legacy"
    return 0
  fi
  if [ -f "$dest" ]; then
    if verify_safetensors "$dest" 2>/dev/null; then
      echo "==> Skipping $(basename "$dest") (already present and verified)"
      return 0
    else
      echo "==> Removing incomplete/corrupt file: $dest"
      rm -f "$dest"
    fi
  fi

  echo "==> Downloading $(basename "$dest") ..."
  # Send credentials through stdin, not argv. Do not forward auth to CDN redirects.
  local status
  if ! status=$({ if [[ -n "${HF_TOKEN:-}" ]]; then printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN"; fi; } | \
      curl --config - --location --fail --retry 3 --connect-timeout 30 \
      --write-out '%{http_code}' --output "${dest}.tmp" "$url"); then
    echo "Download failed (HTTP $status). For 401/403, accept the model's terms in HF"
    echo "and supply HF_TOKEN from that account with read access. For 429, retry later."
    return 1
  fi
  verify_safetensors "${dest}.tmp"
  mv "${dest}.tmp" "$dest"
}

echo "=================================================================="
echo "Target models directory: ${MODELS_DIR}"
echo "=================================================================="

# 1. FLUX.1-dev (Stage 1: Keyframe Still Image Generation)
download_file \
  "https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors" \
  "${MODELS_DIR}/diffusion_models/flux1-dev.safetensors"

download_file \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors" \
  "${MODELS_DIR}/text_encoders/clip_l.safetensors"

download_file \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors" \
  "${MODELS_DIR}/text_encoders/t5xxl_fp16.safetensors"

download_file \
  "https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors" \
  "${MODELS_DIR}/vae/ae.safetensors"

# 2. Wan 2.1 I2V 14B + Encoders (Stage 2: Image-to-Video Animation)
download_file \
  "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_i2v_720p_14B_bf16.safetensors" \
  "${MODELS_DIR}/diffusion_models/wan2.1_i2v_720p_14B_bf16.safetensors"

download_file \
  "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
  "${MODELS_DIR}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

download_file \
  "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
  "${MODELS_DIR}/vae/wan_2.1_vae.safetensors"

download_file \
  "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors" \
  "${MODELS_DIR}/clip_vision/clip_vision_h.safetensors"

# 3. LightX2V 4-Step CFG/Step Distillation LoRA (10x Speedup: 20 steps @ CFG 6 -> 4 steps @ CFG 1)
download_file \
  "https://huggingface.co/lightx2v/Wan2.1-I2V-14B-720P-StepDistill-CfgDistill-Lightx2v/resolve/main/loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors" \
  "${MODELS_DIR}/loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"

echo ""
echo "All models downloaded and verified in ${MODELS_DIR}"
