#!/usr/bin/env bash
# Download all models required for the Fast FLUX.1-dev -> Wan 2.1 I2V (4-step LightX2V) pipeline.
# Verify each .safetensors header after download so truncated files are caught immediately.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT_DIR}/models}"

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
  local auth_args=()
  if [ -n "${HF_TOKEN:-}" ]; then
    auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  # Never use curl -C - (resume) on safetensors; partial resume can corrupt tensor offsets.
  curl -L -f --retry 5 "${auth_args[@]}" -o "${dest}.tmp" "$url"
  mv "${dest}.tmp" "$dest"
  verify_safetensors "$dest"
}

echo "=================================================================="
echo "Target models directory: ${MODELS_DIR}"
echo "=================================================================="

# 1. FLUX.1-dev (Stage 1: Keyframe Still Image Generation)
download_file \
  "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux1-dev.safetensors" \
  "${MODELS_DIR}/diffusion_models/flux1-dev.safetensors"

download_file \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors" \
  "${MODELS_DIR}/text_encoders/clip_l.safetensors"

download_file \
  "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors" \
  "${MODELS_DIR}/text_encoders/t5xxl_fp16.safetensors"

download_file \
  "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors" \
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
