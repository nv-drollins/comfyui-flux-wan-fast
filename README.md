# Fast FLUX.1-dev → Wan 2.1 I2V Video Generation in ComfyUI (`x86_64` & `ARM64` DGX Spark)

End-to-end **Text → Still Image (FLUX.1-dev) → Animated Video (Wan 2.1 I2V 14B)** pipeline for ComfyUI, accelerated locally using **FP8 (`fp8_e4m3fn_fast`)** and the **LightX2V 4-Step CFG/Step Distillation LoRA**.

Built on `nvcr.io/nvidia/pytorch:26.02-py3` (`linux/amd64` and `linux/arm64`) so the exact same Dockerfile, scripts, and workflow JSONs run on both:
* **x86_64 Workstations / Servers:** NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)
* **ARM64 Unified-Memory Systems:** NVIDIA DGX Spark / GB10 (128 GB UMA)

---

## Why Four-Step Distillation Is Faster

The standard DGX Spark ComfyUI playbook runs `wan2.1_i2v_720p_14B_bf16` in BF16 for **20 steps at `CFG = 6.0`**. Because `CFG > 1.0` runs both a positive and negative pass on every step, that requires **40 full passes** of the 14B parameter video transformer (~21 minutes on RTX PRO 6000 Blackwell, or ~63 minutes on DGX Spark).

This repository applies three local optimizations to the Wan 2.1 stage:
1. **LightX2V 4-Step Step + CFG Distillation LoRA (`Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors`):**
   * Drops sampling from **20 steps → 4 steps** (`euler` / `simple`, `ModelSamplingSD3 shift = 5.0`).
   * Drops **`CFG` from `6.0` → `1.0`** (eliminates the negative-prompt pass completely, cutting per-step compute in half).
   * Total 14B transformer passes drop from **40 passes → 4 passes** (10× fewer model evaluations, not a guaranteed 10× end-to-end speedup).
2. **Hardware FP8 Weights (`weight_dtype: fp8_e4m3fn_fast`):**
   * Cuts Wan 2.1 14B model memory in half (**31.2 GB → 15.6 GB**) and uses native Blackwell FP8 Tensor Cores.
3. **Included 480p (`832×480`) & 720p (`1280×720`) Workflows:**
   * **`flux-to-wan-fast-480p.json`** (`832×480`, 81 frames @ 16fps = 5s clip): User-tested successfully on RTX PRO 6000 Blackwell; controlled timing not yet recorded.
   * **`flux-to-wan-fast-720p.json`** (`1280×720`, 81 frames @ 16fps = 5s clip): Higher quality/resolution option; runtime depends on hardware and configuration.

---

## Quick Start (One-Command Install)

On a freshly imaged **DGX Spark (`aarch64`)** or **Ubuntu 24.04 Workstation (`x86_64`)**, you can run the top-level `install.sh` script. Host setup is explicit and separate from downloading/building. It requires sudo when configuring Docker/toolkit and may restart Docker (interrupting existing containers). Docker group membership grants root-equivalent access. The installer does not install GPU drivers: confirm `nvidia-smi` works first. Allow at least 150 GB free disk for weights, build layers, and outputs.

```bash
git clone https://github.com/nv-drollins/comfyui-flux-wan-fast.git
cd comfyui-flux-wan-fast
bash install.sh --setup-host
# Log out completely and log back in if group membership changed.
cd ~/comfyui-flux-wan-fast
bash install.sh --check
bash install.sh
```

Or follow the manual step-by-step instructions below.

The 480p fast workflow is user-validated on x86. The new standalone installer/build has not yet been exercised through a complete fresh ARM64 reinstall. Start with 480p on Spark; do not assume workstation timings. This repository excludes cloud/VPN integrations and character LoRAs; LightX2V is the acceleration LoRA and remains required.

---

## Step 1. Host Prerequisites: Docker & NVIDIA Container Toolkit

If you are starting from a freshly imaged **DGX Spark (`aarch64`)** or **Ubuntu 24.04 Workstation (`x86_64`)**, configure non-root Docker access and the NVIDIA Container Toolkit first.

### 1.1 Configure Non-Sudo Docker Access
Add your user (`nvidia` or `$USER`) to the `docker` group so you never need `sudo docker`:

```bash
# Ensure the docker group exists and add your current user
sudo groupadd -f docker
sudo usermod -aG docker "$USER"

# Activate the group in your current shell immediately (or log out and back in)
newgrp docker

# Verify non-sudo docker works
docker ps
```

### 1.2 Install & Configure NVIDIA Container Toolkit
If `docker run --rm --gpus all ubuntu nvidia-smi` is not yet working on the machine, install and register the `nvidia` runtime with Docker:

```bash
# 1. Add the official NVIDIA Container Toolkit apt repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 2. Install the toolkit packages
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 3. Configure Docker to use the NVIDIA runtime and restart the Docker daemon
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 4. Verify GPU access inside a container without sudo
docker run --rm --gpus all ubuntu nvidia-smi
```

---

## Step 2. Clone Repository & Build the Container Image

The `assets/Dockerfile` builds on `nvcr.io/nvidia/pytorch:26.02-py3` (multi-arch `amd64` + `arm64`), preserves NGC's hardware-optimized PyTorch wheels, stubs `torchaudio` ABI symbols for ComfyUI `v0.33.2`, and swaps `onnxruntime-gpu` to `onnxruntime` so ARM64 (DGX Spark) builds cleanly.

```bash
git clone https://github.com/nv-drollins/comfyui-flux-wan-fast.git
cd comfyui-flux-wan-fast

docker build -t comfyui-flux-wan-fast:latest -f assets/Dockerfile .
```

---

## Step 3. Accept Model Terms & Download Models (~71 GiB Total)

> **⚠️ Important — Hugging Face Model Terms & `HF_TOKEN`:**
> 1. **Accept Model Terms:** `FLUX.1-dev` is governed by the [FLUX.1 \[dev\] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev). Make sure you have logged into Hugging Face and accepted the terms and conditions for [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).
> 2. **Provide `HF_TOKEN`:** Authentication grants access to approved gated repositories and can improve rate limits; faster transfers are not guaranteed. Generate a Read token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and either export `HF_TOKEN="hf_..."` beforehand or enter it when `download-models.sh` prompts you interactively.

The download script fetches all required weights into `./models/` and checks every `.safetensors` header and expected file length (not a cryptographic integrity check) so truncated downloads fail fast:

| Component | File | Size | Subdirectory |
| :--- | :--- | :--- | :--- |
| **FLUX.1-dev Diffusion** | `flux1-dev.safetensors` | 22.2 GiB | `models/diffusion_models/` |
| **FLUX Text Encoders** | `t5xxl_fp16.safetensors` + `clip_l.safetensors` | 9.4 GiB | `models/text_encoders/` |
| **FLUX VAE** | `ae.safetensors` | 320 MiB | `models/vae/` |
| **Wan 2.1 I2V 14B** | `wan2.1_i2v_720p_14B_bf16.safetensors` | 30.5 GiB | `models/diffusion_models/` |
| **Wan Text Encoder** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.3 GiB | `models/text_encoders/` |
| **Wan VAE** | `wan_2.1_vae.safetensors` | 242 MiB | `models/vae/` |
| **Wan CLIP Vision** | `clip_vision_h.safetensors` | 1.2 GiB | `models/clip_vision/` |
| **LightX2V 4-Step LoRA** | `Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors` | 705 MiB | `models/loras/` |

Run the downloader (optionally set `HF_TOKEN` for faster Hugging Face Hub speeds):

```bash
read -r -s -p "HF read token: " HF_TOKEN; echo
export HF_TOKEN  # Required for gated FLUX files; not written by our scripts
bash assets/scripts/download-models.sh
```

> **Note if Using an Existing ComfyUI Models Directory (e.g. `~/ai-studio/comfyui/models`):**
> Older ComfyUI setups sometimes store diffusion models under `models/unet/` and text encoders under `models/clip/`. Standard ComfyUI maps both `models/unet/` and `models/diffusion_models/` to `UNETLoader`, and both `models/clip/` and `models/text_encoders/` to `CLIPLoader`. You can either point `MODELS_DIR=~/ai-studio/comfyui/models bash assets/scripts/download-models.sh` or mount your existing `models/` directory directly.

---

## Step 4. Launch ComfyUI

### Option A: Automated Launch Script
```bash
# Defaults to GPU 0 and port 8188.
# To run on GPU 1 (e.g. dual-GPU workstation where GPU 0 runs Ollama):
GPU_DEVICE=1 PORT=8188 bash assets/scripts/launch-comfyui.sh
```

### Option B: Explicit `docker run` Command
* **On DGX Spark (`aarch64` Unified Memory):** Optionally drop clean page cache under memory pressure. This does not guarantee contiguous GPU allocations; the launcher only does it with `DROP_CACHES=1`:
  ```bash
  sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  ```
* **Start the container:**
  ```bash
  mkdir -p models output input user/default/workflows
  cp -n assets/workflows/*.json user/default/workflows/
  docker run -d \
    --name comfyui-flux-wan-fast \
    --gpus '"device=0"' \
    --ipc host \
    --ulimit memlock=-1 \
    -p 8188:8188 \
    -v "$(pwd)/models:/opt/ComfyUI/models" \
    -v "$(pwd)/output:/opt/ComfyUI/output" \
    -v "$(pwd)/input:/opt/ComfyUI/input" \
    -v "$(pwd)/user:/opt/ComfyUI/user" \
    comfyui-flux-wan-fast:latest
  ```

---

## Step 5. Launch the Web Studio UI (`:8080`) or Use ComfyUI Directly (`:8188`)

### Option A: Clean Web Studio UI (`http://<host>:8080`)
The repository includes a zero-dependency Web Studio UI (`ui/server.py` + `ui/index.html`) designed for interactive demos and side-by-side comparison. It features:
* **ComfyUI Pipeline Template Selector** (`480p` and `720p` LightX2V templates)
* **Stage 1: Keyframe Image Prompt (`FLUX.1-dev`)** & **Stage 2: Video Motion & Camera Prompt (`Wan 2.1 I2V`)**
* **5-Stage Live Visual Workflow Tracker** with real-time WebSocket sampler step progress and split timers (`Stage 1 FLUX` vs. `Stage 2 Wan Video` vs. `Total Elapsed`)
* **Side-by-Side Generated Assets** (Stage 1 keyframe PNG appears immediately upon FLUX completion while Stage 2 animates the video alongside it)
* **Live Hardware Telemetry Header** (GPU utilization, temperature, and VRAM / UMA memory usage)

Launch the Studio UI in the foreground (or manage both services together with `studioctl.sh`):
```bash
# Start, stop, restart, or check status of both ComfyUI (:8188) and Studio UI (:8080)
bash studioctl.sh start
bash studioctl.sh status
bash studioctl.sh restart
bash studioctl.sh stop
```
Then open **`http://<host>:8080`** in your browser.

### Option B: Standard ComfyUI Node Graph Interface (`http://<host>:8188`)
1. Open **`http://<host>:8188`** in your browser.
2. Open the **Workflows** sidebar on the left (`folder` icon).
3. Load either:
   * **`flux-to-wan-fast-480p.json`** — Fast `832×480` 81-frame pipeline (recommended for rapid iteration & chat embeds).
   * **`flux-to-wan-fast-720p.json`** — Full `1280×720` 81-frame pipeline.
4. Edit **Node `104`** (FLUX still image prompt) and **Node `205`** (Wan 2.1 motion prompt), then click **Queue Prompt**.
5. Outputs are saved to `./output/`:
   * Still keyframe PNG (`flux_to_wan_image_*.png`)
   * Animated WebP video (`flux_to_wan_fast_*.webp`)

### Headless Execution via REST API (`assets/workflow_api/`)
To trigger a generation programmatically without opening the browser UI:

```bash
PROMPT=$(python3 -c "import json; d=json.load(open('assets/workflow_api/flux-to-wan-fast-480p.api.json')); print(json.dumps({k:v for k,v in d.items() if str(k).isdigit()}, separators=(',',':')))")

curl -sS http://127.0.0.1:8188/prompt \
  -X POST \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":${PROMPT}}" | python3 -m json.tool
```

---

## Key Workflow Settings Reference (For Manual Tweaking)

If you build a new workflow from scratch using the LightX2V 4-step distillation LoRA, make sure these four nodes match:

1. **`UNETLoader` (Node `201`):**
   * `unet_name`: `wan2.1_i2v_720p_14B_bf16.safetensors`
   * `weight_dtype`: `fp8_e4m3fn_fast`
2. **`LoraLoaderModelOnly` (Node `213`):**
   * `lora_name`: `Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors`
   * `strength_model`: `1.0`
3. **`ModelSamplingSD3` (Node `209`):**
   * `shift`: `5.0`
4. **`KSampler` (Node `210`):**
   * `steps`: `4`
   * `cfg`: `1.0`
   * `sampler_name`: `euler`
   * `scheduler`: `simple`
