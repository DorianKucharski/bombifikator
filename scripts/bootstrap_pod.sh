#!/usr/bin/env bash
set -euo pipefail

POD_ROOT="${POD_ROOT:-/root/bombifikator}"
VENV="${POD_ROOT}/.venv"
export HF_HOME="${HF_HOME:-/root/hf}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/root/.cache/pip}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
DIFFUSERS_VERSION="${DIFFUSERS_VERSION:-0.36.0}"
EDIT_MODEL_ID="${EDIT_MODEL_ID:-}"
BASE_MODEL_ID="${BASE_MODEL_ID-Qwen/Qwen-Image}"

mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}"

if [ ! -x "${VENV}/bin/python" ]; then
    python3 -m venv "${VENV}"
fi

"${VENV}/bin/pip" install --quiet --upgrade pip
"${VENV}/bin/pip" install --quiet --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.8.0" "torchvision==0.23.0"
"${VENV}/bin/pip" install --quiet \
    "diffusers==${DIFFUSERS_VERSION}" transformers accelerate huggingface_hub safetensors \
    ultralytics opencv-python-headless rembg "onnxruntime-gpu==1.22.0" \
    scikit-learn timm tomli-w typer anthropic peft

for model_id in ${BASE_MODEL_ID} ${EDIT_MODEL_ID}; do
    "${VENV}/bin/python" -c "import sys; from huggingface_hub import snapshot_download; \
        print('model:', snapshot_download(sys.argv[1]))" "${model_id}"
done

"${VENV}/bin/python" -c "from ultralytics import YOLO; YOLO('yolo11x-seg.pt')"
"${VENV}/bin/python" -c "import rembg; rembg.new_session()"
(cd "${POD_ROOT}" && "${VENV}/bin/python" -c "from pathlib import Path; \
    from transform.lama_inpainter import LamaInpainter; LamaInpainter(Path('data/weights'), 'cpu')")

"${VENV}/bin/python" -c "import torch, diffusers; \
    print('ready', torch.__version__, torch.cuda.is_available(), diffusers.__version__)"
