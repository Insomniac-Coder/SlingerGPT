#!/bin/bash
# SlingerGPT nano: set up a fresh Nebius 8x B200 server (image ubuntu24.04-cuda13-latest) for the cloud test
# (research/nano/CLOUD_TEST.md, step 2). Run on the server as the login user, after the code was copied to
# /data/llm-demo (on the data disk, so logs and checkpoints survive the server; nebius_ctl.py `cost`/`save` read there):
#     bash /data/llm-demo/research/nano/server_setup.sh
# Versions match the laptop's torch214 environment (PyTorch 2.14.1+cu130, Triton 3.8.0, numpy 2.5.5,
# tokenizers 0.23.3, huggingface_hub 2.5.0, torchao 0.18.0) so the code checked on the laptop runs the same here.
set -euo pipefail
DATA=${DATA:-/data}   # the network data disk (nebius_ctl.py create-server mounts it here)

# November's lessons (research/plan_560m_cloud.md): python3-venv and python3.12-dev are missing on this image, and
# without Python.h the attention compile step fails - install both FIRST.
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)   # Vast.ai containers run as root without sudo
$SUDO apt-get update -q
$SUDO apt-get install -y -q python3-venv python3.12-dev build-essential rsync tmux

python3 -m venv "$DATA/venv"
source "$DATA/venv/bin/activate"
pip install -q --upgrade pip
pip install -q "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
pip install -q "numpy==2.5.5" "tokenizers==0.23.3" "huggingface_hub==2.5.0" "torchao==0.18.0" pyarrow \
    "pymupdf==1.28.2"   # reads Erickson's Algorithms PDF for the docs source (prepare_nano.py pdf_book; the laptop's version)
# Triton comes with torch (its own pinned build); the laptop has Triton 3.8.0 - the check below prints what we got.

# Caches on the data disk, so a restarted server keeps the compiled code (and the `build` step's winners).
mkdir -p "$DATA/cache/inductor" "$DATA/cache/triton"
cat > "$DATA/env.sh" <<EOF
source $DATA/venv/bin/activate
export TORCHINDUCTOR_CACHE_DIR=$DATA/cache/inductor TRITON_CACHE_DIR=$DATA/cache/triton
export NCCL_NVLS_ENABLE=0          # November: all 8 GPUs crashed at start-up (NVLS multicast, CUDA error 401) without it
export PYTHONIOENCODING=utf-8
EOF
source "$DATA/env.sh"

# What we got: versions, the 8 GPUs, and one small GPU sum per card.
python -P - <<'EOF'
import torch, triton
print("torch", torch.__version__, "| triton", triton.__version__, "| CUDA", torch.version.cuda)
if not triton.__version__.startswith("3.8"):
    print("NOTE: the laptop runs Triton 3.8; check the 4-bit self-check carefully on this version")
n = torch.cuda.device_count()
print("GPUs:", n, "|", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
for i in range(n):
    x = torch.ones(1024, 1024, device=f"cuda:{i}")
    assert (x @ x).sum().item() == 1024 ** 3, f"GPU {i} gave a wrong sum"
print("every GPU works")
EOF
echo "setup done: run 'source $DATA/env.sh' in each new shell"
