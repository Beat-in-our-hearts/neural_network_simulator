#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/root/nas/iws_workspace/.cache/uv
export PIP_CACHE_DIR=/root/nas/iws_workspace/.cache/pip
# Mirror to bypass PyPI timeouts
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=300
unset CACHE_DIR
cd /root/nas/iws_workspace

echo "=== Setup started at $(date) ==="

uv venv env/.venv --python 3.10
source env/.venv/bin/activate

cd third_party/interactive_world_sim

echo "=== Installing requirements (Tsinghua mirror, PyTorch from official cu126) ==="
uv pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126/ \
  --index-strategy unsafe-best-match

echo "=== Installing IWS in editable mode ==="
uv pip install -e .

echo "=== Smoke test ==="
python -c "import torch; print(\"torch:\", torch.__version__, \"cuda:\", torch.cuda.is_available())"
python -c "from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import LatentWorldModel; print(\"IWS import: ok\")"

echo "=== Setup finished at $(date) ==="
