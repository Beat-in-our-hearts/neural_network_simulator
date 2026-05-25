#!/bin/bash
set -e
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/nas/iws_workspace/.cache/huggingface
export UV_CACHE_DIR=/root/nas/iws_workspace/.cache/uv
export PIP_CACHE_DIR=/root/nas/iws_workspace/.cache/pip
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DOWNLOAD_TIMEOUT=300
unset CACHE_DIR
cd /root/nas/iws_workspace

echo "=== Download started at $(date) ==="
echo "Endpoint: $HF_ENDPOINT  hf_transfer enabled"

uvx --from huggingface_hub --with hf_transfer hf download \
  agibot-world/AgiBotWorldChallenge-2026 \
  --repo-type dataset \
  --include "WorldModel/*" \
  --local-dir data/raw \
  --max-workers 4

echo "=== Download finished at $(date) ==="
