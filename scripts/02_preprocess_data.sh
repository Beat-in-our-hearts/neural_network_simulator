#!/bin/bash
# Build AgiBotWorld -> IWS Zarr replay buffer.
# Usage: bash scripts/02_preprocess_data.sh <split> <resolution> [limit]
#   <split>      = val | train | test   (matches data/extracted/<split>)
#   <resolution> = 64 | 128 | 256
#   [limit]      = optional cap on episode count (sanity runs)

set -e
export PATH="$HOME/.local/bin:$PATH"

SPLIT="${1:-val}"
RES="${2:-128}"
LIMIT_ARG=""
if [ -n "$3" ]; then LIMIT_ARG="--limit $3"; fi

cd /root/nas/iws_workspace
source env/.venv/bin/activate
export PYTHONPATH="$PWD:$PYTHONPATH"

SRC="data/extracted/${SPLIT}"
OUT="data/processed/agibot_${SPLIT}_${RES}.zarr"

echo "=== preprocessing $SRC -> $OUT (res=$RES) ==="
python -m iws_agibot.preprocess --src "$SRC" --out "$OUT" --resolution "$RES" $LIMIT_ARG
