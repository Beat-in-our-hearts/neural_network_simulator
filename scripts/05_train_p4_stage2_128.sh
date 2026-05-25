#!/bin/bash
# P4 Stage 2: 128x128 latent dynamics on the Stage1 frozen AE.
set -e
export PATH="$HOME/.local/bin:$PATH"
export PROJECT_DIR=/root/nas/iws_workspace
cd "$PROJECT_DIR"
source env/.venv/bin/activate

IWS_CFG_DIR="$PROJECT_DIR/third_party/interactive_world_sim/configurations/dataset"
ln -sf "$PROJECT_DIR/configs/dataset/agibot_world.yaml" "$IWS_CFG_DIR/agibot_world.yaml"

export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/third_party/interactive_world_sim:$PYTHONPATH"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

MAX_STEPS="${MAX_STEPS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-4}"
LOG_EVERY_N_STEPS="${LOG_EVERY_N_STEPS:-20}"
CHECKPOINT_EVERY_N_STEPS="${CHECKPOINT_EVERY_N_STEPS:-5000}"
VAL_EVERY_N_STEP="${VAL_EVERY_N_STEP:-5000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-4}"
RESUME_CKPT="${RESUME_CKPT:-}"

if [ -z "${STAGE1_CKPT:-}" ]; then
  if [ -f "$PROJECT_DIR/outputs/p4_128/latest_run.txt" ]; then
    STAGE1_CKPT="$(cat "$PROJECT_DIR/outputs/p4_128/latest_run.txt")/checkpoints/stage1_50k.ckpt"
  else
    STAGE1_CKPT="$(find "$PROJECT_DIR/outputs/p4_128" -path '*/checkpoints/stage1_50k.ckpt' -print 2>/dev/null | sort | tail -n 1)"
  fi
fi
if [ ! -e "$STAGE1_CKPT" ]; then
  echo "missing Stage1 checkpoint: $STAGE1_CKPT" >&2
  exit 1
fi

RUN_DIR="$PROJECT_DIR/outputs/p4_128_stage2/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$RUN_DIR"

HYDRA_ARGS=(
  +name=p4_stage2_128
  dataset=agibot_world
  dataset.dataset_dir=$PROJECT_DIR/data/processed/agibot_train_392_128.zarr
  dataset.resolution=128
  dataset.horizon=10
  dataset.val_horizon=200
  algorithm.training_stage=2
  algorithm.action_dim=41
  algorithm.load_ae="$STAGE1_CKPT"
  experiment.num_devices=2
  experiment.training.batch_size=$BATCH_SIZE
  experiment.training.optim.accumulate_grad_batches=$ACCUMULATE_GRAD_BATCHES
  experiment.training.max_steps=$MAX_STEPS
  experiment.training.log_every_n_steps=$LOG_EVERY_N_STEPS
  experiment.training.checkpointing.every_n_train_steps=$CHECKPOINT_EVERY_N_STEPS
  experiment.training.data.num_workers=$NUM_WORKERS
  experiment.validation.val_every_n_step=$VAL_EVERY_N_STEP
  experiment.validation.batch_size=$BATCH_SIZE
  experiment.validation.data.num_workers=$VAL_NUM_WORKERS
  "algorithm.metrics=[]"
  "algorithm.diffusion.attention_resolutions=[4,8]"
  wandb.mode=disabled
  wandb.entity=offline
  "hydra.run.dir=$RUN_DIR"
)

if [ -n "$RESUME_CKPT" ]; then
  if [ ! -e "$RESUME_CKPT" ]; then
    echo "missing resume checkpoint: $RESUME_CKPT" >&2
    exit 1
  fi
  HYDRA_ARGS+=("load=$RESUME_CKPT")
fi

python -m iws_agibot.launch "${HYDRA_ARGS[@]}"

if [ -d "$RUN_DIR/checkpoints" ]; then
  FINAL_CKPT="$RUN_DIR/checkpoints/epoch=0-step=${MAX_STEPS}.ckpt"
  if [ $((MAX_STEPS % 1000)) -eq 0 ]; then
    STEP_LABEL="$((MAX_STEPS / 1000))k"
  else
    STEP_LABEL="${MAX_STEPS}step"
  fi
  if [ -e "$FINAL_CKPT" ]; then
    ln -sf "$(basename "$FINAL_CKPT")" "$RUN_DIR/checkpoints/stage2_${STEP_LABEL}.ckpt"
    ln -sf "$(basename "$FINAL_CKPT")" "$RUN_DIR/checkpoints/stage2_latest.ckpt"
  else
    LATEST_CKPT="$(find "$RUN_DIR/checkpoints" -maxdepth 1 -type f -name '*.ckpt' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
    if [ -n "$LATEST_CKPT" ]; then
      ln -sf "$(basename "$LATEST_CKPT")" "$RUN_DIR/checkpoints/stage2_${STEP_LABEL}.ckpt"
      ln -sf "$(basename "$LATEST_CKPT")" "$RUN_DIR/checkpoints/stage2_latest.ckpt"
    fi
  fi
  if [ "$MAX_STEPS" = "50000" ] && [ ! -e "$RUN_DIR/checkpoints/stage2_50k.ckpt" ]; then
    ln -sf "stage2_latest.ckpt" "$RUN_DIR/checkpoints/stage2_50k.ckpt"
  fi
fi
echo "$RUN_DIR" > "$PROJECT_DIR/outputs/p4_128_stage2/latest_run.txt"
