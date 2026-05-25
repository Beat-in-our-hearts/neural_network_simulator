#!/bin/bash
# P4 Stage 1: 128x128 latent autoencoder, task 392, 50k steps, 2x L40S DDP.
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

MAX_STEPS="${MAX_STEPS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-4}"
LOG_EVERY_N_STEPS="${LOG_EVERY_N_STEPS:-20}"
CHECKPOINT_EVERY_N_STEPS="${CHECKPOINT_EVERY_N_STEPS:-5000}"
VAL_EVERY_N_STEP="${VAL_EVERY_N_STEP:-5000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-4}"

RUN_DIR="$PROJECT_DIR/outputs/p4_128/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$RUN_DIR"

python -m iws_agibot.launch \
  +name=p4_stage1_128 \
  dataset=agibot_world \
  dataset.dataset_dir=$PROJECT_DIR/data/processed/agibot_train_392_128.zarr \
  dataset.resolution=128 \
  dataset.horizon=4 \
  dataset.val_horizon=4 \
  algorithm.training_stage=1 \
  algorithm.action_dim=41 \
  experiment.num_devices=2 \
  experiment.training.batch_size=$BATCH_SIZE \
  experiment.training.optim.accumulate_grad_batches=$ACCUMULATE_GRAD_BATCHES \
  experiment.training.max_steps=$MAX_STEPS \
  experiment.training.log_every_n_steps=$LOG_EVERY_N_STEPS \
  experiment.training.checkpointing.every_n_train_steps=$CHECKPOINT_EVERY_N_STEPS \
  experiment.training.data.num_workers=$NUM_WORKERS \
  experiment.validation.val_every_n_step=$VAL_EVERY_N_STEP \
  experiment.validation.batch_size=$BATCH_SIZE \
  experiment.validation.data.num_workers=$VAL_NUM_WORKERS \
  'algorithm.metrics=[]' \
  'algorithm.diffusion.attention_resolutions=[4,8]' \
  wandb.mode=disabled \
  wandb.entity=offline \
  hydra.run.dir="$RUN_DIR"

if [ -d "$RUN_DIR/checkpoints" ]; then
  FINAL_CKPT="$RUN_DIR/checkpoints/epoch=0-step=${MAX_STEPS}.ckpt"
  if [ -e "$FINAL_CKPT" ]; then
    ln -sf "$(basename "$FINAL_CKPT")" "$RUN_DIR/checkpoints/stage1_50k.ckpt"
  else
    LATEST_CKPT="$(find "$RUN_DIR/checkpoints" -maxdepth 1 -type f -name '*.ckpt' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
    if [ -n "$LATEST_CKPT" ]; then
      ln -sf "$(basename "$LATEST_CKPT")" "$RUN_DIR/checkpoints/stage1_50k.ckpt"
    fi
  fi
fi
echo "$RUN_DIR" > "$PROJECT_DIR/outputs/p4_128/latest_run.txt"
