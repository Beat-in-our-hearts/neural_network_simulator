#!/bin/bash
# P4 Stage 3: decoder finetune on the trained Stage2 dynamics.
# Defaults to a memory-safe 256px run on 2x L40S.
# Override HORIZON/VAL_HORIZON/MAX_STEPS, RESUME_CKPT, and intervals as needed.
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
# Local Lightning checkpoints include OmegaConf objects and must be loaded as
# full checkpoints when resuming under PyTorch 2.6+.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

STAGE2_CKPT_DIR="$PROJECT_DIR/outputs/p4_256_stage2/2026-05-03_21-49-23/checkpoints"
DEFAULT_STAGE2_CKPT="$STAGE2_CKPT_DIR/stage2_50k.ckpt"
if [ ! -e "$DEFAULT_STAGE2_CKPT" ]; then
  ln -sf epoch=0-step=50000.ckpt "$DEFAULT_STAGE2_CKPT"
fi
STAGE2_CKPT="${STAGE2_CKPT:-$DEFAULT_STAGE2_CKPT}"
MAX_STEPS="${MAX_STEPS:-20000}"
HORIZON="${HORIZON:-4}"
VAL_HORIZON="${VAL_HORIZON:-64}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-8}"
LOG_EVERY_N_STEPS="${LOG_EVERY_N_STEPS:-20}"
CHECKPOINT_EVERY_N_STEPS="${CHECKPOINT_EVERY_N_STEPS:-5000}"
VAL_EVERY_N_STEP="${VAL_EVERY_N_STEP:-5000}"
RESUME_CKPT="${RESUME_CKPT:-}"
mkdir -p "$PROJECT_DIR/outputs/p4_256_stage3"

HYDRA_ARGS=(
  +name=p4_stage3_256
  dataset=agibot_world
  dataset.dataset_dir=$PROJECT_DIR/data/processed/agibot_train_392_256.zarr
  dataset.resolution=256
  dataset.horizon=$HORIZON
  dataset.val_horizon=$VAL_HORIZON
  algorithm.training_stage=3
  algorithm.action_dim=41
  "algorithm.load_ae='$STAGE2_CKPT'"
  experiment.num_devices=2
  experiment.training.batch_size=1
  experiment.training.optim.accumulate_grad_batches=$ACCUMULATE_GRAD_BATCHES
  experiment.training.max_steps=$MAX_STEPS
  experiment.training.log_every_n_steps=$LOG_EVERY_N_STEPS
  experiment.training.checkpointing.every_n_train_steps=$CHECKPOINT_EVERY_N_STEPS
  experiment.validation.val_every_n_step=$VAL_EVERY_N_STEP
  experiment.validation.batch_size=1
  "algorithm.metrics=[]"
  "algorithm.diffusion.attention_resolutions=[4,8]"
  wandb.mode=disabled
  wandb.entity=offline
  "hydra.run.dir=$PROJECT_DIR/outputs/p4_256_stage3/"'${now:%Y-%m-%d_%H-%M-%S}'
)

if [ -n "$RESUME_CKPT" ]; then
  HYDRA_ARGS+=("load='$RESUME_CKPT'")
fi

python -m iws_agibot.launch "${HYDRA_ARGS[@]}"
