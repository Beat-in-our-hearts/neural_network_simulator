#!/bin/bash
# P4 Stage 2: Latent Dynamics on stage-1 frozen AE.
# 256x256, task 392, 50k steps, 2x L40S DDP.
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

STAGE1_CKPT="$PROJECT_DIR/outputs/p4_256/2026-04-30_00-35-04/checkpoints/stage1_50k.ckpt"
mkdir -p "$PROJECT_DIR/outputs/p4_256_stage2"

python -m iws_agibot.launch \
  +name=p4_stage2_256 \
  dataset=agibot_world \
  dataset.dataset_dir=$PROJECT_DIR/data/processed/agibot_train_392_256.zarr \
  dataset.resolution=256 \
  dataset.horizon=10 \
  dataset.val_horizon=200 \
  algorithm.training_stage=2 \
  algorithm.action_dim=41 \
  algorithm.load_ae=$STAGE1_CKPT \
  experiment.num_devices=2 \
  experiment.training.batch_size=1 \
  experiment.training.optim.accumulate_grad_batches=4 \
  experiment.training.max_steps=50000 \
  experiment.training.log_every_n_steps=20 \
  experiment.training.checkpointing.every_n_train_steps=5000 \
  experiment.validation.val_every_n_step=5000 \
  experiment.validation.batch_size=1 \
  'algorithm.metrics=[]' \
  'algorithm.diffusion.attention_resolutions=[4,8]' \
  wandb.mode=disabled \
  wandb.entity=offline \
  hydra.run.dir=$PROJECT_DIR/outputs/p4_256_stage2/'${now:%Y-%m-%d_%H-%M-%S}'
