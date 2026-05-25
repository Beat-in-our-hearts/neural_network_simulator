#!/bin/bash
# P3 sanity training: 64x64 latent world model, Stage 1 (autoencoder) only, ~2k steps.
set -e
export PATH="$HOME/.local/bin:$PATH"
export PROJECT_DIR=/root/nas/iws_workspace
cd "$PROJECT_DIR"
source env/.venv/bin/activate

# Place our agibot_world dataset config inside IWS's configurations/dataset/ via symlink so Hydra finds it.
IWS_CFG_DIR="$PROJECT_DIR/third_party/interactive_world_sim/configurations/dataset"
ln -sf "$PROJECT_DIR/configs/dataset/agibot_world.yaml" "$IWS_CFG_DIR/agibot_world.yaml"

export PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/third_party/interactive_world_sim:$PYTHONPATH"

# Output directory inside our workspace (not third_party)
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export CUDA_VISIBLE_DEVICES=0  # single-GPU; avoids Lightning DDP spawning re-runs of the launcher

mkdir -p "$PROJECT_DIR/outputs/sanity_64"

python -m iws_agibot.launch \
  +name=sanity_64 \
  dataset=agibot_world \
  dataset.dataset_dir=$PROJECT_DIR/data/processed/agibot_train_64.zarr \
  dataset.resolution=64 \
  dataset.horizon=8 \
  dataset.val_horizon=8 \
  algorithm.training_stage=1 \
  algorithm.action_dim=41 \
  experiment.training.batch_size=4 \
  experiment.training.max_steps=2000 \
  experiment.training.log_every_n_steps=10 \
  experiment.training.checkpointing.every_n_train_steps=1000 \
  experiment.validation.val_every_n_step=1000 \
  'algorithm.metrics=[]' \
  wandb.mode=disabled \
  wandb.entity=offline \
  hydra.run.dir=$PROJECT_DIR/outputs/sanity_64/'${now:%Y-%m-%d_%H-%M-%S}'
