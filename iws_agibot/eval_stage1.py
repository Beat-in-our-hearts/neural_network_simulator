"""Stage 1 AE recon eval: PSNR/SSIM on val split using a saved checkpoint.

Run on CPU to avoid disrupting an ongoing GPU training:
    CUDA_VISIBLE_DEVICES="" python -m iws_agibot.eval_stage1 \
        --ckpt /path/to/epoch=0-step=15000.ckpt \
        --run_dir /path/to/outputs/p4_256/2026-04-30_00-35-04 \
        --n_samples 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

warnings.filterwarnings("ignore", category=UserWarning)

# PyTorch 2.6 default weights_only=True rejects OmegaConf classes pickled in ckpt.
# Allowlist them so Lightning's load_from_checkpoint succeeds.
try:
    torch.serialization.add_safe_globals(
        [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, dict, list]
    )
except Exception:  # pragma: no cover
    pass

# Belt-and-suspenders: also force weights_only=False at the torch.load layer.
_orig_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    # Force weights_only=False (Lightning passes weights_only=None/True explicitly,
    # so setdefault would not help).
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat  # type: ignore[assignment]

# IWS main.py registers `eval` and `torch` resolvers for ${eval:...} interpolations.
# Replicate so OmegaConf can resolve config nodes like algorithm.num_latent_channel.
import numpy as _np  # noqa: E402

OmegaConf.register_new_resolver(
    "eval", lambda expr: eval(expr, {"np": _np}), replace=True
)
OmegaConf.register_new_resolver(
    "torch", lambda x: getattr(torch, x), replace=True
)

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/root/nas/iws_workspace")
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "third_party", "interactive_world_sim"))

# Register dataset (mirrors iws_agibot.launch)
from interactive_world_sim.experiments.exp_latent_dyn import LatentDynExperiment  # noqa
from iws_agibot.agibot_world_dataset import AgibotWorldDataset  # noqa

LatentDynExperiment.compatible_datasets["agibot_world"] = AgibotWorldDataset

from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm  # noqa
from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (  # noqa
    LatentWorldModel,
)


def psnr(gt: np.ndarray, pr: np.ndarray) -> float:
    mse = np.mean((gt - pr) ** 2)
    if mse < 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def ssim_simple(gt: np.ndarray, pr: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity as sk_ssim

        return float(sk_ssim(gt, pr, channel_axis=2, data_range=1.0))
    except Exception:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run_dir", required=True, help="Directory containing .hydra/config.yaml")
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = OmegaConf.load(os.path.join(args.run_dir, ".hydra", "config.yaml"))
    algo_cfg = cfg.algorithm
    dataset_cfg = cfg.dataset

    device = torch.device(args.device)
    print(f"[eval] device={device}  ckpt={args.ckpt}")

    t0 = time.time()
    model = LatentWorldModel.load_from_checkpoint(
        args.ckpt,
        cfg=algo_cfg,
        map_location="cpu",
        strict=False,
    ).eval()
    model.to(device)
    print(f"[eval] model loaded in {time.time() - t0:.1f}s")

    # Build val split from the same train zarr (matches what the training validator sees)
    train_ds = AgibotWorldDataset(dataset_cfg)
    val_ds = train_ds.get_validation_dataset()
    print(f"[eval] val dataset size = {len(val_ds)} sequences")

    n = min(args.n_samples, len(val_ds))
    psnrs, ssims = [], []
    rec_losses = []
    with torch.no_grad():
        for i in range(n):
            sample = val_ds[i]
            obs = sample["obs"]["head_color"].unsqueeze(0).to(device).float()  # (1, T, 3, H, W)
            B, T, C, H, W = obs.shape
            xs_norm = model.normalizer["head_color"].normalize(obs)
            xs_norm = rearrange(xs_norm, "b t c h w -> (b t) c h w")
            t_step = time.time()
            z = model.encoder_forward(xs_norm)
            xs_pred = render_img_cm(
                model, z, H, model.normalizer, num_views=1, batch_size=T
            )
            elapsed = time.time() - t_step
            xs_gt = rearrange(obs, "b t c h w -> (b t) c h w").cpu().numpy().clip(0, 1)
            xs_pred_np = xs_pred.cpu().numpy().clip(0, 1)
            for k in range(xs_pred_np.shape[0]):
                gt = xs_gt[k].transpose(1, 2, 0)
                pr = xs_pred_np[k].transpose(1, 2, 0)
                psnrs.append(psnr(gt, pr))
                ssims.append(ssim_simple(gt, pr))
                rec_losses.append(float(np.mean((gt - pr) ** 2)))
            print(
                f"[{i + 1}/{n}] T={T}  forward={elapsed:.1f}s  "
                f"running PSNR={np.mean(psnrs):.3f}dB  SSIM={np.mean(ssims):.4f}  "
                f"MSE={np.mean(rec_losses):.5f}"
            )

    print("\n=== Stage 1 Reconstruction (val split, same as training) ===")
    print(f"frames evaluated: {len(psnrs)}")
    print(f"PSNR  : {np.mean(psnrs):.3f} ± {np.std(psnrs):.3f}  dB")
    print(f"SSIM  : {np.mean(ssims):.4f} ± {np.std(ssims):.4f}")
    print(f"MSE   : {np.mean(rec_losses):.5f}")


if __name__ == "__main__":
    main()
