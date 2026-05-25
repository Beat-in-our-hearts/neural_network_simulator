"""Verify IWS checkpoints and save visual comparisons on the validation split.

Examples:
    python -m iws_agibot.visualize_weights \
        --ckpt outputs/p4_256/2026-04-30_00-35-04/checkpoints/stage1_50k.ckpt \
        --run-dir outputs/p4_256/2026-04-30_00-35-04 \
        --out-dir outputs/weight_verification/p4_stage1_256 \
        --n-samples 2 --device cuda

    python -m iws_agibot.visualize_weights \
        --ckpt outputs/p4_256_stage2/2026-05-03_21-49-23/checkpoints/epoch=0-step=50000.ckpt \
        --run-dir outputs/p4_256_stage2/2026-05-03_21-49-23 \
        --out-dir outputs/weight_verification/p4_stage2_256 \
        --n-samples 1 --rollout-frames 8 --device cuda
"""
from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from omegaconf.nodes import AnyNode

warnings.filterwarnings("ignore", category=UserWarning)

# PyTorch 2.6 defaults to weights_only=True, which rejects OmegaConf objects
# pickled inside older Lightning checkpoints.
try:
    torch.serialization.add_safe_globals(
        [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, dict, list]
    )
except Exception:  # pragma: no cover
    pass

_orig_torch_load = torch.load


def _torch_load_compat(*args: Any, **kwargs: Any) -> Any:
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat  # type: ignore[assignment]

import numpy as _np  # noqa: E402

OmegaConf.register_new_resolver(
    "eval", lambda expr: eval(expr, {"np": _np}), replace=True
)
OmegaConf.register_new_resolver("torch", lambda x: getattr(torch, x), replace=True)

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/root/nas/iws_workspace")
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "third_party", "interactive_world_sim"))


class _UnavailableMetric:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("FID/LPIPS/FVD metrics are disabled in visualize_weights.py")


class _LightweightLightningModule(torch.nn.Module):
    """Small inference-only substitute for LightningModule.

    The IWS model inherits from Lightning only for training/checkpoint plumbing.
    Visualization only needs nn.Module behavior plus checkpoint state loading.
    """

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device | None = None,
        strict: bool = True,
        **kwargs: Any,
    ) -> Any:
        cfg = kwargs.get("cfg")
        if cfg is None:
            raise ValueError("load_from_checkpoint requires cfg=... for IWS models")
        model = cls(cfg)
        checkpoint = torch.load(str(checkpoint_path), map_location=map_location or "cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        model._checkpoint_load_report = model.load_state_dict(state_dict, strict=strict)
        return model

    @property
    def device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return torch.float32

    def log(self, *args: Any, **kwargs: Any) -> None:
        return None


def _install_lightweight_iws_stubs() -> None:
    """Avoid importing torchmetrics/transformers for visualization-only inference."""
    lightning_mod = types.ModuleType("lightning")
    pytorch_mod = types.ModuleType("lightning.pytorch")
    utilities_mod = types.ModuleType("lightning.pytorch.utilities")
    types_mod = types.ModuleType("lightning.pytorch.utilities.types")
    lightning_mod.__spec__ = importlib.machinery.ModuleSpec("lightning", loader=None)
    pytorch_mod.__spec__ = importlib.machinery.ModuleSpec("lightning.pytorch", loader=None)
    utilities_mod.__spec__ = importlib.machinery.ModuleSpec(
        "lightning.pytorch.utilities", loader=None
    )
    types_mod.__spec__ = importlib.machinery.ModuleSpec(
        "lightning.pytorch.utilities.types", loader=None
    )

    pytorch_mod.LightningModule = _LightweightLightningModule
    types_mod.STEP_OUTPUT = Any
    utilities_mod.types = types_mod
    pytorch_mod.utilities = utilities_mod
    lightning_mod.pytorch = pytorch_mod
    sys.modules["lightning"] = lightning_mod
    sys.modules["lightning.pytorch"] = pytorch_mod
    sys.modules["lightning.pytorch.utilities"] = utilities_mod
    sys.modules["lightning.pytorch.utilities.types"] = types_mod

    wandb_mod = types.ModuleType("wandb")
    wandb_mod.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)
    wandb_mod.Video = lambda *args, **kwargs: None
    sys.modules["wandb"] = wandb_mod

    metrics_mod = types.ModuleType("interactive_world_sim.algorithms.common.metrics")
    metrics_mod.FrechetInceptionDistance = _UnavailableMetric
    metrics_mod.FrechetVideoDistance = _UnavailableMetric
    metrics_mod.LearnedPerceptualImagePatchSimilarity = _UnavailableMetric
    sys.modules["interactive_world_sim.algorithms.common.metrics"] = metrics_mod

    logging_mod = types.ModuleType("interactive_world_sim.utils.logging_utils")
    logging_mod.get_validation_metrics_for_videos = lambda *args, **kwargs: {}
    logging_mod.log_video = lambda *args, **kwargs: None
    sys.modules["interactive_world_sim.utils.logging_utils"] = logging_mod


_install_lightweight_iws_stubs()

from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm  # noqa: E402
from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (  # noqa: E402
    LatentWorldModel,
)

from iws_agibot.agibot_world_dataset import AgibotWorldDataset  # noqa: E402


def psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt - pred) ** 2))
    if mse < 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def chw_float_to_rgb_uint8(img: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().float().numpy()
    else:
        arr = img
    if arr.ndim != 3:
        raise ValueError(f"Expected CHW image, got shape {arr.shape}")
    arr = np.moveaxis(arr, 0, -1)
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def diff_heatmap(gt: np.ndarray, pred: np.ndarray, scale: float = 4.0) -> np.ndarray:
    if gt.shape != pred.shape:
        raise ValueError(f"Diff inputs must have the same shape, got {gt.shape} and {pred.shape}")
    err = np.abs(gt.astype(np.float32) - pred.astype(np.float32)).mean(axis=2)
    err = np.clip(err * scale, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(err, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)


def add_header(img: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    header = np.full((height, img.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        header,
        text,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([header, img], axis=0)


def save_rgb(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def save_mp4(path: Path, frames: list[np.ndarray], fps: int = 6) -> bool:
    if not frames:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        return False
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return True


def _blank_tile(shape: tuple[int, int, int]) -> np.ndarray:
    return np.full(shape, 245, dtype=np.uint8)


def build_comparison_grid(
    gt: list[np.ndarray],
    pred: list[np.ndarray],
    pred_name: str,
    diff_imgs: list[np.ndarray] | None = None,
    start_t: int = 0,
    grid_cols: int = 8,
) -> np.ndarray:
    if not gt or len(gt) != len(pred):
        raise ValueError("GT and prediction image lists must be non-empty and aligned")
    if diff_imgs is not None and len(diff_imgs) != len(gt):
        raise ValueError("Diff image list must match GT/prediction length")
    if grid_cols <= 0:
        raise ValueError("grid_cols must be positive")

    frame_shape = gt[0].shape
    chunks = []
    for chunk_start in range(0, len(gt), grid_cols):
        chunk_end = min(chunk_start + grid_cols, len(gt))
        rows = []
        row_specs = [
            ("GT", gt[chunk_start:chunk_end]),
            (pred_name, pred[chunk_start:chunk_end]),
        ]
        if diff_imgs is not None:
            row_specs.append(("Diff", diff_imgs[chunk_start:chunk_end]))

        for label, imgs in row_specs:
            tiles = [
                add_header(img, f"{label} t={start_t + chunk_start + i}")
                for i, img in enumerate(imgs)
            ]
            for _ in range(grid_cols - len(tiles)):
                tiles.append(add_header(_blank_tile(frame_shape), ""))
            rows.append(np.concatenate(tiles, axis=1))
        chunks.append(np.concatenate(rows, axis=0))
    return np.concatenate(chunks, axis=0)


def save_comparison_grid(
    path: Path,
    gt: list[np.ndarray],
    pred: list[np.ndarray],
    pred_name: str,
    diff_imgs: list[np.ndarray] | None = None,
    start_t: int = 0,
    grid_cols: int = 8,
) -> None:
    grid = build_comparison_grid(
        gt,
        pred,
        pred_name,
        diff_imgs=diff_imgs,
        start_t=start_t,
        grid_cols=grid_cols,
    )
    save_rgb(path, grid)


def sample_video_frames(
    gt: list[np.ndarray],
    pred: list[np.ndarray],
    pred_name: str,
    diff_imgs: list[np.ndarray] | None = None,
    start_t: int = 0,
) -> list[np.ndarray]:
    frames = []
    for i, (gt_img, pred_img) in enumerate(zip(gt, pred, strict=True)):
        panels = [gt_img, pred_img]
        header = f"GT | {pred_name}"
        if diff_imgs is not None:
            panels.append(diff_imgs[i])
            header += " | Diff"
        side_by_side = np.concatenate(panels, axis=1)
        frames.append(add_header(side_by_side, f"{header}   t={start_t + i}"))
    return frames


def load_cfg(run_dir: Path) -> Any:
    cfg_path = run_dir / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing Hydra config: {cfg_path}")
    return OmegaConf.load(cfg_path)


def load_model(ckpt: Path, cfg: Any, device: torch.device) -> LatentWorldModel:
    t0 = time.time()
    model = LatentWorldModel.load_from_checkpoint(
        str(ckpt), cfg=cfg.algorithm, map_location="cpu", strict=False
    ).eval()
    model.to(device)
    print(
        f"[load] stage={model.training_stage} device={device} "
        f"loaded_in={time.time() - t0:.1f}s"
    )
    return model


def load_val_dataset(cfg: Any, min_val_horizon: int | None = None) -> AgibotWorldDataset:
    if min_val_horizon is not None:
        current = int(cfg.dataset.get("val_horizon", cfg.dataset.horizon))
        if current < min_val_horizon:
            cfg.dataset.val_horizon = int(min_val_horizon)
            print(f"[data] override val_horizon={cfg.dataset.val_horizon}")
    train_ds = AgibotWorldDataset(cfg.dataset)
    val_ds = train_ds.get_validation_dataset()
    print(f"[data] val_sequences={len(val_ds)} dataset={cfg.dataset.dataset_dir}")
    return val_ds


@torch.no_grad()
def verify_reconstruction(
    model: LatentWorldModel,
    val_ds: AgibotWorldDataset,
    out_dir: Path,
    n_samples: int,
    max_frames: int,
    device: torch.device,
    render_batch_size: int,
    grid_cols: int,
    diff_scale: float,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    all_psnr: list[float] = []
    all_mse: list[float] = []

    for sample_idx in range(min(n_samples, len(val_ds))):
        sample = val_ds[sample_idx]
        obs = sample["obs"]["head_color"][:max_frames].unsqueeze(0).to(device).float()
        _, t_steps, _, height, _ = obs.shape

        xs_norm = model.normalizer["head_color"].normalize(obs)
        xs_norm = rearrange(xs_norm, "b t c h w -> (b t) c h w")

        t0 = time.time()
        latent = model.encoder_forward(xs_norm)
        pred = render_img_cm(
            model,
            latent,
            height,
            model.normalizer,
            num_views=model.num_views,
            batch_size=render_batch_size,
        )
        elapsed = time.time() - t0

        gt_flat = rearrange(obs, "b t c h w -> (b t) c h w").detach().cpu()
        pred_cpu = pred.detach().cpu().clamp(0, 1)

        gt_imgs = [chw_float_to_rgb_uint8(gt_flat[i]) for i in range(t_steps)]
        pred_imgs = [chw_float_to_rgb_uint8(pred_cpu[i]) for i in range(t_steps)]
        diff_imgs = [
            diff_heatmap(gt_img, pred_img, scale=diff_scale)
            for gt_img, pred_img in zip(gt_imgs, pred_imgs, strict=True)
        ]

        sample_psnr = []
        sample_mse = []
        for gt_t, pred_t in zip(gt_flat.numpy(), pred_cpu.numpy(), strict=True):
            gt_hwc = np.moveaxis(gt_t, 0, -1).clip(0, 1)
            pred_hwc = np.moveaxis(pred_t, 0, -1).clip(0, 1)
            mse = float(np.mean((gt_hwc - pred_hwc) ** 2))
            sample_mse.append(mse)
            sample_psnr.append(psnr(gt_hwc, pred_hwc))

        png_path = out_dir / f"sample_{sample_idx:03d}_stage1_recon.png"
        mp4_path = out_dir / f"sample_{sample_idx:03d}_stage1_recon.mp4"
        save_comparison_grid(
            png_path,
            gt_imgs,
            pred_imgs,
            "Recon",
            diff_imgs=diff_imgs,
            grid_cols=grid_cols,
        )
        mp4_ok = save_mp4(
            mp4_path, sample_video_frames(gt_imgs, pred_imgs, "Recon", diff_imgs)
        )

        all_psnr.extend(sample_psnr)
        all_mse.extend(sample_mse)
        item = {
            "sample_idx": sample_idx,
            "frames": t_steps,
            "psnr_mean": float(np.mean(sample_psnr)),
            "mse_mean": float(np.mean(sample_mse)),
            "psnr_by_frame": [float(x) for x in sample_psnr],
            "mse_by_frame": [float(x) for x in sample_mse],
            "forward_seconds": elapsed,
            "png": str(png_path),
            "mp4": str(mp4_path) if mp4_ok else None,
        }
        results.append(item)
        print(
            f"[stage1] sample={sample_idx} frames={t_steps} "
            f"psnr={item['psnr_mean']:.3f} mse={item['mse_mean']:.6f} "
            f"forward={elapsed:.1f}s"
        )

    return {
        "mode": "stage1_reconstruction",
        "samples": results,
        "frames": len(all_psnr),
        "psnr_mean": float(np.mean(all_psnr)) if all_psnr else None,
        "psnr_std": float(np.std(all_psnr)) if all_psnr else None,
        "mse_mean": float(np.mean(all_mse)) if all_mse else None,
        "grid_cols": grid_cols,
        "diff_scale": diff_scale,
    }


@torch.no_grad()
def verify_rollout(
    model: LatentWorldModel,
    val_ds: AgibotWorldDataset,
    out_dir: Path,
    n_samples: int,
    rollout_frames: int,
    device: torch.device,
    render_batch_size: int,
    grid_cols: int,
    diff_scale: float,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    all_psnr: list[float] = []
    all_mse: list[float] = []

    for sample_idx in range(min(n_samples, len(val_ds))):
        sample = val_ds[sample_idx]
        obs = sample["obs"]["head_color"].to(device).float()
        action = sample["action"].to(device).float()
        n_future = min(rollout_frames, obs.shape[0] - 1, action.shape[0] - 1)
        if n_future <= 0:
            continue

        height = int(obs.shape[-1])
        obs_context = obs[:1].unsqueeze(0)
        obs_context_norm = model.normalizer["head_color"].normalize(obs_context)
        z_context = model.encoder_forward(
            rearrange(obs_context_norm, "b t c h w -> (b t) c h w")
        )
        z_context = rearrange(z_context, "(b t) c h w -> b t c h w", b=1)

        action_norm = model.normalizer["action"].normalize(action.unsqueeze(0))
        action_driver = action_norm[:, 1 : 1 + n_future]
        action_driver = F.pad(action_driver, (0, 0, 0, 1), mode="replicate")

        t0 = time.time()
        z_pred = model.dynamics_forward(z_context, action_driver)
        pred = render_img_cm(
            model,
            rearrange(z_pred, "b t c h w -> (b t) c h w"),
            height,
            model.normalizer,
            num_views=model.num_views,
            batch_size=render_batch_size,
        )
        elapsed = time.time() - t0

        gt_future = obs[1 : 1 + n_future].detach().cpu()
        pred_cpu = pred.detach().cpu().clamp(0, 1)

        gt_imgs = [chw_float_to_rgb_uint8(gt_future[i]) for i in range(n_future)]
        pred_imgs = [chw_float_to_rgb_uint8(pred_cpu[i]) for i in range(n_future)]
        diff_imgs = [
            diff_heatmap(gt_img, pred_img, scale=diff_scale)
            for gt_img, pred_img in zip(gt_imgs, pred_imgs, strict=True)
        ]

        sample_psnr = []
        sample_mse = []
        for gt_t, pred_t in zip(gt_future.numpy(), pred_cpu.numpy(), strict=True):
            gt_hwc = np.moveaxis(gt_t, 0, -1).clip(0, 1)
            pred_hwc = np.moveaxis(pred_t, 0, -1).clip(0, 1)
            mse = float(np.mean((gt_hwc - pred_hwc) ** 2))
            sample_mse.append(mse)
            sample_psnr.append(psnr(gt_hwc, pred_hwc))

        png_path = out_dir / f"sample_{sample_idx:03d}_stage2_rollout.png"
        mp4_path = out_dir / f"sample_{sample_idx:03d}_stage2_rollout.mp4"
        save_comparison_grid(
            png_path,
            gt_imgs,
            pred_imgs,
            "Pred",
            diff_imgs=diff_imgs,
            start_t=1,
            grid_cols=grid_cols,
        )
        mp4_ok = save_mp4(
            mp4_path, sample_video_frames(gt_imgs, pred_imgs, "Pred", diff_imgs, 1)
        )

        all_psnr.extend(sample_psnr)
        all_mse.extend(sample_mse)
        item = {
            "sample_idx": sample_idx,
            "future_frames": n_future,
            "psnr_mean": float(np.mean(sample_psnr)),
            "mse_mean": float(np.mean(sample_mse)),
            "psnr_by_frame": [float(x) for x in sample_psnr],
            "mse_by_frame": [float(x) for x in sample_mse],
            "forward_seconds": elapsed,
            "png": str(png_path),
            "mp4": str(mp4_path) if mp4_ok else None,
        }
        results.append(item)
        print(
            f"[stage2] sample={sample_idx} future={n_future} "
            f"psnr={item['psnr_mean']:.3f} mse={item['mse_mean']:.6f} "
            f"forward={elapsed:.1f}s"
        )

    return {
        "mode": "stage2_rollout",
        "samples": results,
        "frames": len(all_psnr),
        "psnr_mean": float(np.mean(all_psnr)) if all_psnr else None,
        "psnr_std": float(np.std(all_psnr)) if all_psnr else None,
        "mse_mean": float(np.mean(all_mse)) if all_mse else None,
        "grid_cols": grid_cols,
        "diff_scale": diff_scale,
    }


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[device] cuda requested but unavailable; falling back to cpu")
        return torch.device("cpu")
    return torch.device(device_arg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=["auto", "stage1", "stage2"], default="auto")
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--rollout-frames", type=int, default=8)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--diff-scale", type=float, default=4.0)
    parser.add_argument("--render-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_cfg(args.run_dir)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[verify] ckpt={args.ckpt}")
    print(f"[verify] run_dir={args.run_dir}")
    print(f"[verify] out_dir={args.out_dir}")

    model = load_model(args.ckpt, cfg, device)

    mode = args.mode
    if mode == "auto":
        mode = "stage1" if int(model.training_stage) == 1 else "stage2"
    min_val_horizon = args.max_frames if mode == "stage1" else args.rollout_frames + 1
    val_ds = load_val_dataset(cfg, min_val_horizon=min_val_horizon)

    if mode == "stage1":
        summary = verify_reconstruction(
            model,
            val_ds,
            args.out_dir,
            args.n_samples,
            args.max_frames,
            device,
            args.render_batch_size,
            args.grid_cols,
            args.diff_scale,
        )
    else:
        summary = verify_rollout(
            model,
            val_ds,
            args.out_dir,
            args.n_samples,
            args.rollout_frames,
            device,
            args.render_batch_size,
            args.grid_cols,
            args.diff_scale,
        )

    summary.update(
        {
            "ckpt": str(args.ckpt),
            "run_dir": str(args.run_dir),
            "training_stage": int(model.training_stage),
            "device": str(device),
            "seed": args.seed,
        }
    )
    summary_path = args.out_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] wrote {summary_path}")


if __name__ == "__main__":
    main()
