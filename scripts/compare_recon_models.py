#!/usr/bin/env python3
"""Compare reconstruction models on the same diverse Zarr frame sample."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from diffusers import AutoencoderDC
from einops import rearrange
from omegaconf import OmegaConf
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig
from omegaconf.nodes import AnyNode
from PIL import Image, ImageDraw

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/root/nas/iws_workspace")
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "third_party", "interactive_world_sim"))

try:
    torch.serialization.add_safe_globals(
        [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, dict, list]
    )
except Exception:
    pass

_orig_torch_load = torch.load


def _torch_load_compat(*args: Any, **kwargs: Any) -> Any:
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat  # type: ignore[assignment]
OmegaConf.register_new_resolver(
    "eval", lambda expr: eval(expr, {"np": np}), replace=True
)
OmegaConf.register_new_resolver(
    "torch", lambda x: getattr(torch, x), replace=True
)

from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm  # noqa: E402
from interactive_world_sim.algorithms.latent_dynamics.latent_world_model import (  # noqa: E402
    LatentWorldModel,
)


@dataclass(frozen=True)
class FrameRef:
    index: int
    episode: int
    frame: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--key", default="head_color")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=180)
    parser.add_argument("--grid-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--iws-render-batch-size", type=int, default=4)
    parser.add_argument("--dcae-model-dir", type=Path)
    parser.add_argument("--stage1-ckpt", type=Path)
    parser.add_argument("--stage1-run-dir", type=Path)
    parser.add_argument("--stage3-ckpt", type=Path)
    parser.add_argument("--stage3-run-dir", type=Path)
    return parser.parse_args()


def ssim_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    channel = x.shape[1]
    coords = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    gauss = torch.exp(-(coords**2) / (2 * 1.5**2))
    gauss = gauss / gauss.sum()
    window = (gauss[:, None] @ gauss[None, :]).expand(channel, 1, 11, 11)

    mu_x = F.conv2d(x, window, padding=5, groups=channel)
    mu_y = F.conv2d(y, window, padding=5, groups=channel)
    mu_x2 = mu_x.square()
    mu_y2 = mu_y.square()
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=5, groups=channel) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=5, groups=channel) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=5, groups=channel) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim.flatten(1).mean(dim=1)


def sample_diverse_indices(episode_ends: np.ndarray, total: int, seed: int) -> list[FrameRef]:
    rng = np.random.default_rng(seed)
    starts = np.concatenate([[0], episode_ends[:-1]])
    refs: list[FrameRef] = []
    order = rng.permutation(len(episode_ends))
    while len(refs) < total:
        for ep in order:
            start = int(starts[ep])
            end = int(episode_ends[ep])
            if end <= start:
                continue
            frame = int(rng.integers(0, end - start))
            refs.append(FrameRef(index=start + frame, episode=int(ep), frame=frame))
            if len(refs) >= total:
                break
        order = rng.permutation(len(episode_ends))
    return refs


def load_uint8_frames(arr: zarr.Array, refs: list[FrameRef]) -> np.ndarray:
    return np.stack([arr[ref.index] for ref in refs], axis=0)


def to_chw01(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(frames).to(device=device, dtype=torch.float32)
    return x.permute(0, 3, 1, 2).contiguous() / 255.0


def to_dcae_input(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return to_chw01(frames, device) * 2.0 - 1.0


def tensor01_to_uint8(x: torch.Tensor) -> np.ndarray:
    x = x.detach().clamp(0, 1).mul(255).round().byte()
    return x.permute(0, 2, 3, 1).cpu().numpy()


def evaluate_metrics(gt_uint8: np.ndarray, pred_uint8: np.ndarray, device: torch.device) -> dict[str, float]:
    gt = to_chw01(gt_uint8, device)
    pred = to_chw01(pred_uint8, device)
    diff = pred - gt
    mse = diff.square().mean().item()
    mae = diff.abs().mean().item()
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    ssim = ssim_batch(gt, pred).mean().item()
    return {"mse_0_1": mse, "mae_0_1": mae, "psnr_db": psnr, "ssim": ssim}


@torch.no_grad()
def eval_dcae(
    model_dir: Path,
    frames: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, tuple[int, ...], float]:
    t0 = time.time()
    model = AutoencoderDC.from_pretrained(str(model_dir), torch_dtype=torch.float32)
    model = model.to(device).eval()
    preds: list[np.ndarray] = []
    latent_shape: tuple[int, ...] | None = None
    for start in range(0, len(frames), batch_size):
        x = to_dcae_input(frames[start : start + batch_size], device)
        z = model.encode(x).latent
        y = model.decode(z).sample
        if latent_shape is None:
            latent_shape = tuple(z.shape[1:])
        preds.append(tensor01_to_uint8((y + 1.0) * 0.5))
    elapsed = time.time() - t0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(preds, axis=0), latent_shape or (), elapsed


def load_iws_model(ckpt: Path, run_dir: Path, device: torch.device) -> LatentWorldModel:
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    algo_cfg = cfg.algorithm
    algo_cfg.load_ae = None
    model = LatentWorldModel.load_from_checkpoint(
        str(ckpt),
        cfg=algo_cfg,
        map_location="cpu",
        strict=False,
    ).eval()
    return model.to(device)


@torch.no_grad()
def eval_iws(
    name: str,
    ckpt: Path,
    run_dir: Path,
    frames: np.ndarray,
    key: str,
    device: torch.device,
    batch_size: int,
    render_batch_size: int,
    seed: int,
) -> tuple[np.ndarray, tuple[int, ...], float]:
    t0 = time.time()
    model = load_iws_model(ckpt, run_dir, device)
    height = int(frames.shape[1])
    preds: list[np.ndarray] = []
    latent_shape: tuple[int, ...] | None = None
    for start in range(0, len(frames), batch_size):
        torch.manual_seed(seed + start)
        obs = to_chw01(frames[start : start + batch_size], device)
        xs_norm = model.normalizer[key].normalize(obs)
        latent = model.encoder_forward(xs_norm)
        if latent_shape is None:
            latent_shape = tuple(latent.shape[1:])
        pred = render_img_cm(
            model,
            latent,
            height,
            model.normalizer,
            num_views=model.num_views,
            batch_size=render_batch_size,
        )
        preds.append(tensor01_to_uint8(pred))
    elapsed = time.time() - t0
    print(f"[{name}] evaluated {len(frames)} frames in {elapsed:.1f}s")
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(preds, axis=0), latent_shape or (), elapsed


def diff_img(gt: np.ndarray, pred: np.ndarray, scale: float = 4.0) -> np.ndarray:
    return np.clip(np.abs(gt.astype(np.int16) - pred.astype(np.int16)) * scale, 0, 255).astype(np.uint8)


def save_grid(path: Path, refs: list[FrameRef], originals: np.ndarray, preds: dict[str, np.ndarray], include_diff: bool) -> None:
    rows = len(refs)
    h, w = originals.shape[1:3]
    label_h = 24
    names = list(preds.keys())
    cols = 1 + (len(names) * (2 if include_diff else 1))
    canvas = Image.new("RGB", (w * cols, rows * (h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, ref in enumerate(refs):
        y0 = row * (h + label_h)
        panels: list[tuple[str, np.ndarray]] = [
            (f"orig ep{ref.episode} f{ref.frame}", originals[row])
        ]
        for name in names:
            panels.append((name, preds[name][row]))
            if include_diff:
                panels.append((f"{name} diffx4", diff_img(originals[row], preds[name][row])))
        for col, (title, panel) in enumerate(panels):
            x0 = col * w
            draw.text((x0 + 5, y0 + 5), title, fill=(0, 0, 0))
            canvas.paste(Image.fromarray(panel), (x0, y0 + label_h))
    canvas.save(path)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = zarr.open(str(args.zarr), mode="r")
    arr = root["data"][args.key]
    episode_ends = root["meta"]["episode_ends"][:]
    refs = sample_diverse_indices(episode_ends, args.num_frames, args.seed)
    grid_refs = refs[: min(args.grid_samples, len(refs))]
    frames = load_uint8_frames(arr, refs)
    grid_frames = frames[: len(grid_refs)]

    (args.out_dir / "sample_refs.json").write_text(
        json.dumps([ref.__dict__ for ref in refs], indent=2) + "\n"
    )

    preds: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {
        "zarr": str(args.zarr.resolve()),
        "key": args.key,
        "num_frames": len(refs),
        "episodes_covered": len(set(ref.episode for ref in refs)),
        "seed": args.seed,
        "input_shape": [3, int(arr.shape[1]), int(arr.shape[2])],
        "models": {},
    }

    if args.dcae_model_dir:
        pred, latent_shape, elapsed = eval_dcae(args.dcae_model_dir, frames, device, args.batch_size)
        preds["dc_ae_f32c32"] = pred[: len(grid_refs)]
        summary["models"]["dc_ae_f32c32"] = {
            "latent_shape_per_frame": list(latent_shape),
            "elapsed_seconds": elapsed,
            **evaluate_metrics(frames, pred, device),
        }

    if args.stage1_ckpt and args.stage1_run_dir:
        pred, latent_shape, elapsed = eval_iws(
            "iws_stage1",
            args.stage1_ckpt,
            args.stage1_run_dir,
            frames,
            args.key,
            device,
            args.batch_size,
            args.iws_render_batch_size,
            args.seed,
        )
        preds["iws_stage1"] = pred[: len(grid_refs)]
        summary["models"]["iws_stage1"] = {
            "ckpt": str(args.stage1_ckpt),
            "latent_shape_per_frame": list(latent_shape),
            "elapsed_seconds": elapsed,
            **evaluate_metrics(frames, pred, device),
        }

    if args.stage3_ckpt and args.stage3_run_dir:
        pred, latent_shape, elapsed = eval_iws(
            "iws_stage3",
            args.stage3_ckpt,
            args.stage3_run_dir,
            frames,
            args.key,
            device,
            args.batch_size,
            args.iws_render_batch_size,
            args.seed + 10000,
        )
        preds["iws_stage3"] = pred[: len(grid_refs)]
        summary["models"]["iws_stage3"] = {
            "ckpt": str(args.stage3_ckpt),
            "latent_shape_per_frame": list(latent_shape),
            "elapsed_seconds": elapsed,
            **evaluate_metrics(frames, pred, device),
        }

    save_grid(args.out_dir / "compare_grid.png", grid_refs, grid_frames, preds, include_diff=False)
    save_grid(args.out_dir / "compare_diff_grid.png", grid_refs, grid_frames, preds, include_diff=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
