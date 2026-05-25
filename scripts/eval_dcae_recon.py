#!/usr/bin/env python3
"""Evaluate DC-AE reconstruction on an IWS-style Zarr image array."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from diffusers import AutoencoderDC
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--key", default="head_color")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grid-samples", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def ssim_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Simple 11x11 Gaussian-window SSIM on [0, 1] tensors."""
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


def to_model_input(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(frames).to(device=device, dtype=torch.float32)
    x = x.permute(0, 3, 1, 2).contiguous() / 127.5 - 1.0
    return x


def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    x = x.detach().clamp(0, 1).mul(255).round().byte()
    return x.permute(0, 2, 3, 1).cpu().numpy()


def save_grid(path: Path, originals: np.ndarray, recons: np.ndarray) -> None:
    rows = min(len(originals), len(recons))
    h, w = originals.shape[1:3]
    label_h = 22
    canvas = Image.new("RGB", (w * 3, rows * (h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    headers = ("original", "reconstruction", "abs diff x4")
    for row in range(rows):
        diff = np.clip(np.abs(originals[row].astype(np.int16) - recons[row].astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        panels = (originals[row], recons[row], diff)
        y0 = row * (h + label_h)
        for col, panel in enumerate(panels):
            x0 = col * w
            draw.text((x0 + 6, y0 + 4), headers[col], fill=(0, 0, 0))
            canvas.paste(Image.fromarray(panel), (x0, y0 + label_h))
    canvas.save(path)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    root = zarr.open(str(args.zarr), mode="r")
    arr = root["data"][args.key]
    total = int(arr.shape[0])
    count = min(args.num_frames, total)
    indices = np.linspace(0, total - 1, count, dtype=np.int64)

    ae = AutoencoderDC.from_pretrained(str(args.model_dir), torch_dtype=torch.float32)
    ae = ae.to(device).eval()

    mse_sum = 0.0
    mae_sum = 0.0
    ssim_sum = 0.0
    pixel_count = 0
    image_count = 0
    latent_shape: tuple[int, ...] | None = None
    grid_orig: list[np.ndarray] = []
    grid_recon: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, count, args.batch_size):
            batch_indices = indices[start : start + args.batch_size]
            frames = np.stack([arr[int(i)] for i in batch_indices], axis=0)
            x = to_model_input(frames, device)
            z = ae.encode(x).latent
            y = ae.decode(z).sample
            if latent_shape is None:
                latent_shape = tuple(z.shape[1:])

            x01 = (x + 1.0) * 0.5
            y01 = ((y + 1.0) * 0.5).clamp(0, 1)
            diff = y01 - x01
            mse_sum += diff.square().sum().item()
            mae_sum += diff.abs().sum().item()
            ssim_sum += ssim_batch(x01, y01).sum().item()
            pixel_count += diff.numel()
            image_count += diff.shape[0]

            if len(grid_orig) < args.grid_samples:
                remaining = args.grid_samples - len(grid_orig)
                grid_orig.extend(frames[:remaining])
                grid_recon.extend(tensor_to_uint8(y01[:remaining]))

    mse = mse_sum / pixel_count
    mae = mae_sum / pixel_count
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    ssim = ssim_sum / image_count
    metrics = {
        "model_dir": str(args.model_dir.resolve()),
        "zarr": str(args.zarr.resolve()),
        "key": args.key,
        "num_frames": image_count,
        "input_shape": [3, int(arr.shape[1]), int(arr.shape[2])],
        "latent_shape_per_frame": list(latent_shape or ()),
        "mse_0_1": mse,
        "mae_0_1": mae,
        "psnr_db": psnr,
        "ssim": ssim,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_grid(args.out_dir / "recon_grid.png", np.stack(grid_orig), np.stack(grid_recon))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
