"""Evaluation metrics for Stage2 rollout videos.

The helpers here keep pixel metrics dependency-light and treat LPIPS/FID/FVD as
optional backends. Optional metric failures are reported explicitly so batch
evaluation can continue on systems without the heavier assets installed.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import torch


def _as_numpy_nchw(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float().numpy()
    else:
        arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 5:
        # (T, B, C, H, W) -> (T*B, C, H, W)
        arr = np.transpose(arr, (0, 1, 2, 3, 4)).reshape(-1, *arr.shape[2:])
    if arr.ndim != 4:
        raise ValueError(f"Expected NCHW or TBCHW tensor, got shape {arr.shape}")
    if arr.shape[1] not in (1, 3):
        raise ValueError(f"Expected channel dimension at axis 1, got shape {arr.shape}")
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range**2) / mse))


def _ssim_one(pred: np.ndarray, gt: np.ndarray) -> float:
    if np.array_equal(pred, gt):
        return 1.0
    try:
        from skimage.metrics import structural_similarity

        pred_hwc = np.moveaxis(pred, 0, -1)
        gt_hwc = np.moveaxis(gt, 0, -1)
        win_size = min(7, pred_hwc.shape[0], pred_hwc.shape[1])
        if win_size % 2 == 0:
            win_size -= 1
        return float(
            structural_similarity(
                gt_hwc,
                pred_hwc,
                channel_axis=2,
                data_range=1.0,
                win_size=max(win_size, 3),
            )
        )
    except Exception:
        return float("nan")


def _uiqi_one(pred: np.ndarray, gt: np.ndarray) -> float:
    if np.array_equal(pred, gt):
        return 1.0
    x = gt.reshape(-1).astype(np.float64)
    y = pred.reshape(-1).astype(np.float64)
    mux = x.mean()
    muy = y.mean()
    vx = x.var()
    vy = y.var()
    cov = ((x - mux) * (y - muy)).mean()
    denom = (vx + vy) * (mux * mux + muy * muy)
    if abs(denom) < 1e-12:
        return 0.0
    return float((4.0 * cov * mux * muy) / denom)


def compute_pixel_metrics(
    pred: np.ndarray | torch.Tensor,
    gt: np.ndarray | torch.Tensor,
) -> dict[str, float | int]:
    pred_nchw = _as_numpy_nchw(pred)
    gt_nchw = _as_numpy_nchw(gt)
    if pred_nchw.shape != gt_nchw.shape:
        raise ValueError(f"Metric inputs must match, got {pred_nchw.shape} and {gt_nchw.shape}")

    per_frame_mse = ((pred_nchw - gt_nchw) ** 2).mean(axis=(1, 2, 3))
    ssim_values = [_ssim_one(p, g) for p, g in zip(pred_nchw, gt_nchw, strict=True)]
    uiqi_values = [_uiqi_one(p, g) for p, g in zip(pred_nchw, gt_nchw, strict=True)]

    mse = float(per_frame_mse.mean())
    return {
        "frames": int(pred_nchw.shape[0]),
        "mse": mse,
        "psnr": _psnr_from_mse(mse),
        "ssim": float(np.nanmean(ssim_values)),
        "uiqi": float(np.nanmean(uiqi_values)),
    }


class MetricAccumulator:
    def __init__(self, metric_names: Iterable[str]) -> None:
        self.metric_names = list(metric_names)
        self.frames = 0
        self.sums = {name: 0.0 for name in self.metric_names}
        self.counts = {name: 0 for name in self.metric_names}

    def add(self, metrics: dict[str, float | int]) -> None:
        frames = int(metrics.get("frames", 1))
        self.frames += frames
        for name in self.metric_names:
            if name not in metrics:
                continue
            value = float(metrics[name])
            if not np.isfinite(value):
                continue
            self.sums[name] += value * frames
            self.counts[name] += frames

    def summary(self) -> dict[str, float | int | None]:
        out: dict[str, float | int | None] = {"frames": self.frames}
        for name in self.metric_names:
            count = self.counts[name]
            out[name] = self.sums[name] / count if count else None
        return out


@dataclass
class OptionalMetricStatus:
    available: dict[str, Any]
    unavailable: dict[str, str]


def load_optional_metrics(names: Iterable[str], device: str | torch.device) -> OptionalMetricStatus:
    available: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    for name in names:
        metric = name.lower()
        try:
            if metric == "lpips":
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

                available[metric] = LearnedPerceptualImagePatchSimilarity().to(device).eval()
            elif metric == "fid":
                from torchmetrics.image.fid import FrechetInceptionDistance

                available[metric] = FrechetInceptionDistance(feature=64).to(device).eval()
            elif metric == "fvd":
                FrechetVideoDistance = _load_fvd_class()

                available[metric] = FrechetVideoDistance().to(device).eval()
            else:
                unavailable[metric] = "unknown metric"
        except Exception as exc:
            unavailable[metric] = f"{type(exc).__name__}: {exc}"
    return OptionalMetricStatus(available=available, unavailable=unavailable)


def _load_fvd_class() -> Any:
    """Load FVD even when lightweight IWS metric stubs are installed."""
    try:
        from interactive_world_sim.algorithms.common.metrics.fvd import (
            FrechetVideoDistance,
        )

        return FrechetVideoDistance
    except Exception:
        project_dir = Path(os.environ.get("PROJECT_DIR", "/root/nas/iws_workspace"))
        fvd_path = (
            project_dir
            / "third_party"
            / "interactive_world_sim"
            / "interactive_world_sim"
            / "algorithms"
            / "common"
            / "metrics"
            / "fvd.py"
        )
        if not fvd_path.exists():
            raise
        module_name = "_iws_fvd_direct"
        spec = importlib.util.spec_from_file_location(module_name, fvd_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load FVD module from {fvd_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module.FrechetVideoDistance


@torch.no_grad()
def compute_optional_metrics(
    status: OptionalMetricStatus,
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> dict[str, float]:
    if not status.available:
        return {}
    pred_nchw = pred.detach().float().cpu()
    gt_nchw = gt.detach().float().cpu()
    if pred_nchw.ndim != 4 or gt_nchw.ndim != 4:
        raise ValueError("Optional metrics expect NCHW tensors")
    if pred_nchw.shape != gt_nchw.shape:
        raise ValueError(f"Optional metric inputs must match, got {pred_nchw.shape} and {gt_nchw.shape}")

    out: dict[str, float] = {}
    pred_pm1 = pred_nchw.clamp(0, 1) * 2.0 - 1.0
    gt_pm1 = gt_nchw.clamp(0, 1) * 2.0 - 1.0

    if "lpips" in status.available:
        metric = status.available["lpips"]
        try:
            value = metric(
                pred_pm1.to(next(metric.parameters()).device),
                gt_pm1.to(next(metric.parameters()).device),
            )
            out["lpips"] = float(value.detach().cpu().item())
            if hasattr(metric, "reset"):
                metric.reset()
        except Exception as exc:
            status.unavailable["lpips"] = f"{type(exc).__name__}: {exc}"
            status.available.pop("lpips", None)

    if "fid" in status.available:
        metric = status.available["fid"]
        try:
            device = next(metric.parameters()).device
            pred_uint8 = (pred_nchw.clamp(0, 1) * 255).to(torch.uint8).to(device)
            gt_uint8 = (gt_nchw.clamp(0, 1) * 255).to(torch.uint8).to(device)
            metric.update(gt_uint8, real=True)
            metric.update(pred_uint8, real=False)
            out["fid"] = float(metric.compute().detach().cpu().item())
            metric.reset()
        except Exception as exc:
            status.unavailable["fid"] = f"{type(exc).__name__}: {exc}"
            status.available.pop("fid", None)

    if "fvd" in status.available and pred_nchw.shape[0] >= 2:
        metric = status.available["fvd"]
        try:
            device = next(metric.parameters()).device
            pred_video = pred_pm1[:, None].to(device)
            gt_video = gt_pm1[:, None].to(device)
            out["fvd"] = float(metric.compute(pred_video, gt_video))
        except Exception as exc:
            status.unavailable["fvd"] = f"{type(exc).__name__}: {exc}"
            status.available.pop("fvd", None)
    return out
