"""Batch Stage2 rollout evaluation with pixel and optional video metrics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from iws_agibot import eval_metrics as metrics_lib
from iws_agibot import visualize_weights as vw


PIXEL_METRICS = ["mse", "psnr", "ssim", "uiqi"]
OPTIONAL_METRICS = ["lpips", "fid", "fvd"]


def parse_windows(value: str) -> list[int]:
    windows = sorted({int(x.strip()) for x in value.split(",") if x.strip()})
    if not windows or any(w <= 0 for w in windows):
        raise ValueError("rollout windows must be positive integers")
    return windows


def plan_sample_indices(
    dataset_len: int,
    n_samples: int,
    offset: int = 0,
    stride: int = 1,
) -> list[int]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    planned = list(range(offset, dataset_len, stride))
    return planned[: max(0, n_samples)]


def summarize_records(
    records: list[dict[str, Any]],
    metric_names: Iterable[str],
) -> dict[str, Any]:
    by_window: dict[int, metrics_lib.MetricAccumulator] = {}
    for record in records:
        window = int(record["window"])
        if window not in by_window:
            by_window[window] = metrics_lib.MetricAccumulator(metric_names)
        by_window[window].add(record)
    return {
        "windows": {
            str(window): acc.summary() for window, acc in sorted(by_window.items())
        }
    }


def write_records_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for record in records for key in record.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def read_records_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        out = []
        for row in csv.DictReader(f):
            typed: dict[str, Any] = {}
            for key, value in row.items():
                if value == "":
                    continue
                if key in {"sample_idx", "window", "frames"}:
                    typed[key] = int(float(value))
                else:
                    try:
                        typed[key] = float(value)
                    except ValueError:
                        typed[key] = value
            out.append(typed)
        return out


@torch.no_grad()
def rollout_sample(
    model: Any,
    sample: dict[str, Any],
    rollout_frames: int,
    device: torch.device,
    render_batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    obs = sample["obs"]["head_color"].to(device).float()
    action = sample["action"].to(device).float()
    n_future = min(rollout_frames, obs.shape[0] - 1, action.shape[0] - 1)
    if n_future <= 0:
        raise ValueError("sample is too short for rollout")

    obs_context = obs[:1].unsqueeze(0)
    obs_context_norm = model.normalizer["head_color"].normalize(obs_context)
    z_context = model.encoder_forward(
        rearrange(obs_context_norm, "b t c h w -> (b t) c h w")
    )
    z_context = rearrange(z_context, "(b t) c h w -> b t c h w", b=1)

    action_norm = model.normalizer["action"].normalize(action.unsqueeze(0))
    action_driver = action_norm[:, 1 : 1 + n_future]
    action_driver = F.pad(action_driver, (0, 0, 0, 1), mode="replicate")

    z_pred = model.dynamics_forward(z_context, action_driver)
    pred = vw.render_img_cm(
        model,
        rearrange(z_pred, "b t c h w -> (b t) c h w"),
        int(obs.shape[-1]),
        model.normalizer,
        num_views=model.num_views,
        batch_size=render_batch_size,
    )
    gt = obs[1 : 1 + n_future]
    return pred.detach().cpu().clamp(0, 1), gt.detach().cpu().clamp(0, 1)


def save_rollout_visualization(
    out_dir: Path,
    sample_idx: int,
    pred: torch.Tensor,
    gt: torch.Tensor,
    grid_cols: int,
    diff_scale: float,
) -> dict[str, str | None]:
    gt_imgs = [vw.chw_float_to_rgb_uint8(gt[i]) for i in range(gt.shape[0])]
    pred_imgs = [vw.chw_float_to_rgb_uint8(pred[i]) for i in range(pred.shape[0])]
    diff_imgs = [
        vw.diff_heatmap(gt_img, pred_img, scale=diff_scale)
        for gt_img, pred_img in zip(gt_imgs, pred_imgs, strict=True)
    ]
    png_path = out_dir / f"sample_{sample_idx:05d}_rollout.png"
    mp4_path = out_dir / f"sample_{sample_idx:05d}_rollout.mp4"
    vw.save_comparison_grid(
        png_path,
        gt_imgs,
        pred_imgs,
        "Pred",
        diff_imgs=diff_imgs,
        start_t=1,
        grid_cols=grid_cols,
    )
    mp4_ok = vw.save_mp4(
        mp4_path,
        vw.sample_video_frames(gt_imgs, pred_imgs, "Pred", diff_imgs, start_t=1),
    )
    return {"png": str(png_path), "mp4": str(mp4_path) if mp4_ok else None}


def evaluate(
    ckpt: Path,
    run_dir: Path,
    out_dir: Path,
    windows: list[int],
    n_samples: int,
    sample_offset: int,
    sample_stride: int,
    device: torch.device,
    metric_names: list[str],
    save_viz_count: int,
    render_batch_size: int,
    grid_cols: int,
    diff_scale: float,
) -> dict[str, Any]:
    cfg = vw.load_cfg(run_dir)
    max_window = max(windows)
    model = vw.load_model(ckpt, cfg, device)
    val_ds = vw.load_val_dataset(cfg, min_val_horizon=max_window + 1)
    indices = plan_sample_indices(len(val_ds), n_samples, sample_offset, sample_stride)

    pixel_names = [name for name in metric_names if name in PIXEL_METRICS]
    optional_names = [name for name in metric_names if name in OPTIONAL_METRICS]
    optional_status = metrics_lib.load_optional_metrics(optional_names, device)

    records: list[dict[str, Any]] = []
    viz_written = 0
    viz_dir = out_dir / "visualizations"
    for local_i, sample_idx in enumerate(indices):
        sample = val_ds[sample_idx]
        pred_full, gt_full = rollout_sample(
            model,
            sample,
            max_window,
            device,
            render_batch_size=render_batch_size,
        )
        if viz_written < save_viz_count:
            save_rollout_visualization(
                viz_dir,
                sample_idx,
                pred_full,
                gt_full,
                grid_cols=grid_cols,
                diff_scale=diff_scale,
            )
            viz_written += 1

        for window in windows:
            pred = pred_full[:window]
            gt = gt_full[:window]
            record = {
                "sample_idx": sample_idx,
                "local_idx": local_i,
                "window": window,
            }
            record.update(metrics_lib.compute_pixel_metrics(pred, gt))
            record.update(metrics_lib.compute_optional_metrics(optional_status, pred, gt))
            records.append(record)
            metric_text = " ".join(
                f"{name}={record[name]:.4f}" for name in pixel_names if name in record
            )
            print(f"[eval] sample={sample_idx} window={window} {metric_text}")

    metric_summary_names = list(dict.fromkeys(pixel_names + optional_names))
    summary = summarize_records(records, metric_summary_names)
    summary.update(
        {
            "ckpt": str(ckpt),
            "run_dir": str(run_dir),
            "sample_indices": indices,
            "sample_offset": sample_offset,
            "sample_stride": sample_stride,
            "metrics_requested": metric_names,
            "optional_available": sorted(optional_status.available.keys()),
            "optional_unavailable": optional_status.unavailable,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_records_csv(out_dir / "records.csv", records)
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def merge_outputs(out_dir: Path, inputs: list[Path], metric_names: list[str]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    inputs_meta = []
    for path in inputs:
        records_path = path / "records.csv"
        if not records_path.exists():
            raise FileNotFoundError(f"missing records.csv in {path}")
        records.extend(read_records_csv(records_path))
        inputs_meta.append(str(path))
    summary = summarize_records(records, metric_names)
    summary["merged_from"] = inputs_meta
    out_dir.mkdir(parents=True, exist_ok=True)
    write_records_csv(out_dir / "records.csv", records)
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_metric_names(value: str) -> list[str]:
    names = [x.strip().lower() for x in value.split(",") if x.strip()]
    unknown = sorted(set(names) - set(PIXEL_METRICS) - set(OPTIONAL_METRICS))
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")
    return names


def resolve_device(value: str) -> torch.device:
    if value.startswith("cuda") and not torch.cuda.is_available():
        print("[device] cuda requested but unavailable; falling back to cpu")
        return torch.device("cpu")
    return torch.device(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--windows", default="8,16,32,64")
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metrics", default="mse,psnr,ssim,uiqi")
    parser.add_argument("--save-viz-count", type=int, default=2)
    parser.add_argument("--render-batch-size", type=int, default=8)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--diff-scale", type=float, default=8.0)
    parser.add_argument("--merge", nargs="*", type=Path, default=None)
    args = parser.parse_args()

    metric_names = parse_metric_names(args.metrics)
    if args.merge:
        summary = merge_outputs(args.out_dir, args.merge, metric_names)
    else:
        if args.ckpt is None or args.run_dir is None:
            raise SystemExit("--ckpt and --run-dir are required unless --merge is used")
        summary = evaluate(
            ckpt=args.ckpt,
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            windows=parse_windows(args.windows),
            n_samples=args.n_samples,
            sample_offset=args.sample_offset,
            sample_stride=args.sample_stride,
            device=resolve_device(args.device),
            metric_names=metric_names,
            save_viz_count=args.save_viz_count,
            render_batch_size=args.render_batch_size,
            grid_cols=args.grid_cols,
            diff_scale=args.diff_scale,
        )
    print(json.dumps(summary["windows"], indent=2))


if __name__ == "__main__":
    main()
