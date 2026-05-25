"""Export a Stage2 rollout for one validation sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from iws_agibot import eval_stage2_full as ev
from iws_agibot import eval_metrics
from iws_agibot import visualize_weights as vw


def plan_output_paths(out_dir: Path, sample_idx: int) -> dict[str, Path]:
    sample_dir = out_dir / f"sample_{sample_idx:05d}"
    return {
        "sample_dir": sample_dir,
        "metadata": sample_dir / "metadata.json",
        "pred_video": sample_dir / "pred.mp4",
        "comparison_png": sample_dir / "comparison.png",
        "comparison_mp4": sample_dir / "comparison.mp4",
    }


def select_frame_count(requested: int, available: int) -> int:
    if requested <= 0:
        raise ValueError("requested frame count must be positive")
    return min(requested, available)


def save_pred_video(path: Path, pred: torch.Tensor) -> bool:
    frames = [vw.chw_float_to_rgb_uint8(pred[i]) for i in range(pred.shape[0])]
    return vw.save_mp4(path, frames)


def infer_one(
    ckpt: Path,
    run_dir: Path,
    out_dir: Path,
    sample_idx: int,
    rollout_frames: int,
    device: torch.device,
    render_batch_size: int,
    grid_cols: int,
    diff_scale: float,
) -> dict[str, object]:
    cfg = vw.load_cfg(run_dir)
    model = vw.load_model(ckpt, cfg, device)
    val_ds = vw.load_val_dataset(cfg, min_val_horizon=rollout_frames + 1)
    sample = val_ds[sample_idx]
    available = min(
        int(sample["obs"]["head_color"].shape[0] - 1),
        int(sample["action"].shape[0] - 1),
    )
    frame_count = select_frame_count(rollout_frames, available)
    pred, gt = ev.rollout_sample(
        model,
        sample,
        frame_count,
        device=device,
        render_batch_size=render_batch_size,
    )

    paths = plan_output_paths(out_dir, sample_idx)
    paths["sample_dir"].mkdir(parents=True, exist_ok=True)
    comparison = ev.save_rollout_visualization(
        paths["sample_dir"],
        sample_idx,
        pred,
        gt,
        grid_cols=grid_cols,
        diff_scale=diff_scale,
    )
    pred_video_ok = save_pred_video(paths["pred_video"], pred)
    pixel_metrics = eval_metrics.compute_pixel_metrics(pred, gt)
    metadata = {
        "ckpt": str(ckpt),
        "run_dir": str(run_dir),
        "sample_idx": sample_idx,
        "requested_rollout_frames": rollout_frames,
        "rollout_frames": frame_count,
        "metrics": pixel_metrics,
        "pred_video": str(paths["pred_video"]) if pred_video_ok else None,
        "comparison": comparison,
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def resolve_device(value: str) -> torch.device:
    if value.startswith("cuda") and not torch.cuda.is_available():
        print("[device] cuda requested but unavailable; falling back to cpu")
        return torch.device("cpu")
    return torch.device(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--rollout-frames", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--render-batch-size", type=int, default=8)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--diff-scale", type=float, default=8.0)
    args = parser.parse_args()

    metadata = infer_one(
        ckpt=args.ckpt,
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        sample_idx=args.sample_idx,
        rollout_frames=args.rollout_frames,
        device=resolve_device(args.device),
        render_batch_size=args.render_batch_size,
        grid_cols=args.grid_cols,
        diff_scale=args.diff_scale,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
