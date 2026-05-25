"""Preprocess AgiBotWorld extracted episodes into an IWS Zarr ReplayBuffer.

Input layout (after `tar -xzf train.tar.gz` etc.):
  <root>/<task>-<episode>-<idx>/{head_color.mp4, proprio_stats.h5, ...}

Output:
  <out_zarr>/  (Zarr DirectoryStore)  — IWS ReplayBuffer with keys:
    head_color : (T, H, W, 3) uint8
    action     : (T, action_dim) float32   (joint-position delta if delta_action)
    state      : (T, state_dim) float32    (concatenated proprio at time t)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import h5py
import numpy as np
import zarr
from tqdm import tqdm

from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
from interactive_world_sim.utils.replay_buffer import ReplayBuffer

register_codecs()


# state vector layout (must match runtime):
#   joint/position:            14
#   end/position (2*3):         6
#   end/orientation (2*4):      8
#   effector/position:          2  (grippers)
#   head/position:              2
#   waist/position:             2
#   robot/position:             3
#   robot/orientation:          4
#  ---------------------------- 41
STATE_KEYS: List[Tuple[str, int]] = [
    ("state/joint/position", 14),
    ("state/end/position", 6),       # flattened (2,3)
    ("state/end/orientation", 8),    # flattened (2,4)
    ("state/effector/position", 2),
    ("state/head/position", 2),
    ("state/waist/position", 2),
    ("state/robot/position", 3),
    ("state/robot/orientation", 4),
]
STATE_DIM = sum(d for _, d in STATE_KEYS)  # = 41


def _flatten_state(f: h5py.File) -> np.ndarray:
    parts: List[np.ndarray] = []
    for key, dim in STATE_KEYS:
        arr = np.asarray(f[key][:], dtype=np.float32)
        if arr.ndim == 3:  # (T, 2, k)
            arr = arr.reshape(arr.shape[0], -1)
        assert arr.shape[1] == dim, f"{key}: got {arr.shape}, expected (T,{dim})"
        parts.append(arr)
    return np.concatenate(parts, axis=1)  # (T, STATE_DIM)


def _load_video(path: str, target_size: int) -> np.ndarray:
    """Read mp4 with cv2, center-crop to square, resize to (target_size, target_size). Returns uint8 THWC RGB."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cv2 cannot open {path}")
    out: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        H, W, _ = bgr.shape
        side = min(H, W)
        top = (H - side) // 2
        left = (W - side) // 2
        bgr = bgr[top:top + side, left:left + side, :]
        if side != target_size:
            bgr = cv2.resize(bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out.append(rgb)
    cap.release()
    if not out:
        raise RuntimeError(f"empty video: {path}")
    return np.stack(out, axis=0)


def _episode_dirs(root: Path, task: str | None = None) -> List[Path]:
    """Find all episode dirs (must contain head_color.mp4 + proprio_stats.h5).

    If `task` is given, keep only dirs whose name starts with `<task>-`.
    """
    out: List[Path] = []
    for p in root.rglob("head_color.mp4"):
        d = p.parent
        if (d / "proprio_stats.h5").exists():
            if task is not None and not d.name.startswith(f"{task}-"):
                continue
            out.append(d)
    return sorted(out)


def build_replay_buffer(
    src_root: Path,
    out_path: Path,
    resolution: int,
    delta_action: bool,
    limit: int | None = None,
    task: str | None = None,
) -> None:
    out_path = Path(out_path)
    if out_path.exists():
        raise SystemExit(f"output already exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    episode_dirs = _episode_dirs(Path(src_root), task=task)
    if limit is not None:
        episode_dirs = episode_dirs[:limit]
    if not episode_dirs:
        raise SystemExit(f"no episodes found under {src_root}")
    print(f"[preprocess] {len(episode_dirs)} episodes from {src_root}")

    store = zarr.DirectoryStore(str(out_path))
    buf = ReplayBuffer.create_empty_zarr(storage=store)

    for ep_dir in tqdm(episode_dirs, desc="episodes"):
        try:
            with h5py.File(str(ep_dir / "proprio_stats.h5"), "r") as f:
                state = _flatten_state(f)            # (T, STATE_DIM)
            video = _load_video(str(ep_dir / "head_color.mp4"), resolution)  # (T, H, W, 3) uint8
        except Exception as e:
            print(f"[skip] {ep_dir.name}: {e}")
            continue

        T = min(state.shape[0], video.shape[0])
        if T < 2:
            continue
        state = state[:T]
        video = video[:T]

        if delta_action:
            action = np.zeros_like(state)
            action[:-1] = state[1:] - state[:-1]
            # last step: zero (terminal action)
        else:
            action = state.copy()

        buf.add_episode({
            "head_color": video,
            "action": action.astype(np.float32),
            "state": state.astype(np.float32),
        })

    print(f"[preprocess] done: {buf.n_episodes} episodes, {buf.n_steps} steps -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted root, e.g. data/extracted/train")
    ap.add_argument("--out", required=True, help="zarr output path")
    ap.add_argument("--resolution", type=int, default=128)
    ap.add_argument("--delta-action", action="store_true", default=True)
    ap.add_argument("--no-delta-action", action="store_false", dest="delta_action")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--task", type=str, default=None, help="filter to one task ID prefix (e.g. 392)")
    args = ap.parse_args()
    build_replay_buffer(
        src_root=Path(args.src),
        out_path=Path(args.out),
        resolution=args.resolution,
        delta_action=args.delta_action,
        limit=args.limit,
        task=args.task,
    )


if __name__ == "__main__":
    main()
