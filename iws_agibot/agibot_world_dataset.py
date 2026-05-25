"""IWS-compatible dataset for AgiBotWorld pre-processed Zarr replay buffer.

Mirrors the runtime contract of `RealAlohaDataset` (`__getitem__` returns
`{obs: {<key>: T,C,H,W}, goal: {<key>: C,H,W}, action: T,Da, is_early_stop, rel_stop_idx}`)
but reads from a Zarr DirectoryStore produced by `iws_agibot.preprocess`.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
import zarr
from omegaconf import DictConfig

from interactive_world_sim.datasets.latent_dynamics.base_dataset import BaseImageDataset
from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
from interactive_world_sim.utils.normalizer import (
    LinearNormalizer,
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_image_range_normalizer,
    get_range_normalizer_from_stat,
)
from interactive_world_sim.utils.pytorch_util import dict_apply
from interactive_world_sim.utils.replay_buffer import ReplayBuffer
from interactive_world_sim.utils.sampler import SequenceSampler, get_val_mask

register_codecs()


class AgibotWorldDataset(BaseImageDataset):
    """Loads Zarr replay buffer (built by preprocess.py) and serves IWS samples."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        self.cfg = cfg
        self.shape_meta = cfg.shape_meta
        self.skip_idx = cfg.get("skip_idx", 1)
        self.skip_frame = cfg.get("skip_frame", 1)
        self.aug_mode = cfg.get("aug_mode", "none")
        self.goal_sample = cfg.get("goal_sample", "intermediate")
        self.resolution = cfg.resolution

        horizon = cfg.horizon * self.skip_frame
        self.val_horizon = cfg.get("val_horizon", cfg.horizon) * self.skip_frame
        self.pad_before = cfg.pad_before
        self.pad_after = cfg.pad_after

        # load replay buffer in-place from disk-backed Zarr (avoids 30+ GB RAM copy)
        store = zarr.DirectoryStore(cfg.dataset_dir)
        root = zarr.group(store)
        self.replay_buffer = ReplayBuffer(root=root)

        rgb_keys, depth_keys, lowdim_keys = [], [], []
        for key, attr in self.shape_meta["obs"].items():
            t = attr.get("type", "low_dim")
            (rgb_keys if t == "rgb" else depth_keys if t == "depth" else lowdim_keys).append(key)

        n_episodes = self.replay_buffer.n_episodes
        val_mask = get_val_mask(n_episodes, cfg.get("val_ratio", 0.05), cfg.get("seed", 42))
        train_mask = ~val_mask

        all_keys = list(self.replay_buffer.keys())
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=train_mask,
            goal_sample=self.goal_sample,
            keys=all_keys,
            skip_frame=self.skip_frame,
            keys_to_keep_intermediate=["action"],
            skip_idx=self.skip_idx,
        )

        self.rgb_keys = rgb_keys
        self.depth_keys = depth_keys
        self.lowdim_keys = lowdim_keys
        self.train_mask = train_mask
        self.val_mask = val_mask

    # ------------------------------------------------------------------
    def get_validation_dataset(self) -> "AgibotWorldDataset":
        v = copy.copy(self)
        v.is_val = True
        v.is_train = False
        v.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.val_horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask,
            goal_sample=self.goal_sample,
            keys=list(self.replay_buffer.keys()),
            skip_frame=self.skip_frame,
            keys_to_keep_intermediate=["action"],
            skip_idx=self.skip_idx,
        )
        v.train_mask = self.val_mask
        return v

    def __len__(self) -> int:
        return len(self.sampler)

    # ------------------------------------------------------------------
    def get_normalizer(self, mode: str = "none", **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        # action: range-normalize joint-pos delta (small magnitudes -> [-1,1])
        normalizer["action"] = get_range_normalizer_from_stat(
            array_to_stats(self.replay_buffer["action"])
        )
        # state (low-dim): identity (already roughly bounded)
        if "state" in self.replay_buffer.keys() and "state" in self.lowdim_keys:
            normalizer["state"] = get_identity_normalizer_from_stat(
                array_to_stats(self.replay_buffer["state"])
            )
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer["action"][:].astype(np.float32))

    # ------------------------------------------------------------------
    def _sample_to_data(self, sample: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        obs_dict, final_dict = {}, {}
        for key in self.rgb_keys:
            imgs = sample[key].astype(np.uint8)              # (T,H,W,3)
            final_img = sample[f"{key}_final"].astype(np.uint8)
            obs_dict[key] = np.moveaxis(imgs, -1, 1).astype(np.float32) / 255.0
            final_dict[key] = np.moveaxis(final_img, -1, 0).astype(np.float32) / 255.0
            del sample[key], sample[f"{key}_final"]
        for key in self.lowdim_keys:
            obs_dict[key] = sample[key].astype(np.float32)
            final_dict[key] = sample[f"{key}_final"].astype(np.float32)
            del sample[key], sample[f"{key}_final"]
        actions = sample["action"].astype(np.float32)
        return {
            "obs": dict_apply(obs_dict, torch.from_numpy),
            "goal": dict_apply(final_dict, torch.from_numpy),
            "action": torch.from_numpy(actions),
            "is_early_stop": torch.from_numpy(np.array([sample["is_early_stop"]])),
            "rel_stop_idx": torch.from_numpy(np.array([sample["rel_stop_idx"]])),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.is_val:
            epi_idx_pool = np.nonzero(self.train_mask)[0]
            epi_idx = int(epi_idx_pool[idx % len(epi_idx_pool)])
            epi_start = self.replay_buffer.episode_ends[epi_idx - 1] if epi_idx > 0 else 0
            epi_end = self.replay_buffer.episode_ends[epi_idx]
            seq_end = min(epi_end, epi_start + self.val_horizon)
            sample = {}
            for key in self.sampler.keys:
                arr = self.replay_buffer[key][epi_start:seq_end]
                if arr.shape[0] < self.val_horizon:
                    pad_len = self.val_horizon - arr.shape[0]
                    pad = np.tile(arr[-1:], (pad_len,) + (1,) * (arr.ndim - 1))
                    arr = np.concatenate([arr, pad], axis=0)
                if key in self.sampler.keys_to_keep_intermediate:
                    sample[key] = arr  # keep raw cadence for action
                else:
                    sample[key] = arr[:: self.skip_frame]
                sample[f"{key}_final"] = arr[-1]
            sample["is_early_stop"] = False
            sample["rel_stop_idx"] = self.val_horizon - 1
            return self._sample_to_data(sample)
        return self._sample_to_data(self.sampler.sample_sequence(idx))
