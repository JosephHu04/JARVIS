from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .observation import ObservationConfig, build_observation


@dataclass
class PickCubeDatasetConfig:
    h5_path: str
    observation_mode: str = "multimodal"
    image_size: int = 64
    drop_prob: float = 0.30
    noise_std: float = 0.05
    seed: int = 42
    camera_name: str = "base_camera"


class PickCubeTrajectoryDataset(Dataset):
    """
    Uses ManiSkillTrajectoryDataset directly, matching the Colab notebook flow.
    """

    def __init__(self, config: PickCubeDatasetConfig):
        from mani_skill.trajectory.dataset import ManiSkillTrajectoryDataset

        self.config = config
        self.dataset = ManiSkillTrajectoryDataset(dataset_file=config.h5_path)
        self.rng = np.random.default_rng(config.seed)
        self.obs_config = ObservationConfig(
            mode=config.observation_mode,
            depth_dropout_prob=config.drop_prob,
            depth_noise_std=config.noise_std,
        )

    def __len__(self):
        return len(self.dataset)

    def _resize_rgb(self, rgb):
        rgb = np.asarray(rgb)
        return cv2.resize(rgb, (self.config.image_size, self.config.image_size))

    def _resize_depth(self, depth):
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        return cv2.resize(depth, (self.config.image_size, self.config.image_size))

    def _extract_camera_obs(self, sample):
        sensor_data = sample["obs"]["sensor_data"]
        if self.config.camera_name not in sensor_data:
            available = list(sensor_data.keys())
            raise KeyError(f"Camera '{self.config.camera_name}' not found. Available cameras: {available}")
        cam = sensor_data[self.config.camera_name]
        rgb = self._resize_rgb(cam["rgb"])
        depth = self._resize_depth(cam["depth"])
        return rgb, depth

    def __getitem__(self, index):
        sample = self.dataset[index]
        rgb, depth = self._extract_camera_obs(sample)
        observation = build_observation(rgb, depth, self.obs_config, rng=self.rng)
        action = sample["action"]
        return {
            "observation": torch.tensor(observation, dtype=torch.float32),
            "action": torch.as_tensor(action, dtype=torch.float32),
        }
