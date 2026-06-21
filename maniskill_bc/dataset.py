from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .observation import ObservationConfig, build_observation


@dataclass
class DatasetConfig:
    data_path: str
    observation_mode: str = "multimodal"
    seed: int = 42


def _first_existing(group: h5py.Group, candidates: list[str]):
    for key in candidates:
        if key in group:
            return group[key][()]
    return None


class ManiSkillDemoDataset(Dataset):
    """
    Generic HDF5 loader for converted ManiSkill demos.

    Expected structure per trajectory group:
    - rgb / obs_rgb / observations/rgb
    - depth / obs_depth / observations/depth
    - actions
    Optional:
    - grasp_success
    - lift_success
    - grasp_point
    """

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.obs_config = ObservationConfig(mode=config.observation_mode)
        self.samples = []
        self.rng = np.random.default_rng(config.seed)
        self._load(Path(config.data_path))

    def _load(self, data_path: Path):
        with h5py.File(data_path, "r") as handle:
            for episode_name in handle.keys():
                group = handle[episode_name]
                rgb = _first_existing(group, ["rgb", "obs_rgb"])
                depth = _first_existing(group, ["depth", "obs_depth"])
                actions = _first_existing(group, ["actions", "action"])

                if rgb is None and "observations" in group:
                    rgb = _first_existing(group["observations"], ["rgb"])
                    depth = _first_existing(group["observations"], ["depth"])

                if rgb is None or actions is None:
                    continue

                grasp_success = _first_existing(group, ["grasp_success"])
                lift_success = _first_existing(group, ["lift_success"])
                grasp_point = _first_existing(group, ["grasp_point"])

                num_steps = min(len(rgb), len(actions))
                for index in range(num_steps):
                    self.samples.append(
                        {
                            "rgb": rgb[index],
                            "depth": None if depth is None else depth[index],
                            "action": actions[index],
                            "grasp_success": None if grasp_success is None else grasp_success[index],
                            "lift_success": None if lift_success is None else lift_success[index],
                            "grasp_point": None if grasp_point is None else grasp_point[index],
                        }
                    )

        if not self.samples:
            raise ValueError(
                "No valid samples found. Convert the ManiSkill demonstrations into an HDF5 file "
                "that contains RGB observations and actions."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        obs = build_observation(
            sample["rgb"],
            sample["depth"],
            self.obs_config,
            rng=self.rng,
        )
        item = {
            "observation": torch.tensor(obs, dtype=torch.float32),
            "action": torch.tensor(sample["action"], dtype=torch.float32),
        }
        if sample["grasp_success"] is not None:
            item["grasp_success"] = torch.tensor(sample["grasp_success"], dtype=torch.float32)
        if sample["lift_success"] is not None:
            item["lift_success"] = torch.tensor(sample["lift_success"], dtype=torch.float32)
        if sample["grasp_point"] is not None:
            item["grasp_point"] = torch.tensor(sample["grasp_point"], dtype=torch.float32)
        return item
