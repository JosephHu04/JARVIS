from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Independent, Normal


class GaussianCNNPolicy(nn.Module):
    """
    A teacher-code-aligned Gaussian policy with a log_prob interface.
    """

    def __init__(self, input_channels: int, action_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.mean_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def distribution(self, observation: torch.Tensor):
        features = self.encoder(observation)
        mean = self.mean_head(features)
        std = self.log_std.exp().expand_as(mean)
        return Independent(Normal(mean, std), 1)

    def forward(self, observation: torch.Tensor):
        return self.mean_head(self.encoder(observation))

    def log_prob(self, observation: torch.Tensor, action: torch.Tensor):
        return self.distribution(observation).log_prob(action)

    def act(self, observation: torch.Tensor, deterministic: bool = True):
        dist = self.distribution(observation)
        if deterministic:
            return dist.base_dist.loc
        return dist.sample()
