"""Basic tests for maniskill_bc package."""

import numpy as np
import torch

from maniskill_bc.model import SmallBCPolicy
from maniskill_bc.observation import ObservationConfig, build_observation
from maniskill_bc.teacher_policy import GaussianCNNPolicy


class TestObservation:
    """Test observation building utilities."""

    def test_build_rgb_only(self):
        """Build RGB observation from a fake image."""
        rgb = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.random.rand(64, 64).astype(np.float32)

        cfg = ObservationConfig(mode="rgb")
        obs = build_observation(rgb, depth, cfg)

        assert obs.shape == (3, 64, 64), f"Expected (3,64,64), got {obs.shape}"
        assert isinstance(obs, np.ndarray)

    def test_build_degraded_depth(self):
        """Build degraded depth observation (RGB + degraded depth = 4 channels)."""
        rgb = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.random.rand(64, 64).astype(np.float32)

        cfg = ObservationConfig(mode="degraded_depth")
        obs = build_observation(rgb, depth, cfg)

        # RGB(3) + degraded_depth(1) = 4 channels
        assert obs.shape == (4, 64, 64), f"Expected (4,64,64), got {obs.shape}"

    def test_build_multimodal(self):
        """Build full multi-modal (RGB + degraded depth + edge) = 5 channels."""
        # Create an image with a visible edge
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[60:68, :, :] = 255  # horizontal white bar creates edges

        depth = np.random.rand(128, 128).astype(np.float32)

        cfg = ObservationConfig(mode="multimodal")
        obs = build_observation(rgb, depth, cfg)

        # 5 channels: R + G + B + degraded_depth + edge_mask
        assert obs.shape == (5, 128, 128), f"Expected (5,128,128), got {obs.shape}"

    def test_degraded_depth_dropout(self):
        """Degraded depth with zero noise and 100% dropout should zero depth."""
        rgb = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.ones((64, 64), dtype=np.float32)

        cfg = ObservationConfig(
            mode="degraded_depth",
            depth_dropout_prob=1.0,
            depth_patch_count=1,
            depth_patch_size=64,
            depth_noise_std=0.0,  # no noise so we can verify dropout
        )
        obs = build_observation(rgb, depth, cfg)

        # With full-coverage patch, zero noise → all depth should be zero
        depth_channel = obs[3]
        assert np.allclose(depth_channel, 0.0, atol=1e-6), \
            f"Expected all-zero depth, max={depth_channel.max():.6f}"


class TestModel:
    """Test neural network model definitions."""

    def test_small_bc_policy_forward(self):
        """SmallBCPolicy should produce correct output shape."""
        model = SmallBCPolicy(input_channels=5, action_dim=7)
        x = torch.randn(2, 5, 64, 64)  # (batch, channels, H, W)
        out = model(x)

        assert out.shape == (2, 7), f"Expected (2,7), got {out.shape}"

    def test_small_bc_policy_rgb_input(self):
        """SmallBCPolicy with 3-channel RGB input."""
        model = SmallBCPolicy(input_channels=3, action_dim=6)
        x = torch.randn(4, 3, 128, 128)
        out = model(x)

        assert out.shape == (4, 6), f"Expected (4,6), got {out.shape}"

    def test_gaussian_cnn_policy_distribution(self):
        """GaussianCNNPolicy distribution should produce action mean and std."""
        model = GaussianCNNPolicy(input_channels=3, action_dim=6)
        x = torch.randn(2, 3, 64, 64)
        dist = model.distribution(x)

        assert dist.mean.shape == (2, 6), f"Expected (2,6), got {dist.mean.shape}"
        assert dist.stddev.shape == (2, 6), f"Expected (2,6), got {dist.stddev.shape}"

    def test_gaussian_cnn_policy_log_prob(self):
        """log_prob should return scalar per sample."""
        model = GaussianCNNPolicy(input_channels=3, action_dim=4)
        x = torch.randn(4, 3, 64, 64)
        actions = torch.randn(4, 4)
        lp = model.log_prob(x, actions)

        assert lp.shape == (4,), f"Expected (4,), got {lp.shape}"

    def test_small_bc_policy_no_nan(self):
        """Model output should not contain NaN."""
        model = SmallBCPolicy(input_channels=5, action_dim=7)
        x = torch.randn(8, 5, 64, 64)
        out = model(x)

        assert not torch.isnan(out).any(), "Output contains NaN"


class TestObservationConfig:
    """Test observation configuration."""

    def test_default_config(self):
        cfg = ObservationConfig()
        assert cfg.mode == "multimodal"
        assert cfg.depth_dropout_prob == 0.10
        assert cfg.depth_noise_std == 0.015

    def test_rgb_config(self):
        cfg = ObservationConfig(mode="rgb")
        assert cfg.mode == "rgb"

    def test_multimodal_config(self):
        cfg = ObservationConfig(mode="multimodal")
        assert cfg.mode == "multimodal"
        assert cfg.edge_low_threshold == 80
        assert cfg.edge_high_threshold == 160
