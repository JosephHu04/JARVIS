from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ObservationConfig:
    mode: str = "multimodal"
    depth_dropout_prob: float = 0.10
    depth_patch_count: int = 4
    depth_patch_size: int = 24
    depth_noise_std: float = 0.015
    edge_low_threshold: int = 80
    edge_high_threshold: int = 160


def normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    return rgb


def degrade_depth(depth: np.ndarray, config: ObservationConfig, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    depth = depth.astype(np.float32).copy()
    if depth.ndim == 3:
        depth = depth[..., 0]
    if rng.random() < config.depth_dropout_prob:
        height, width = depth.shape
        for _ in range(config.depth_patch_count):
            patch_h = min(config.depth_patch_size, height)
            patch_w = min(config.depth_patch_size, width)
            y0 = int(rng.integers(0, max(height - patch_h + 1, 1)))
            x0 = int(rng.integers(0, max(width - patch_w + 1, 1)))
            depth[y0 : y0 + patch_h, x0 : x0 + patch_w] = 0.0
    depth += rng.normal(0.0, config.depth_noise_std, size=depth.shape).astype(np.float32)
    return np.clip(depth, 0.0, None)


def extract_edge_mask(rgb: np.ndarray, config: ObservationConfig) -> np.ndarray:
    rgb = normalize_rgb(rgb)
    rgb_uint8 = (rgb * 255.0).astype(np.uint8)
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, config.edge_low_threshold, config.edge_high_threshold)
    return edges.astype(np.float32) / 255.0


def build_observation(
    rgb: np.ndarray,
    depth: np.ndarray | None,
    config: ObservationConfig,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rgb = normalize_rgb(rgb)
    if config.mode == "rgb":
        return np.transpose(rgb, (2, 0, 1))

    if depth is None:
        raise ValueError("Depth input is required for 'degraded_depth' and 'multimodal' modes.")

    degraded_depth = degrade_depth(depth, config, rng=rng)
    degraded_depth = degraded_depth.astype(np.float32)
    if degraded_depth.ndim == 2:
        degraded_depth = degraded_depth[..., None]

    if config.mode == "degraded_depth":
        stacked = np.concatenate([rgb, degraded_depth], axis=-1)
        return np.transpose(stacked, (2, 0, 1))

    if config.mode != "multimodal":
        raise ValueError(f"Unsupported mode '{config.mode}'.")

    edge_mask = extract_edge_mask(rgb, config)[..., None]
    stacked = np.concatenate([rgb, degraded_depth, edge_mask], axis=-1)
    return np.transpose(stacked, (2, 0, 1))
