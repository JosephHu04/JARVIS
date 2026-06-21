from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from maniskill_bc.observation import ObservationConfig, build_observation
from maniskill_bc.teacher_policy import GaussianCNNPolicy


def parse_args():
    parser = argparse.ArgumentParser(description="Roll out a trained BC policy in ManiSkill PickCube.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--observation-mode", choices=["rgb", "degraded_depth", "multimodal"], default="multimodal")
    parser.add_argument("--camera-name", default="base_camera")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--record-dir", default=None, help="Optional directory for saved rollout videos.")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def _extract_camera_obs(obs, camera_name: str, image_size: int):
    sensor_data = obs["sensor_data"][camera_name]
    rgb = sensor_data["rgb"]
    depth = sensor_data["depth"]
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    if rgb.ndim == 4:
        rgb = rgb[0]
    if depth.ndim == 4:
        depth = depth[0]
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    import cv2

    rgb = cv2.resize(rgb, (image_size, image_size))
    depth = cv2.resize(depth, (image_size, image_size))
    return rgb, depth


def main():
    args = parse_args()
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.wrappers import RecordEpisode

    obs_config = ObservationConfig(mode=args.observation_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(
        "PickCube-v1",
        obs_mode="rgbd",
        render_mode="rgb_array",
        control_mode="pd_joint_delta_pos",
    )
    if args.record_dir:
        env = RecordEpisode(env, output_dir=args.record_dir, save_trajectory=False)

    initial_obs, _ = env.reset(seed=args.seed)
    rgb, depth = _extract_camera_obs(initial_obs, args.camera_name, args.image_size)
    stacked_obs = build_observation(rgb, depth, obs_config)
    input_channels = stacked_obs.shape[0]
    action_dim = env.action_space.shape[0]

    policy = GaussianCNNPolicy(input_channels=input_channels, action_dim=action_dim).to(device)
    policy.load_state_dict(torch.load(args.checkpoint, map_location=device))
    policy.eval()

    returns = []
    successes = []
    for episode_idx in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode_idx)
        episode_return = 0.0
        success = 0.0
        for _ in range(args.max_steps):
            rgb, depth = _extract_camera_obs(obs, args.camera_name, args.image_size)
            stacked_obs = build_observation(rgb, depth, obs_config)
            tensor_obs = torch.tensor(stacked_obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = policy.act(tensor_obs, deterministic=True).squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(np.asarray(reward).reshape(-1)[0])
            if isinstance(info, dict) and "success" in info:
                success = max(success, float(np.asarray(info["success"]).reshape(-1)[0]))
            if terminated or truncated:
                break
        returns.append(episode_return)
        successes.append(success)

    metrics = {
        "episodes": args.episodes,
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "return_mean": float(np.mean(returns)) if returns else 0.0,
        "return_std": float(np.std(returns)) if returns else 0.0,
    }
    metrics_json = json.dumps(metrics, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(metrics_json, encoding="utf-8")
    print(metrics_json)


if __name__ == "__main__":
    main()
