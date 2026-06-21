import json
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from coppeliasim_eval import PRESET_CONFIGS, PickAndPlaceRunner
from ur5 import UR5


class UR5GraspTuningEnv(gym.Env):
    """
    One-step RL environment that learns residual grasp parameters on top of an
    existing scripted grasp template. This is much more sample-efficient than
    asking PPO to learn raw joint control directly from scratch in CoppeliaSim.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        preset="fast_eval",
        model_path="machine_learning/cup_position_model.h5",
        output_dir="results/rl_grasp_tuning",
        speedup=1.0,
        skip_place=True,
        seed=42,
    ):
        super().__init__()
        if preset not in PRESET_CONFIGS:
            raise ValueError(f"Unknown preset '{preset}'. Available presets: {sorted(PRESET_CONFIGS)}")

        self.preset = preset
        self.base_motion = PRESET_CONFIGS[preset]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "rl_episodes.jsonl"
        self.speedup = speedup
        self.skip_place = skip_place
        self.base_seed = seed
        self.episode_index = 0

        self.robot = UR5(model_path=model_path)
        self.runner = PickAndPlaceRunner(
            robot=self.robot,
            motion=self.base_motion,
            preset_name=preset,
            output_dir=self.output_dir,
            speedup=speedup,
        )

        # [grasp_dx, grasp_dy, grasp_dz, lift_dz_delta, close_wait_delta, post_pause_delta]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )
        # Context-free bandit style observation. PPO still works here and learns
        # a robust default parameter set for the current simulator setup.
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

    def _constant_obs(self):
        return np.zeros((1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self._constant_obs(), {}

    def _map_action_to_motion(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 6:
            raise ValueError(f"Expected action with shape (6,), got {action.shape}")

        grasp_offset = (
            float(self.base_motion.grasp_offset[0] + action[0] * 0.010),
            float(self.base_motion.grasp_offset[1] + action[1] * 0.020),
            float(self.base_motion.grasp_offset[2] + action[2] * 0.015),
        )
        lift_z = max(
            grasp_offset[2] + 0.030,
            float(self.base_motion.lift_offset[2] + action[3] * 0.030),
        )
        lift_offset = (
            grasp_offset[0],
            grasp_offset[1],
            lift_z,
        )
        close_wait_time = max(0.4, float(self.base_motion.close_wait_time + action[4] * 0.6))
        post_grasp_pause = max(0.05, float(self.base_motion.post_grasp_pause + action[5] * 0.4))
        return replace(
            self.base_motion,
            grasp_offset=grasp_offset,
            lift_offset=lift_offset,
            close_wait_time=close_wait_time,
            post_grasp_pause=post_grasp_pause,
        )

    def _compute_reward(self, result):
        reward = 0.0
        reward += 1.0 if result.pre_grasp_valid else -1.0
        reward += 10.0 if result.lift_success else 0.0
        reward += 5.0 if result.success else 0.0
        reward -= min(result.prediction_error_cm, 20.0) / 20.0 * 2.0
        reward -= min(result.end_effector_to_cup_cm, 20.0) / 20.0 * 2.0

        if result.failure_type == "gripper_close_failure":
            reward -= 1.0
        elif result.failure_type == "lift_slip":
            reward -= 1.5
        elif result.failure_type == "localization_error":
            reward -= 0.5

        return float(reward)

    def _append_rl_log(self, action, result, reward):
        payload = {
            "episode_index": self.episode_index,
            "action": [float(x) for x in np.asarray(action).reshape(-1)],
            "reward": reward,
            "success": bool(result.success),
            "lift_success": bool(result.lift_success),
            "failure_type": result.failure_type,
            "prediction_error_cm": float(result.prediction_error_cm),
            "end_effector_to_cup_cm": float(result.end_effector_to_cup_cm),
        }
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def step(self, action):
        self.runner.motion = self._map_action_to_motion(action)
        result = self.runner.run_episode(
            episode_index=self.episode_index,
            seed=self.base_seed + self.episode_index,
            execute_place=not self.skip_place,
        )
        self.runner.append_result(result)
        reward = self._compute_reward(result)
        self._append_rl_log(action, result, reward)
        self.episode_index += 1

        info = {
            "success": result.success,
            "lift_success": result.lift_success,
            "failure_type": result.failure_type,
            "prediction_error_cm": result.prediction_error_cm,
            "end_effector_to_cup_cm": result.end_effector_to_cup_cm,
        }
        return self._constant_obs(), reward, True, False, info

    def close(self):
        return None
