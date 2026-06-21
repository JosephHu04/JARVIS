import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO

from coppeliasim_rl_env import UR5GraspTuningEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO grasp-parameter tuner.")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained PPO .zip model.")
    parser.add_argument("--preset", default="fast_eval", choices=["default", "cautious", "tight", "fast_eval"])
    parser.add_argument("--model-path", default="machine_learning/cup_position_model.h5")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--speedup", type=float, default=1.0)
    parser.add_argument("--output-dir", default="results/rl_grasp_tuning/eval")
    parser.add_argument("--include-place", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = UR5GraspTuningEnv(
        preset=args.preset,
        model_path=args.model_path,
        output_dir=output_dir,
        speedup=args.speedup,
        skip_place=not args.include_place,
    )
    model = PPO.load(args.checkpoint)

    rewards = []
    success_count = 0
    lift_success_count = 0
    failure_breakdown = {}

    obs, _ = env.reset()
    for _ in range(args.episodes):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        success_count += int(info["success"])
        lift_success_count += int(info["lift_success"])
        failure_type = info["failure_type"]
        failure_breakdown[failure_type] = failure_breakdown.get(failure_type, 0) + 1
        if terminated or truncated:
            obs, _ = env.reset()

    summary = {
        "episodes": args.episodes,
        "mean_reward": sum(rewards) / max(len(rewards), 1),
        "success_rate": success_count / max(args.episodes, 1),
        "lift_success_rate": lift_success_count / max(args.episodes, 1),
        "failure_breakdown": failure_breakdown,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
