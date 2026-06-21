import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from coppeliasim_rl_env import UR5GraspTuningEnv


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PPO to tune UR5 grasp parameters on top of the scripted CoppeliaSim grasp pipeline."
    )
    parser.add_argument("--preset", default="fast_eval", choices=["default", "cautious", "tight", "fast_eval"])
    parser.add_argument("--model-path", default="machine_learning/cup_position_model.h5")
    parser.add_argument("--output-dir", default="results/rl_grasp_tuning/ppo_run")
    parser.add_argument("--total-timesteps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speedup", type=float, default=1.0)
    parser.add_argument("--include-place", action="store_true", help="Include the placement stage in the RL reward.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def make_env():
        env = UR5GraspTuningEnv(
            preset=args.preset,
            model_path=args.model_path,
            output_dir=output_dir,
            speedup=args.speedup,
            skip_place=not args.include_place,
            seed=args.seed,
        )
        return Monitor(env)

    env = DummyVecEnv([make_env])
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        verbose=1,
        seed=args.seed,
        tensorboard_log=str(output_dir / "tb"),
    )
    model.learn(total_timesteps=args.total_timesteps, progress_bar=True)
    model_path = output_dir / "ppo_grasp_tuner.zip"
    model.save(model_path)

    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)

    print(
        json.dumps(
            {
                "status": "ok",
                "model_path": str(model_path),
                "output_dir": str(output_dir),
                "total_timesteps": args.total_timesteps,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
