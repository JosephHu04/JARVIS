from pathlib import Path
import time

from stable_baselines3 import PPO

from FR_Gym.Fr5_env import FR5_Env


def main() -> None:
    root = Path(__file__).resolve().parent
    model_path = root / "models" / "PPO" / "best_model.zip"

    env = FR5_Env(gui=True)
    env.render()
    model = PPO.load(str(model_path))

    print("PyBullet GUI demo started.")
    print(f"Loading model from: {model_path}")

    try:
        for episode in range(3):
            state, _ = env.reset()
            done = False
            total_reward = 0.0

            while not done:
                action, _ = model.predict(observation=state, deterministic=True)
                state, reward, done, _, info = env.step(action=action)
                total_reward += reward
                time.sleep(0.02)

            print(
                f"Episode {episode + 1}: success={info.get('is_success')} "
                f"steps={info.get('step_num')} total_reward={total_reward:.2f}"
            )
            time.sleep(1.5)

        print("Demo finished. Keeping the PyBullet window open for 15 seconds.")
        time.sleep(15)
    finally:
        env.close()


if __name__ == "__main__":
    main()
