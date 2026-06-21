from pathlib import Path
import time

from stable_baselines3 import PPO

from FR_Gym.Fr5_pick_place_env import FR5PickPlaceEnv


def main() -> None:
    root = Path(__file__).resolve().parent
    model_path = root / "models" / "PPO" / "0426-201322" / "PPO-run-eposide11.zip"
    model = PPO.load(str(model_path))
    env = FR5PickPlaceEnv(gui=True, task_mode="pick")
    env.render()

    print(f"Using model: {model_path}")
    print("Retrying until one true grasp-lift success is shown.")

    try:
        for attempt in range(1, 11):
            state, _ = env.reset()
            done = False
            info = None
            while not done:
                action, _ = model.predict(state, deterministic=True)
                state, reward, done, _, info = env.step(action)
                time.sleep(0.02)
            print(f"Attempt {attempt}: success={info.get('is_success')} left={info.get('left_contact')} right={info.get('right_contact')}")
            if info.get("is_success"):
                print("True grasp success shown. Keeping window open for 15 seconds.")
                time.sleep(15)
                return
            time.sleep(1.0)

        print("No success in retry budget. Keeping window open for 10 seconds.")
        time.sleep(10)
    finally:
        env.close()


if __name__ == "__main__":
    main()
