'''
 @Author: Prince Wang 
 @Date: 2024-02-22 
 @Last Modified by:   Prince Wang 
 @Last Modified time: 2023-10-24 23:04:04 
'''
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import A2C,PPO,DDPG,TD3
from FR_Gym.Fr5_env import FR5_Env
from FR_Gym.Fr5_pick_place_env import FR5PickPlaceEnv
import time
from utils.arguments import get_args

def main():
    args, kwargs = get_args()
    if args.task in ("pick", "pick_place"):
        env = FR5PickPlaceEnv(gui=args.gui, task_mode=args.task)
    else:
        env = FR5_Env(gui=args.gui)
    env.render()
    model = PPO.load(args.model_path)
    expected_shape = tuple(env.observation_space.shape)
    loaded_shape = tuple(model.observation_space.shape)
    if loaded_shape != expected_shape:
        env.close()
        raise ValueError(
            f"Model observation shape {loaded_shape} does not match task '{args.task}' environment shape {expected_shape}. "
            f"Please pass a model trained for this task with --model_path."
        )
    test_num = args.test_num  # 测试次数
    success_num = 0  # 成功次数
    print("测试次数：",test_num)
    for i in range(test_num):
        state,_ = env.reset()
        done = False 
        score = 0
        # time.sleep(3)
        
        while not done:
            # action = env.action_space.sample()     # 随机采样动作
            action, _ = model.predict(observation=state,deterministic=True)
            # print("state:",state)
            # print("action:",action)
            state, reward, done, _,info = env.step(action=action)
            score += reward
            # env.render()
            time.sleep(0.01)

        if info['is_success']:
            success_num += 1
        print("奖励：",score)
    success_rate = success_num/test_num
    print("成功率：",success_rate)
    env.close()

if __name__ == '__main__':
    main()
