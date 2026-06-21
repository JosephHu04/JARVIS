'''
Author: wangziyuan
Date: 2024-04-10 22:55:27
LastEditors: wangziyuan
LastEditTime: 2024-05-09 16:16:12
'''

import argparse
import time
from pathlib import Path
now = time.strftime('%m%d-%H%M%S', time.localtime())

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def get_args():
    parser = argparse.ArgumentParser(description="Running time configurations")
    
    parser.add_argument('--model_path', type=str, default=str(PROJECT_ROOT / "models" / "PPO" / "best_model.zip"))
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=str(PROJECT_ROOT / "models" / "PPO" / now))
    parser.add_argument('--logs_dir', type=str, default=str(PROJECT_ROOT / "logs" / "PPO" / now))
    parser.add_argument('--checkpoints', type=str, default=str(PROJECT_ROOT / "checkpoints" / "PPO" / now))
    parser.add_argument('--test', type=str, default=str(PROJECT_ROOT / "logs" / "test" / now))
    parser.add_argument('--timesteps', type=int, default=30000)
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--num_envs', type=int, default=16)
    parser.add_argument('--task', type=str, default='grasp', choices=['grasp', 'pick', 'pick_place'])
    parser.add_argument('--load_model_path', type=str, default="")
    parser.add_argument('--eval_freq', type=int, default=3000)
    parser.add_argument('--n_eval_episodes', type=int, default=100)


    args = parser.parse_args()

    kwargs = vars(args)

    return args, kwargs
