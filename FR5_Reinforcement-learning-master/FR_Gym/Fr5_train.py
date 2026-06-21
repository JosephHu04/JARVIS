'''
 @Author: Prince Wang 
 @Date: 2024-02-22 
 @Last Modified by:   Prince Wang 
 @Last Modified time: 2023-10-24 23:04:04 
'''
import os
import sys
from pathlib import Path
os.environ['KMP_DUPLICATE_LIB_OK']='True'
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import A2C,PPO,DDPG,TD3,SAC
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
from FR_Gym.Fr5_env import FR5_Env
from FR_Gym.Fr5_pick_place_env import FR5PickPlaceEnv
import time

from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback,CallbackList,BaseCallback,CheckpointCallback
from FR_Gym.Callback import TensorboardCallback
from loguru import logger
from utils.arguments import get_args

now = time.strftime('%m%d-%H%M%S', time.localtime())
args, kwargs = get_args()

# HACK
models_dir = args.models_dir
logs_dir = args.logs_dir
checkpoints = args.checkpoints
test = args.test

def make_env(i):
    def _init():
        if args.task in ("pick", "pick_place"):
            env = FR5PickPlaceEnv(gui=bool(args.gui and i == 0), task_mode=args.task)
        else:
            env = FR5_Env(gui=bool(args.gui and i == 0))
        env = Monitor(env, logs_dir)
        env.render()
        env.reset()
        return env
    set_random_seed(0)
    return _init

def main():
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(logs_dir):    
        os.makedirs(logs_dir)
    if not os.path.exists(checkpoints):
        os.makedirs(checkpoints)

    # Instantiate the env
    num_train = args.num_envs
    env = SubprocVecEnv([make_env(i) for i in range(num_train)])
    # env = DummyVecEnv([make_env() for i in range(num_train)])
    
    new_logger = configure(logs_dir, ["stdout", "csv", "tensorboard"])

    # HACK
    # Define and Train the agent
    if args.load_model_path:
        model = PPO.load(args.load_model_path, env=env, device="auto")
        model.tensorboard_log = logs_dir
        model.verbose = 1
    else:
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=logs_dir, batch_size=256, device="auto")
    # model = SAC("MlpPolicy",env, verbose=1, tensorboard_log=logs_dir,batch_size=256,device="cuda",gamma = 0.9,learning_rate = 0.00001)
    # model = PPO(policy = "MlpPolicy",
    #         env = env,
    #         learning_rate = 0.0003,
    #         n_steps = 2048,
    #         batch_size = 256,
    #         n_epochs = 10,
    #         gamma = 0.99,
    #         gae_lambda = 0.95,
    #         clip_range=  0.2,
    #         clip_range_vf = None,
    #         normalize_advantage = True,
    #         ent_coef = 0,
    #         vf_coef = 0.5,
    #         max_grad_norm = 0.5,
    #         use_sde = True,
    #         sde_sample_freq = -1,
    #         target_kl = None,
    #         stats_window_size = 100,
    #         tensorboard_log = logs_dir,
    #         policy_kwargs = dict(normalize_images=False),
    #         verbose = 1,
    #         seed = None,
    #         device = "cuda",
    #         _init_setup_model = True)

    model.set_logger(new_logger)
    tensorboard_callback = TensorboardCallback()
    
    # 创建测试环境回调函数
    eval_callback = EvalCallback(env, best_model_save_path=models_dir,
                             log_path=logs_dir, eval_freq=args.eval_freq,
                             deterministic=True, render=True, n_eval_episodes=args.n_eval_episodes)

    TIMESTEPS = args.timesteps
    for eposide in range(args.episodes):
        # 创建 CheckpointCallback 实例来保存模型检查点
        checkpoint_callback = CheckpointCallback(save_freq=1000, save_path=checkpoints)
        model.learn(total_timesteps=TIMESTEPS,
                    tb_log_name=f"PPO-run-eposide{eposide}", # TensorBoard 日志运行的名称
                    reset_num_timesteps=False,  # 是否重置模型的当前时间步数
                    callback=CallbackList([eval_callback,tensorboard_callback]),  # 在每一步调用的回调，可以用CheckpointCallback来创建一个存档点和规定存档间隔。
                    log_interval=10  #  记录一次信息的时间步数
                    )
        
        # 保存模型
        model.save(models_dir+f"/PPO-run-eposide{eposide}")
        logger.info(f"**************eposide--{eposide} saved**************")

if __name__ == '__main__':
    main()
