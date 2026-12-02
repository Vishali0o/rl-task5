import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback

def main():
    env = make_vec_env("CarRacing-v3", n_envs=8)   # Monitor wrapper added automatically
    env = VecFrameStack(env, n_stack=4)            # gives the agent a sense of velocity

    eval_env = VecFrameStack(make_vec_env("CarRacing-v3", n_envs=1), n_stack=4)
    eval_cb = EvalCallback(eval_env, eval_freq=10_000, n_eval_episodes=3,
                           best_model_save_path="./models", log_path="./eval_logs")

    model = PPO(
        "CnnPolicy", env,
        n_steps=512, batch_size=256, learning_rate=3e-4,
        gamma=0.99, ent_coef=0.01,
        tensorboard_log="./tb_logs", verbose=1, device="auto",
    )
    model.learn(total_timesteps=5_000, callback=eval_cb, tb_log_name="ppo_carracing")
    model.save("ppo_carracing_final")

if __name__ == "__main__":   # needed for SubprocVecEnv/multiprocessing
    main()
