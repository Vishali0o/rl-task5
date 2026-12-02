# Task 5 (CARLA part): Stable-Baselines3 SAC on gym-carla 'carla-v0', memory-safe.
#
# The original train_task5.py feeds the raw 786,532-value observation to SB3's
# MlpPolicy. With buffer_size=20000 the replay buffer would need ~126 GB (pod has
# 16 GB), and the first layer alone has ~200M weights. This version wraps the env
# so each observation becomes 4 grayscale 64x64 camera images (scaled to 0-1) plus
# the 100 extra state values: 16,484 numbers, ~2.6 GB of replay buffer.
#
# Run from ~/persistent/carla-gym-env (needs sac_scratch.py in the same folder),
# with CARLA running on port 4000, in the carla37 env:
#   python train_task5_fixed.py --steps 5000
import argparse

import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC

from sac_scratch import make_env, ObsProcessor


class SmallObs(gym.ObservationWrapper):
    def __init__(self, env, size=64, cam_last=False):
        super(SmallObs, self).__init__(env)
        self.proc = ObsProcessor(size, rgb=False, cam_first=not cam_last)
        n = self.proc.channels * size * size + 100
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n,), dtype=np.float32)

    def observation(self, obs):
        img, extra = self.proc(obs)
        return np.concatenate([img.reshape(-1).astype(np.float32) / 255.0, extra]).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--buffer', type=int, default=20000)
    p.add_argument('--port', type=int, default=4000)
    p.add_argument('--cam-last', action='store_true')
    a = p.parse_args()

    env = SmallObs(make_env(a.port, 1000), cam_last=a.cam_last)
    model = SAC("MlpPolicy", env, device="cuda", buffer_size=a.buffer, learning_starts=500,
                verbose=1, tensorboard_log="./tensorboard_task5/")
    model.learn(total_timesteps=a.steps, log_interval=1, tb_log_name="SAC_carla_sb3")
    model.save("SAC_task5_sb3")
    print("Done Training")


if __name__ == '__main__':
    main()
