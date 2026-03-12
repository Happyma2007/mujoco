import numpy as np
from stable_baselines3 import PPO
from venv.gimbal_env import TwoAxisGimbalEnv

env = TwoAxisGimbalEnv()
model = PPO.load("ppo_two_axis_gimbal")

obs, info = env.reset(seed=0)

for _ in range(500):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    print(
        f"yaw={obs[0]:.3f}, pitch={obs[1]:.3f}, "
        f"target=({obs[4]:.3f}, {obs[5]:.3f}), reward={reward:.3f}"
    )

    if terminated or truncated:
        obs, info = env.reset()