from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from venv.gimbal_env import TwoAxisGimbalEnv


def make_env():
    return Monitor(TwoAxisGimbalEnv())


if __name__ == "__main__":
    env = make_vec_env(make_env, n_envs=4)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log="./ppo_gimbal_tensorboard/"
    )

    model.learn(total_timesteps=300_000)
    model.save("ppo_two_axis_gimbal")