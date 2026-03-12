import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from gymnasium.utils.env_checker import check_env
from venv.gimbal_env import TwoAxisGimbalEnv

env = TwoAxisGimbalEnv()
check_env(env)
print("环境检查通过")

class TwoAxisGimbalEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self, xml_path="models/two_axis_gimbal.xml", render_mode=None):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer = None

        self.max_torque = 2.0
        self.max_steps = 500
        self.step_count = 0

        # 目标姿态
        self.target_yaw = 0.0
        self.target_pitch = 0.0

        # 动作空间：两个连续控制量
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # 观测空间
        obs_high = np.array([
            np.pi, np.pi/2,      # yaw, pitch
            20.0, 20.0,          # yaw_vel, pitch_vel
            np.pi, np.pi/2,      # target_yaw, target_pitch
            np.pi, np.pi/2       # yaw_error, pitch_error
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=-obs_high,
            high=obs_high,
            dtype=np.float32
        )

    def _get_obs(self):
        yaw = float(self.data.qpos[0])
        pitch = float(self.data.qpos[1])
        yaw_vel = float(self.data.qvel[0])
        pitch_vel = float(self.data.qvel[1])

        yaw_error = self.target_yaw - yaw
        pitch_error = self.target_pitch - pitch

        obs = np.array([
            yaw,
            pitch,
            yaw_vel,
            pitch_vel,
            self.target_yaw,
            self.target_pitch,
            yaw_error,
            pitch_error
        ], dtype=np.float32)

        return obs

    def _get_reward(self, action):
        yaw = float(self.data.qpos[0])
        pitch = float(self.data.qpos[1])
        yaw_vel = float(self.data.qvel[0])
        pitch_vel = float(self.data.qvel[1])

        yaw_error = self.target_yaw - yaw
        pitch_error = self.target_pitch - pitch

        reward = (
            - 5.0 * (yaw_error ** 2 + pitch_error ** 2)
            - 0.1 * (yaw_vel ** 2 + pitch_vel ** 2)
            - 0.01 * float(np.sum(action ** 2))
        )

        if abs(yaw_error) < 0.03 and abs(pitch_error) < 0.03:
            reward += 1.0

        return reward

    def _is_terminated(self):
        # 这里先不设置失败终止，采用固定长度回合
        return False

    def _is_truncated(self):
        return self.step_count >= self.max_steps

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.data = mujoco.MjData(self.model)
        self.step_count = 0

        # 随机初始姿态
        self.data.qpos[0] = self.np_random.uniform(-0.5, 0.5)   # yaw
        self.data.qpos[1] = self.np_random.uniform(-0.3, 0.3)   # pitch
        self.data.qvel[:] = 0.0

        # 随机目标姿态（训练时更泛化）
        self.target_yaw = self.np_random.uniform(-0.8, 0.8)
        self.target_pitch = self.np_random.uniform(-0.4, 0.4)

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        ctrl = action * self.max_torque

        self.data.ctrl[0] = ctrl[0]
        self.data.ctrl[1] = ctrl[1]

        # 每个 RL step 推进几次物理仿真，会更稳定
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        obs = self._get_obs()
        reward = self._get_reward(action)
        terminated = self._is_terminated()
        truncated = self._is_truncated()

        info = {
            "target_yaw": self.target_yaw,
            "target_pitch": self.target_pitch
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass