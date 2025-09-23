import os

os.environ["MUJOCO_GL"] = "glfw"

import gymnasium as gym
import numpy as np
import inspect
import humanoid_bench
import humanoid_bench.env as hb_env

for _, cls in inspect.getmembers(hb_env, inspect.isclass):
    md = getattr(cls, "metadata", None)
    if isinstance(md, dict):
        md["render_modes"] = ["human", "rgb_array", "depth_array"]

from gymnasium.envs.mujoco import mujoco_rendering as _mjr

_mjr.MujocoRenderer._get_viewer = lambda self, render_mode: None


class HumanoidBench:
    def __init__(self, task_name, seed):
        self.rng = np.random.default_rng(seed)
        task_name = task_name.replace("-simple", "_simple").replace("-hard", "_hard")
        self.env = gym.make(task_name + "-v0", seed=seed)
        self.observation_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0]
        self.env.action_space.seed(seed)
        self.action_scaler = float(self.env.env.action_space.high_repr)
        self.action_repeat = 2

    # Called when stored in the replay buffer
    @property
    def observation(self) -> np.ndarray:
        return np.copy(self.state)

    def reset(self):
        self.state, _ = self.env.reset(seed=int(self.rng.integers(0, 1_000_000)))
        self.n_steps = 0

    def step(self, action):
        # action repeat = 2
        self.state, reward, absorbing, _, _ = self.env.step(self.action_scaler * action)
        self.n_steps += 1

        if absorbing:
            return reward, True, None
        else:
            self.state, reward_2, absorbing, _, _ = self.env.step(self.action_scaler * action)
            self.n_steps += 1

            return reward + reward_2, absorbing, None

    def random_action(self):
        return self.env.action_space.sample()
