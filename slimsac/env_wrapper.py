import gymnasium as gym
import numpy as np


class SACEnvWrapper:
    def __init__(self, name, seed, render_mode=None):
        self.rng = np.random.default_rng(seed)
        self.env = gym.make(name, render_mode=render_mode)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    # Called when stored in the replay buffer
    @property
    def observation(self) -> np.ndarray:
        return np.copy(self.state)

    def reset(self):
        self.state, _ = self.env.reset(seed=int(self.rng.integers(0, 1_000_000)))
        self.n_steps = 0

    def step(self, action):
        self.state, reward, absorbing, _, _ = self.env.step(action)
        self.n_steps += 1

        return reward, absorbing
