import numpy as np
from flax import struct
from stable_baselines3.common.buffers import ReplayBuffer as SB3Buffer
from stable_baselines3.common.buffers import ReplayBufferSamples
from slimsac.sample_collection.replay_buffer import TransitionElement
from gymnasium import spaces


@struct.dataclass
class ReplayBatch:
    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_state: np.ndarray
    is_terminal: np.ndarray
    episode_end: np.ndarray


class SB3ReplayBuffer:
    def __init__(
        self,
        sampling_distribution,  # Ignored
        batch_size: int,
        max_capacity: int,
        stack_size: int = 1,  # Ignored
        update_horizon: int = 1,  # Ignored
        gamma: float = 0.99,  # Ignored
        compress: bool = False,  # Ignored
        clipping: callable = None,
        observation_space: spaces.Space = None,
        action_space: spaces.Space = None,
        device: str = "cpu",
    ):
        self.batch_size = batch_size
        self._clipping = clipping
        self.device = device

        self._rb = SB3Buffer(
            buffer_size=max_capacity,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            n_envs=1,
        )

        self._last_obs = None

    def add(self, transition: TransitionElement):
        if self._last_obs is None:
            self._last_obs = transition.observation
            return

        reward = transition.reward
        if self._clipping is not None:
            reward = self._clipping(reward)

        self._rb.add(
            obs=self._last_obs[None],
            next_obs=transition.observation[None],
            action=transition.action[None],
            reward=np.array([reward], dtype=np.float32),
            done=np.array([transition.is_terminal], dtype=np.float32),
            infos=[{"TimeLimit.truncated": transition.episode_end}],
        )

        if transition.episode_end or transition.is_terminal:
            self._last_obs = None
        else:
            self._last_obs = transition.observation

    def sample(self, size=None):
        sample: ReplayBufferSamples = self._rb.sample(batch_size=size or self.batch_size)
        return ReplayBatch(
            state=sample.observations.cpu().numpy()[..., None],
            action=sample.actions.cpu().numpy(),
            reward=sample.rewards.squeeze(-1).cpu().numpy(),
            next_state=sample.next_observations.cpu().numpy()[..., None],
            is_terminal=sample.dones.squeeze(-1).cpu().numpy(),
            episode_end=np.zeros_like(sample.dones.squeeze(-1).cpu().numpy()),
        )

    def reset(self):
        self._last_obs = None
