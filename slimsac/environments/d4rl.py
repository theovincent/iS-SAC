import numpy as np
import minari


class D4RL:
    def __init__(self, task_name, seed):
        self.rng = np.random.default_rng(seed)
        self.transitions, self.dataset = load_minari_dataset("D4RL/" + task_name)
        self.env = self.dataset.recover_environment(eval_env=True)
        self.observation_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0]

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

    def get_normalized_score(self, raw_return):
        return minari.get_normalized_score(self.dataset, raw_return)


def load_minari_dataset(dataset_id: str):
    dataset = minari.load_dataset(dataset_id, download=True)
    transitions = []

    for episode_data in dataset.iterate_episodes():
        observations = episode_data.observations
        actions = episode_data.actions
        rewards = episode_data.rewards
        terminations = episode_data.terminations
        truncations = episode_data.truncations

        for t in range(len(actions)):
            transitions.append(
                {
                    "observation": observations[t],
                    "action": actions[t],
                    "reward": rewards[t],
                    "terminated": terminations[t],
                    "truncated": truncations[t],
                }
            )
    return transitions, dataset
