import numpy as np
from myosuite.utils import gym as myo_gym

MYOSUITE_TASKS_DICT = {
    "myo-reach": "myoHandReachFixed-v0",
    "myo-reach-hard": "myoHandReachRandom-v0",
    "myo-pose": "myoHandPoseFixed-v0",
    "myo-pose-hard": "myoHandPoseRandom-v0",
    "myo-obj-hold": "myoHandObjHoldFixed-v0",
    "myo-obj-hold-hard": "myoHandObjHoldRandom-v0",
    "myo-key-turn": "myoHandKeyTurnFixed-v0",
    "myo-key-turn-hard": "myoHandKeyTurnRandom-v0",
    "myo-pen-twirl": "myoHandPenTwirlFixed-v0",
    "myo-pen-twirl-hard": "myoHandPenTwirlRandom-v0",
}


class MyoSuite:
    def __init__(self, task_name, seed):
        self.rng = np.random.default_rng(seed)
        self.env = myo_gym.make(MYOSUITE_TASKS_DICT[task_name])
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
        action = np.asarray(action)
        self.state, reward, absorbing, _, info = self.env.step(self.action_scaler * action)
        self.n_steps += 1
        success = int(info["solved"])

        if absorbing:
            return reward, True, success
        else:
            self.state, reward_2, absorbing, _, info = self.env.step(self.action_scaler * action)
            self.n_steps += 1

            return reward + reward_2, absorbing, success + int(info["solved"])

    def random_action(self):
        return self.env.action_space.sample()
