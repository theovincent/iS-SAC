import os
import sys

import jax

from experiments.base.sac import train
from experiments.base.utils import prepare_logs
from slimsac.env_wrapper import DQNEnvWrapper
from slimsac.networks.sac import DQN
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.samplers import UniformSamplingDistribution


def run(argvs=sys.argv[1:]):
    algo_name = os.path.abspath(__file__).split("/")[-1][:-3]
    p = prepare_logs(algo_name, argvs)

    q_key, train_key = jax.random.split(jax.random.PRNGKey(p["seed"]))

    env = DQNEnvWrapper(p["env_name"])
    rb = ReplayBuffer(
        sampling_distribution=UniformSamplingDistribution(p["seed"]),
        batch_size=p["batch_size"],
        max_capacity=p["replay_buffer_capacity"],
        stack_size=1,
        update_horizon=p["update_horizon"],
        gamma=p["gamma"],
        compress=True,
    )
    agent = DQN(
        q_key,
        env.observation_shape[0],
        env.n_actions,
        features=p["features"],
        architecture_type=p["architecture_type"],
        learning_rate=p["learning_rate"],
        gamma=p["gamma"],
        update_horizon=p["update_horizon"],
        update_to_data=p["update_to_data"],
        target_update_frequency=p["target_update_frequency"],
    )
    train(train_key, p, agent, env, rb)


if __name__ == "__main__":
    run()
