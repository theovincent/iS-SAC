import os
import sys

import jax

from experiments.base.sac import train
from experiments.base.utils import prepare_logs
from slimsac.env_wrapper import SACEnvWrapper
from slimsac.networks.isac import iSAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.samplers import UniformSamplingDistribution


def run(argvs=sys.argv[1:]):
    algo_name = os.path.abspath(__file__).split("/")[-1][:-3]
    p = prepare_logs(algo_name, argvs)

    q_key, train_key = jax.random.split(jax.random.PRNGKey(p["seed"]))

    env = SACEnvWrapper(p["env_name"], p["seed"])
    rb = ReplayBuffer(
        sampling_distribution=UniformSamplingDistribution(p["seed"]),
        batch_size=p["batch_size"],
        max_capacity=p["replay_buffer_capacity"],
        stack_size=1,
        update_horizon=p["update_horizon"],
        gamma=p["gamma"],
        compress=False,
    )
    agent = iSAC(
        q_key,
        env.observation_space,
        env.action_space,
        learning_rate=p["learning_rate"],
        gamma=p["gamma"],
        update_horizon=p["update_horizon"],
        update_to_data=p["update_to_data"],
        tau=p["tau"],
        net_arch_pi=p["net_arch_pi"],
        net_arch_qf=p["net_arch_qf"],
        n_networks=p["n_networks"],
    )
    train(train_key, p, agent, env, rb)


if __name__ == "__main__":
    run()
