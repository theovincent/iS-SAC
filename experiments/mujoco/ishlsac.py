import os
import sys

import numpy as np
import random

import jax

from experiments.base.sac import train
from experiments.base.utils import prepare_logs
from slimsac.environments.mujoco import Mujoco
from slimsac.networks.ishlsac import isHLSAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.samplers import UniformSamplingDistribution


def run(argvs=sys.argv[1:]):
    env_name, algo_name = os.path.abspath(__file__).split("/")[-2], os.path.abspath(__file__).split("/")[-1][:-3]
    p = prepare_logs(env_name, algo_name, argvs)

    random.seed(p["seed"])
    np.random.seed(p["seed"])

    q_key, train_key = jax.random.split(jax.random.PRNGKey(p["seed"]))

    env = Mujoco(p["experiment_name"].split("_")[-1], p["seed"])
    eval_env = Mujoco(p["experiment_name"].split("_")[-1], p["seed"])

    rb = ReplayBuffer(
        sampling_distribution=UniformSamplingDistribution(p["seed"]),
        batch_size=p["batch_size"],
        max_capacity=p["replay_buffer_capacity"],
        stack_size=1,
        update_horizon=p["update_horizon"],
        gamma=p["gamma"],
        compress=False,
    )
    agent = isHLSAC(
        q_key,
        env.observation_dim,
        env.action_dim,
        learning_rate=p["learning_rate"],
        gamma=p["gamma"],
        update_horizon=p["update_horizon"],
        update_to_data=p["update_to_data"],
        tau=p["tau"],
        features_pi=p["features_pi"],
        features_qf=p["features_qf"],
        layer_norm=p["layer_norm"],
        batch_norm=p["batch_norm"],
        batch_norm_mode=p["batch_norm_mode"],
        use_simba=p["use_simba"],
        simba_num_blocks=p["simba_num_blocks"],
        simba_hidden_dim=p["simba_hidden_dim"],
        n_networks=p["n_networks"],
        n_bins=p["n_bins"],
        min_value=p["min_value"],
        max_value=p["max_value"],
        sigma=p["sigma"],
    )
    train(train_key, p, agent, env, eval_env, rb)


if __name__ == "__main__":
    run()
