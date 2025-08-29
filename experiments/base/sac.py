import time
import jax
import numpy as np
from collections import deque
from tqdm import trange

from experiments.base.utils import save_data
from slimsac.algorithms.sac import SAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.utils import collect_single_sample, evaluate_policy
from slimsac.utils.analysis import Analyzer


def train(key: jax.random.PRNGKey, p: dict, agent: SAC, env, eval_env, rb: ReplayBuffer):
    env.reset()
    rolling_returns = deque(maxlen=100)
    rolling_successes = deque(maxlen=100)
    rolling_lengths = deque(maxlen=100)

    if p["analysis"]:
        analyzer = Analyzer(p)

    episode_return = 0
    episode_success = 0
    episode_length = 0
    start_time = time.time()

    for n_training_steps in trange(1, p["n_samples"] + 1, desc="Training", miniters=10000, maxinterval=1000):
        key, update_key, exploration_key = jax.random.split(key, 3)

        reward, has_reset, success = collect_single_sample(exploration_key, env, agent, rb, p, n_training_steps)
        episode_return += reward
        if success:
            episode_success += success
        episode_length += 1

        if has_reset:
            rolling_returns.append(episode_return)
            rolling_successes.append(episode_success > 0)
            rolling_lengths.append(episode_length)
            episode_return = 0
            episode_success = 0
            episode_length = 0

        if n_training_steps >= p["n_initial_samples"]:
            for _ in range(env.action_repeat):
                key, update_key = jax.random.split(update_key)
                critic_grads = agent.update_online_params(rb, key)

            if n_training_steps % 10_000 == 0:
                eval_reward, eval_ep_length, eval_success = evaluate_policy(eval_env, agent, p)
                log_dict = {
                    "n_training_steps": n_training_steps,
                    "performances/eval_reward": eval_reward,
                    "performances/eval_ep_length": eval_ep_length,
                    "performances/train_reward": np.mean(rolling_returns),
                    "performances/train_ep_length": np.mean(rolling_lengths),
                    "fps": n_training_steps / (time.time() - start_time),
                }

                if success is not None:
                    log_dict.update(
                        {
                            "performances/train_success": np.mean(rolling_successes),
                            "performances/eval_success": eval_success,
                        }
                    )

                if p["analysis"]:
                    log_dict.update(
                        analyzer.analyze(
                            agent.critic_params, critic_grads, rb.sample(size=2048), agent.filter_last_layer
                        )
                    )
                log_dict.update(agent.get_logs())

                p["wandb"].log(log_dict)

    list_rolling_successes = None
    if success is not None:
        list_rolling_successes = list(rolling_successes)
    save_data(p, list(rolling_returns), list_rolling_successes, list(rolling_lengths), agent.get_model())
