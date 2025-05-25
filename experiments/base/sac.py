import time
import jax
import numpy as np
import jax.numpy as jnp
from collections import deque
from tqdm import trange, tqdm

from experiments.base.utils import save_data
from slimsac.networks.sac import SAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer, TransitionElement
from slimsac.sample_collection.utils import collect_single_sample, evaluate_policy, update_rolling_stats_with_experience


def train_online(
    key: jax.random.PRNGKey,
    p: dict,
    agent: SAC,
    env,
    eval_env,
    rb: ReplayBuffer,
    eval_freq: int = 10000,
    log_interval: int = 2500,
):
    env.reset()
    rolling_returns = deque(maxlen=100)
    rolling_lengths = deque(maxlen=100)

    episode_return = 0
    episode_length = 0
    start_time = time.time()

    for n_training_steps in trange(1, p["n_samples"] + 1, desc="Online Training"):
        key, update_key, exploration_key = jax.random.split(key, 3)

        reward, has_reset = collect_single_sample(exploration_key, env, agent, rb, p, n_training_steps)
        episode_return += reward
        episode_length += 1

        if has_reset:
            rolling_returns.append(episode_return)
            rolling_lengths.append(episode_length)
            episode_return = 0
            episode_length = 0

        if n_training_steps > p["learning_starts"]:
            agent.update_online_params(n_training_steps, rb, update_key)

            if n_training_steps % eval_freq == 0:
                eval_mean_reward, eval_mean_ep_length = evaluate_policy(eval_env, agent, p)
                p["wandb"].log(
                    {
                        "n_training_steps": n_training_steps,
                        "performances/eval_reward": eval_mean_reward,
                        "performances/eval_ep_length": eval_mean_ep_length,
                    }
                )

            if n_training_steps % log_interval == 0:
                fps = n_training_steps / (time.time() - start_time)
                log_dict = {
                    "n_training_steps": n_training_steps,
                    "performances/train_reward": np.mean(rolling_returns),
                    "performances/train_ep_length": np.mean(rolling_lengths),
                    "fps": fps,
                }
                log_dict.update(agent.get_logs())

                p["wandb"].log(log_dict)

    save_data(p, list(rolling_returns), list(rolling_lengths), agent.get_model())


def _fill_replay_buffer(dataset: list[dict], rb: ReplayBuffer, agent):
    for t in tqdm(dataset, desc="Filling Replay Buffer"):
        rb.add(
            TransitionElement(
                observation=t["observation"],
                action=t["action"],
                reward=t["reward"] if rb._clipping is None else rb._clipping(t["reward"]),
                is_terminal=t["terminated"],
                episode_end=t["terminated"] or t["truncated"],
            )
        )
        update_rolling_stats_with_experience(rb, agent)


def train_offline(
    key: jax.random.PRNGKey,
    p: dict,
    agent: SAC,
    eval_env,
    rb: ReplayBuffer,
    eval_freq: int = 10_000,
    log_interval: int = 2_500,
):
    _fill_replay_buffer(eval_env.transitions, rb, agent)
    start_time = time.time()

    for n_training_steps in trange(1, p["n_samples"] + 1, desc="Offline Training"):
        key, update_key = jax.random.split(key)
        agent.update_online_params(n_training_steps, rb, update_key)

        if n_training_steps % eval_freq == 0:
            eval_mean_reward, eval_mean_ep_length = evaluate_policy(eval_env, agent, p)
            log_data = {
                "n_training_steps": n_training_steps,
                "performances/eval_reward": eval_mean_reward,
                "performances/eval_ep_length": eval_mean_ep_length,
            }

            try:
                log_data["performances/eval_reward_normalised"] = (
                    eval_env.get_normalized_score(eval_mean_reward)
                )
            except ValueError:
                pass

            p["wandb"].log(log_data)

        if n_training_steps % log_interval == 0:
            fps = n_training_steps / (time.time() - start_time)
            logs = {
                "n_training_steps": n_training_steps,
                "fps": fps,
            }
            logs.update(agent.get_logs())
            p["wandb"].log(logs)

    save_data(p, [], [], agent.get_model())
