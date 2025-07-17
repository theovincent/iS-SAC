import os
import time
import jax
import numpy as np
import jax.numpy as jnp
from collections import deque
from tqdm import trange

from experiments.base.utils import save_data
from slimsac.networks.sac import SAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.utils import collect_single_sample, evaluate_policy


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

    evaluate_q_frequency = 5000
    n_eval_pairs = 100000
    q_eval_snapshots = []
    buffer_path = "buffer.npz"
    if os.path.exists(buffer_path):
        all_states, all_actions = ReplayBuffer.load_states_actions(buffer_path)
        idx = np.random.choice(len(all_states), size=n_eval_pairs, replace=False)
        eval_states = jnp.array(all_states[idx])
        eval_actions = jnp.array(all_actions[idx])
    else:
        eval_states = eval_actions = None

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

        if eval_states is not None and (n_training_steps % evaluate_q_frequency) == 0:
            q_vals = jax.vmap(
                agent.critic.apply,
                in_axes=(0, None, None, None),
                out_axes=1,
            )(
                agent.critic_params,
                eval_states,
                eval_actions,
                True,
            )
            q_eval_snapshots.append(np.array(q_vals))

    save_data(p, list(rolling_returns), list(rolling_lengths), agent.get_model())
    rb.save_states_actions("buffer.npz")
    if q_eval_snapshots:
        all_q = np.stack(q_eval_snapshots, axis=0)
        np.savez_compressed("q_eval_snapshots.npz", q_values=all_q)
