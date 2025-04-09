import time
import jax
import numpy as np
from collections import deque
from tqdm import tqdm

from experiments.base.utils import save_data
from slimsac.networks.sac import SAC
from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.sample_collection.utils import collect_single_sample, evaluate_policy


def train(
    key: jax.random.PRNGKey,
    p: dict,
    agent: SAC,
    env,
    rb: ReplayBuffer,
):
    n_training_steps = 0
    env.reset()
    rolling_returns = deque(maxlen=100)
    rolling_lengths = deque(maxlen=100)

    episode_return = 0
    episode_length = 0

    for idx_epoch in tqdm(range(p["n_epochs"])):
        n_training_steps_epoch = 0
        has_reset = False
        start_time = time.time()

        while n_training_steps_epoch < p["n_training_steps_per_epoch"] or not has_reset:
            key, update_key, exploration_key = jax.random.split(key, 3)
            reward, has_reset = collect_single_sample(
                exploration_key, env, agent, rb, p, n_training_steps
            )

            episode_return += reward
            episode_length += 1

            if has_reset:
                rolling_returns.append(episode_return)
                rolling_lengths.append(episode_length)
                episode_return = 0
                episode_length = 0

            if n_training_steps > p["learning_starts"]:
                critic_loss, actor_loss, _ = agent.update_online_params(n_training_steps, rb, update_key)
                ent_coef = agent.ent_coef.apply(agent.ent_coef_params)

                p["wandb"].log({
                    "global_step": n_training_steps,
                    "train/critic_loss": critic_loss,
                    "train/actor_loss": actor_loss,
                    "train/ent_coef": ent_coef,
                    "rollout/ep_rew_mean": np.mean(rolling_returns) if rolling_returns else 0.0,
                    "rollout/ep_len_mean": np.mean(rolling_lengths) if rolling_lengths else 0.0,
                })

            n_training_steps_epoch += 1
            n_training_steps += 1

        fps = n_training_steps_epoch / (time.time() - start_time)
        eval_return, eval_length = evaluate_policy(env, agent, p)
        print(f"\nEpoch {idx_epoch}: Eval Return {eval_return:.2f}, Eval Length {eval_length:.1f}\n", flush=True)
        p["wandb"].log({
            "epoch": idx_epoch,
            "eval/mean_reward": eval_return,
            "eval/mean_ep_length": eval_length,
            "train/fps": fps,
        })

        save_data(p, list(rolling_returns), list(rolling_lengths), agent.get_model())
