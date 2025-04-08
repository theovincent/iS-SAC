import jax
import numpy as np
import time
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
    episode_returns_per_epoch = [[0]]
    episode_lengths_per_epoch = [[0]]
    critic_losses_per_epoch = [[0]]
    actor_losses_per_epoch = [[0]]

    for idx_epoch in tqdm(range(p["n_epochs"])):
        n_training_steps_epoch = 0
        has_reset = False
        start_time = time.time()

        while n_training_steps_epoch < p["n_training_steps_per_epoch"] or not has_reset:
            key, update_key, exploration_key = jax.random.split(key, 3)
            reward, has_reset = collect_single_sample(
                exploration_key, env, agent, rb, p, n_training_steps
            )

            n_training_steps_epoch += 1
            n_training_steps += 1

            episode_returns_per_epoch[idx_epoch][-1] += reward
            episode_lengths_per_epoch[idx_epoch][-1] += 1
            if has_reset and n_training_steps_epoch < p["n_training_steps_per_epoch"]:
                episode_returns_per_epoch[idx_epoch].append(0)
                episode_lengths_per_epoch[idx_epoch].append(0)
                critic_losses_per_epoch[idx_epoch].append(0)
                actor_losses_per_epoch[idx_epoch].append(0)

            if n_training_steps > p["learning_starts"]:
                critic_loss, actor_loss, _ = agent.update_online_params(n_training_steps, rb, update_key)
                critic_losses_per_epoch[idx_epoch][-1] += critic_loss
                actor_losses_per_epoch[idx_epoch][-1] += actor_loss

        fps = n_training_steps_epoch / (time.time() - start_time)
        avg_return = np.mean(episode_returns_per_epoch[idx_epoch])
        avg_length_episode = np.mean(episode_lengths_per_epoch[idx_epoch])
        avg_critic_loss = np.mean(critic_losses_per_epoch[idx_epoch])
        avg_actor_loss = np.mean(actor_losses_per_epoch[idx_epoch])
        n_episodes = len(episode_lengths_per_epoch[idx_epoch])
        eval_return, eval_length = evaluate_policy(env, agent, p)
        print(f"\nEpoch {idx_epoch}: Return {avg_return:.2f} ({n_episodes} episodes) | Eval: Return {eval_return:.2f}, Length {eval_length:.1f} | FPS: {fps:.1f}\n", flush=True)

        p["wandb"].log(
            {
                "epoch": idx_epoch,
                "n_training_steps": n_training_steps,
                "rollout/avg_return": avg_return,
                "rollout/avg_length_episode": avg_length_episode,
                "train/avg_critic_loss": avg_critic_loss,
                "train/avg_actor_loss": avg_actor_loss,
                "train/fps": fps,
                "eval/avg_return": eval_return,
                "eval/avg_length_episode": eval_length,
            }
        )

        if idx_epoch < p["n_epochs"] - 1:
            episode_returns_per_epoch.append([0])
            episode_lengths_per_epoch.append([0])
            critic_losses_per_epoch.append([0])
            actor_losses_per_epoch.append([0])

        save_data(p, episode_returns_per_epoch, episode_lengths_per_epoch, agent.get_model())
