import jax
import time
from tqdm import tqdm

from experiments.base.utils import save_data, MetricTracker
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
    metrics = MetricTracker([
        "episode_returns",
        "episode_lengths",
        "critic_losses",
        "actor_losses",
    ])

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

            metrics.add_to_last("episode_returns", reward)
            metrics.add_to_last("episode_lengths", 1)

            if has_reset and n_training_steps_epoch < p["n_training_steps_per_epoch"]:
                metrics.append_new_episode()

            if n_training_steps > p["learning_starts"]:
                critic_loss, actor_loss, _ = agent.update_online_params(n_training_steps, rb, update_key)
                metrics.add_to_last("critic_losses", critic_loss)
                metrics.add_to_last("actor_losses", actor_loss)

        fps = n_training_steps_epoch / (time.time() - start_time)
        avg_return = metrics.mean_last_epoch("episode_returns")
        avg_length_episode = metrics.mean_last_epoch("episode_lengths")
        avg_critic_loss = metrics.mean_last_epoch("critic_losses")
        avg_actor_loss = metrics.mean_last_epoch("actor_losses")
        ent_coef = agent.ent_coef.apply(agent.ent_coef_params)
        n_episodes = metrics.n_episodes_last_epoch()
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
                "train/ent_coef": ent_coef,
                "train/fps": fps,
                "eval/avg_return": eval_return,
                "eval/avg_length_episode": eval_length,
            }
        )

        if idx_epoch < p["n_epochs"] - 1:
            metrics.append_new_epoch()

        save_data(p, metrics.get("episode_returns"), metrics.get("episode_lengths"), agent.get_model())
