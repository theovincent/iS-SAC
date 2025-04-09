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
    metrics = MetricTracker(["episode_returns", "episode_lengths"])

    current_return = 0
    current_length = 0

    for idx_epoch in tqdm(range(p["n_epochs"])):
        n_training_steps_epoch = 0
        has_reset = False
        start_time = time.time()

        while n_training_steps_epoch < p["n_training_steps_per_epoch"] or not has_reset:
            key, update_key, exploration_key = jax.random.split(key, 3)
            reward, has_reset = collect_single_sample(
                exploration_key, env, agent, rb, p, n_training_steps
            )

            current_return += reward
            current_length += 1

            if has_reset:
                metrics.add_rolling("episode_returns", current_return)
                metrics.add_rolling("episode_lengths", current_length)
                current_return = 0
                current_length = 0

            if n_training_steps > p["learning_starts"]:
                critic_loss, actor_loss, _ = agent.update_online_params(n_training_steps, rb, update_key)
                ent_coef = agent.ent_coef.apply(agent.ent_coef_params)

                # Log step-wise training metrics
                p["wandb"].log({
                    "train/critic_loss": critic_loss,
                    "train/actor_loss": actor_loss,
                    "train/ent_coef": ent_coef,
                    "rollout/ep_rew_mean": metrics.get_rolling_mean("episode_returns"),
                    "rollout/ep_len_mean": metrics.get_rolling_mean("episode_lengths"),
                    "global_step": n_training_steps
                })

            n_training_steps_epoch += 1
            n_training_steps += 1

        fps = n_training_steps_epoch / (time.time() - start_time)
        eval_return, eval_length = evaluate_policy(env, agent, p)

        print(f"\nEpoch {idx_epoch}: Rollout Avg Return {metrics.get_rolling_mean('episode_returns'):.2f} | Eval: Return {eval_return:.2f}, Length {eval_length:.1f} | FPS: {fps:.1f}\n", flush=True)

        p["wandb"].log({
            "epoch": idx_epoch,
            "eval/mean_reward": eval_return,
            "eval/mean_ep_length": eval_length,
            "train/fps": fps,
        })

        save_data(p, metrics.get_all("episode_returns"), metrics.get_all("episode_lengths"), agent.get_model())
