from functools import partial

import jax
import numpy as np
import jax.numpy as jnp
from slimsac.sample_collection.replay_buffer import ReplayBuffer, TransitionElement


def collect_single_sample(key, env, agent, rb: ReplayBuffer, p, n_training_steps: int):
    if n_training_steps <= p["learning_starts"]:
        action = env.random_action()
    else:
        action = agent.sample_action(env.state[None, :, None], agent.actor_params, key)[0]

    obs = env.observation
    reward, absorbing = env.step(action)

    episode_end = absorbing or env.n_steps >= p["horizon"]
    rb.add(
        TransitionElement(
            observation=obs,
            action=action,
            reward=reward if rb._clipping is None else rb._clipping(reward),
            is_terminal=absorbing,
            episode_end=episode_end,
        )
    )

    if rb.add_count > 0:
        sample = rb.latest()
        agent.critic_params = update_rolling_stats(agent.critic_params, "RSObservationNorm", sample.state.squeeze(-1))
        agent.critic_params = update_rolling_stats(agent.critic_params, "RSRewardNorm", sample.current_return)
        agent.actor_params = update_rolling_stats(agent.actor_params, "RSObservationNorm", sample.state.squeeze(-1))

    if episode_end:
        env.reset()

    return reward, episode_end


def evaluate_policy(env, agent, p, n_episodes=1):
    returns = []
    lengths = []

    for _ in range(n_episodes):
        env.reset()
        episode_end = False
        total_reward = 0.0
        length = 0

        while not episode_end and length < p["horizon"]:
            action = agent.sample_action(env.state[None, :, None], agent.actor_params, key=None)[0]
            reward, absorbing = env.step(action)
            episode_end = absorbing or env.n_steps >= p["horizon"]
            total_reward += reward
            length += 1

        returns.append(total_reward)
        lengths.append(length)

    return np.mean(returns), np.mean(lengths)


@partial(jax.jit, static_argnames=("name",))
def update_rolling_stats(params, name, sample):
    x = jnp.expand_dims(sample, 0)

    def _welford_step(mean, var, count, x):
        batch_mean = jnp.mean(x, axis=0)
        batch_var = jnp.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - mean
        tot_count = count + batch_count
        ratio = batch_count / tot_count

        new_mean = mean + delta * ratio
        m_a = var * count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * count * ratio
        new_var = M2 / tot_count

        return new_mean, new_var, tot_count

    def recurse(tree):
        out = {}
        for k, v in tree.items():
            if k.startswith(name):
                mean, var, count = v["mean"], v["var"], v["count"]

                if count.ndim:
                    mean, var, count = jax.vmap(lambda m, vv, c: _welford_step(m, vv, c, x), in_axes=0)(
                        mean, var, count
                    )
                else:
                    mean, var, count = _welford_step(mean, var, count, x)

                out[k] = {**v, "mean": mean, "var": var, "count": count}

                if "current_return_max" in v.keys():
                    out[k]["current_return_max"] = jnp.maximum(out[k]["current_return_max"], jnp.max(jnp.abs(x)))

            elif isinstance(v, dict):
                out[k] = recurse(v)

            else:
                out[k] = v

        return out

    return recurse(params)
