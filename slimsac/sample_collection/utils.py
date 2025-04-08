import jax
import jax.numpy as jnp
from functools import partial

import numpy as np

from slimsac.sample_collection.replay_buffer import ReplayBuffer, TransitionElement


@partial(jax.jit, static_argnames="actor_apply")
def select_action(actor_apply, actor_params, state, key=None):
    action, _ = actor_apply(actor_params, state, noise_key=key)
    return action


def collect_single_sample(key, env, agent, rb: ReplayBuffer, p, n_training_steps: int):
    if n_training_steps < p["learning_starts"] and False:
        action = agent.action_space.sample()
    else:
        state = env.state[..., None]
        action = np.array(select_action(agent.actor.apply, agent.actor_params, state, key))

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

    if episode_end:
        env.reset()

    return reward, episode_end
