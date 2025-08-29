from slimsac.sample_collection.replay_buffer import ReplayBuffer, TransitionElement


def collect_single_sample(key, env, agent, rb: ReplayBuffer, p, n_training_steps: int):
    agent.update_observation_statistics(env.state)
    if n_training_steps <= p["n_initial_samples"]:
        action = env.random_action()
    else:
        action = agent.sample_action(env.state, agent.actor_params, key)

    obs = env.observation
    reward, absorbing, success = env.step(action)

    clipped_reward = reward if rb._clipping is None else rb._clipping(reward)
    episode_end = absorbing or env.n_steps >= p["horizon"]
    rb.add(
        TransitionElement(
            observation=obs, action=action, reward=clipped_reward, is_terminal=absorbing, episode_end=episode_end
        )
    )
    agent.update_reward_statistics(clipped_reward, episode_end)

    if episode_end:
        env.reset()

    return reward, episode_end, success


def evaluate_policy(env, agent, p):
    env.reset()
    episode_end = False
    total_reward = 0.0
    total_success = 0
    length = 0

    while not episode_end and length < p["horizon"]:
        action = agent.sample_action(env.state, agent.actor_params, None)
        reward, absorbing, success = env.step(action)
        episode_end = absorbing or env.n_steps >= p["horizon"]
        total_reward += reward
        if success:
            total_success += success
        length += 1

    return total_reward, int(total_success > 0), length
