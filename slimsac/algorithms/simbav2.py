from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.algorithms.architectures.simbav1 import update_mean_var_stats
from slimsac.algorithms.architectures.simbav2 import SimbaV2CriticNet, SimbaV2ActorNet, update_g_g_max_stats
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class SimbaV2:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        action_dim,
        learning_rate_init: float,
        learning_rate_end: float,
        learning_rate_decay_steps: float,
        gamma: float,
        update_horizon: int,
        tau: float,
        batch_norm: bool,
    ):
        actor_key, critic_key = jax.random.split(key)

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic
        self.critic = SimbaV2CriticNet(batch_norm)
        self.critic_params = self.critic.init(critic_key, obs, action)
        self.critic_params["params"] = weight_normalization(self.critic_params["params"])
        self.critic_target_params = self.critic_params.copy()
        self.critic_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
        self.actor = SimbaV2ActorNet(action_dim)
        self.actor_params = self.actor.init(actor_key, obs, jax.random.PRNGKey(0))
        self.actor_params["params"] = weight_normalization(self.actor_params["params"])
        self.actor_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.log_ent_coef = jnp.log(0.01)
        self.entropy_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim) / 2

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.tau = tau

        self.cumulated_critic_loss = 0
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0

    def update_online_params(self, replay_buffer: ReplayBuffer, key):
        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            self.critic_target_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_loss,
            self.cumulated_actor_loss,
            self.cumulated_entropy_loss,
        ) = self.learn_on_batch(
            self.critic_params,
            self.critic_target_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_loss,
            self.cumulated_actor_loss,
            self.cumulated_entropy_loss,
            batch_samples,
            key,
        )

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
        self,
        critic_params,
        critic_target_params,
        actor_params,
        log_ent_coef,
        critic_optimizer_state,
        actor_optimizer_state,
        entropy_optimizer_state,
        cumulated_critic_loss,
        cumulated_actor_loss,
        cumulated_entropy_loss,
        batch_samples,
        key,
    ):
        critic_key, actor_key = jax.random.split(key, 2)

        # Update critic
        (critic_loss, batch_stats), critic_grads = jax.value_and_grad(self.critic_loss_on_batch, has_aux=True)(
            critic_params, critic_target_params, actor_params, log_ent_coef, batch_samples, critic_key
        )
        critic_updates, critic_optimizer_state = self.critic_optimizer.update(
            critic_grads, critic_optimizer_state, critic_params
        )
        critic_params = optax.apply_updates(critic_params, critic_updates)
        self.critic_params["params"] = weight_normalization(self.critic_params["params"])

        # Update batch_stats
        if "batch_stats" in batch_stats:
            critic_params["batch_stats"] = batch_stats["batch_stats"]
            critic_target_params["batch_stats"] = batch_stats["batch_stats"]

        # Update actor
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_optimizer_state = self.actor_optimizer.update(
            actor_grads, actor_optimizer_state, actor_params
        )
        actor_params = optax.apply_updates(actor_params, actor_updates)
        self.actor_params["params"] = weight_normalization(self.actor_params["params"])

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_optimizer_state = self.entropy_optimizer.update(
            entropy_grads, entropy_optimizer_state, log_ent_coef
        )
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        # Update critic target
        critic_target_params["params"] = optax.incremental_update(
            critic_params["params"], critic_target_params["params"], self.tau
        )

        cumulated_critic_loss = (1 - self.tau) * cumulated_critic_loss + self.tau * critic_loss
        cumulated_actor_loss = (1 - self.tau) * cumulated_actor_loss + self.tau * actor_loss
        cumulated_entropy_loss = (1 - self.tau) * cumulated_entropy_loss + self.tau * entropy_loss

        return (
            critic_params,
            critic_target_params,
            actor_params,
            log_ent_coef,
            critic_optimizer_state,
            actor_optimizer_state,
            entropy_optimizer_state,
            cumulated_critic_loss,
            cumulated_actor_loss,
            cumulated_entropy_loss,
        )

    def critic_loss_on_batch(self, critic_params, critic_target_params, actor_params, log_ent_coef, samples, key):
        next_actions, next_log_probs = self.actor.apply(actor_params, samples.next_state, key)
        batch_size = samples.state.shape[0]

        # shape (2 x batch_size, 1, n_bins) | (batch_stats)
        all_probs_q_values_, batch_stats = partial(self.critic.apply, mutable=["batch_stats"])(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
        )
        all_probs_q_values = all_probs_q_values_.squeeze(axis=1)

        # shape (batch_size, n_bins)
        next_probs_q_values = self.critic.apply(
            critic_target_params, samples.next_state, next_actions, use_running_average=True
        ).squeeze(axis=1)

        # Compute target locations and project them back to the bins location
        # shape (batch_size, n_bins)
        targets_locations_ = jax.vmap(self.compute_target, in_axes=(None, 0, None, None, 0))(
            critic_target_params, samples, self.critic.bins, jnp.exp(log_ent_coef), next_log_probs
        )
        targets_locations = jnp.clip(targets_locations_, self.critic.bins[0], self.critic.bins[-1])

        def projection(bin_location):
            # Distance to bin location. shape (batch_size, n_bins)
            distances_to_bin = np.abs(targets_locations - bin_location) / (self.critic.bins[1] - self.critic.bins[0])
            # Clip the maximum distance to 1 to weight the probabilities. shape (batch_size)
            return jnp.sum((1 - jnp.minimum(distances_to_bin, 1)) * next_probs_q_values, axis=1)

        # shape (batch_size, n_bins)
        targets_probs = jax.vmap(projection, out_axes=1)(self.critic.bins)

        return -jnp.sum(targets_probs * jnp.log(all_probs_q_values[:batch_size]), axis=1).mean(), batch_stats

    def compute_target(
        self, params, samples: ReplayElement, next_q_values: jax.Array, ent_coef: float, next_log_probs: jax.Array
    ):
        normalized_reward = self.critic.apply(params, samples.reward, method=self.critic.normalize_reward)
        return normalized_reward + (1 - samples.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q_values - ent_coef * next_log_probs
        )

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        actions, log_probs = self.actor.apply(actor_params, samples.state, key)

        # shape (batch_size, n_bins)
        q_bins_probs = self.critic.apply(critic_params, samples.state, actions, use_running_average=True).squeeze(
            axis=1
        )
        q_values = q_bins_probs @ self.critic.bins

        losses = jnp.exp(log_ent_coef) * log_probs - q_values
        return losses.mean(), -log_probs.mean()

    def entropy_loss(self, log_ent_coef, entropy):
        return jnp.exp(log_ent_coef) * (entropy - self.target_entropy)

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key):
        # only return the action
        return self.actor.apply(actor_params, state, key)[0]

    def update_observation_statistics(self, state):
        self.critic_params["running_obs_stats"]["RSObservationNorm_0"] = update_mean_var_stats(
            state.squeeze(), self.critic_params["running_obs_stats"]["RSObservationNorm_0"]
        )
        self.critic_target_params["running_obs_stats"] = self.critic_params["running_obs_stats"]
        self.actor_params["running_obs_stats"] = self.critic_params["running_obs_stats"]

    def update_reward_statistics(self, reward, episode_end):
        # Update variance statistics
        self.critic_params["running_reward_stats"]["RSRewardNorm_0"].update(
            update_mean_var_stats(reward, self.critic_params["running_reward_stats"]["RSRewardNorm_0"])
        )
        # Update distounted return statistics
        self.critic_params["running_reward_stats"]["RSRewardNorm_0"].update(
            update_g_g_max_stats(
                reward, episode_end, self.gamma, self.critic_params["running_reward_stats"]["RSRewardNorm_0"]
            )
        )
        self.critic_target_params["running_reward_stats"] = self.critic_params["running_reward_stats"]

    def get_logs(self):
        logs = {
            "train/critic_loss": self.cumulated_critic_loss,
            "train/actor_loss": self.cumulated_actor_loss,
            "train/entropy_loss": self.cumulated_entropy_loss,
            "train/entropy_coef": np.exp(self.log_ent_coef),
        }
        return logs

    def get_model(self):
        return {"critic": self.critic_params, "actor": self.actor_params, "log_ent_coef": self.log_ent_coef}


def weight_normalization(params):
    for layer_name in params.keys():
        if layer_name.startswith(("Dense", "last_year")):
            params[layer_name] = jax.tree.map(
                lambda w: w / jnp.maximum(jnp.linalg.norm(w, axis=0, keepdims=True), 1e-8), params[layer_name]
            )

    return params
