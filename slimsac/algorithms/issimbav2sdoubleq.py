from functools import partial
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.algorithms.architectures.simbav1 import update_mean_var_stats
from slimsac.algorithms.architectures.simbav2 import (
    SimbaV2CriticNet,
    SimbaV2ActorNet,
    update_g_g_max_stats,
    normalize_matrix,
)
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class iSSimbaV2sDoubleQ:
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
        n_bellman_iterations: int,
        loss_discount: float,
    ):
        actor_key, critic_key = jax.random.split(key)

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic
        self.critic = SimbaV2CriticNet(batch_norm, (n_bellman_iterations + 1) * 2)
        self.reshape_critic = lambda x: x.reshape(x.shape[0], 2, n_bellman_iterations + 1, x.shape[2]).transpose(
            (1, 0, 2, 3)
        )
        self.critic_params = self.critic.init(critic_key, obs, action)
        self.critic_params["params"] = self.weight_normalization(self.critic_params["params"])
        self.critic_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
        self.actor = SimbaV2ActorNet(action_dim)
        self.actor_params = self.actor.init(actor_key, obs, jax.random.PRNGKey(0))
        self.actor_params["params"] = self.weight_normalization(self.actor_params["params"])
        self.actor_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.log_ent_coef = jnp.log(jnp.asarray(0.01, dtype=jnp.float32))
        self.entropy_optimizer = optax.adam(
            optax.linear_schedule(learning_rate_init, learning_rate_end, learning_rate_decay_steps)
        )
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim) / 2

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.tau = tau

        self.cumulated_critic_losses = np.zeros(n_bellman_iterations, dtype=np.float32)
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0
        self.cumulated_target_churns = np.zeros(n_bellman_iterations, dtype=np.float32)

        self.loss_discounts = jnp.power(loss_discount, jnp.arange(n_bellman_iterations)).astype(jnp.float32)
        self.normalized_loss_discounts = self.loss_discounts / self.loss_discounts.sum()

    def update_online_params(self, replay_buffer: ReplayBuffer, key):
        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            critic_grads,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_actor_loss,
            self.cumulated_entropy_loss,
            self.cumulated_target_churns,
        ) = self.learn_on_batch(
            self.critic_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_actor_loss,
            self.cumulated_entropy_loss,
            self.cumulated_target_churns,
            batch_samples,
            key,
        )

        return critic_grads

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
        self,
        critic_params,
        actor_params,
        log_ent_coef,
        critic_optimizer_state,
        actor_optimizer_state,
        entropy_optimizer_state,
        cumulated_critic_losses,
        cumulated_actor_loss,
        cumulated_entropy_loss,
        cumulated_target_churns,
        batch_samples,
        key,
    ):
        critic_key, actor_key = jax.random.split(key, 2)

        # Update critic
        critic_grads, (critic_losses, batch_stats, targets_pre_update, next_actions, next_log_probs) = jax.grad(
            self.critic_loss_on_batch, has_aux=True
        )(critic_params, actor_params, log_ent_coef, batch_samples, critic_key)
        critic_updates, critic_optimizer_state = self.critic_optimizer.update(critic_grads, critic_optimizer_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        critic_params["params"] = self.weight_normalization(critic_params["params"])

        next_logits_q_values_double_post_update_, _ = partial(self.critic.apply, mutable=["batch_stats"])(
            critic_params, batch_samples.next_state, next_actions
        )
        next_logits_q_values_double_post_update = self.reshape_critic(next_logits_q_values_double_post_update_)
        next_probs_q_values_double_post_update = nn.softmax(next_logits_q_values_double_post_update, axis=-1)

        targets_probs_post_update = self.compute_target_probs(
            critic_params,
            batch_samples,
            next_probs_q_values_double_post_update[:, :, :-1],
            jnp.exp(log_ent_coef),
            next_log_probs,
        )
        targets_post_update = targets_probs_post_update @ self.critic.bins
        target_churns = jnp.abs(targets_pre_update - targets_post_update).mean(axis=0)

        # Update batch_stats
        if "batch_stats" in batch_stats:
            critic_params["batch_stats"] = batch_stats["batch_stats"]

        # Update actor
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_optimizer_state = self.actor_optimizer.update(actor_grads, actor_optimizer_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)
        actor_params["params"] = self.weight_normalization(actor_params["params"])

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_optimizer_state = self.entropy_optimizer.update(
            entropy_grads, entropy_optimizer_state, log_ent_coef
        )
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        # Update critic target head
        critic_params = self.soft_shift_params(critic_params)

        cumulated_critic_losses = (1 - self.tau) * cumulated_critic_losses + self.tau * critic_losses
        cumulated_actor_loss = (1 - self.tau) * cumulated_actor_loss + self.tau * actor_loss
        cumulated_entropy_loss = (1 - self.tau) * cumulated_entropy_loss + self.tau * entropy_loss
        cumulated_target_churns = (1 - self.tau) * cumulated_target_churns + self.tau * target_churns

        return (
            critic_params,
            critic_grads,
            actor_params,
            log_ent_coef,
            critic_optimizer_state,
            actor_optimizer_state,
            entropy_optimizer_state,
            cumulated_critic_losses,
            cumulated_actor_loss,
            cumulated_entropy_loss,
            cumulated_target_churns,
        )

    def critic_loss_on_batch(self, critic_params, actor_params, log_ent_coef, samples, key):
        next_actions, next_log_probs = self.actor.apply(actor_params, samples.next_state, key)
        batch_size = samples.state.shape[0]

        # shape (2, 2 x batch_size, n_bellman_iterations, n_bins) | (2, batch_stats)
        all_logits_q_values_double_, batch_stats = partial(self.critic.apply, mutable=["batch_stats"])(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
        )

        all_logits_q_values_double = self.reshape_critic(all_logits_q_values_double_)
        next_probs_q_values_double = nn.softmax(all_logits_q_values_double[:, batch_size:, :-1], axis=-1)
        log_probs_q_values_double = nn.log_softmax(all_logits_q_values_double[:, :batch_size, 1:], axis=-1)

        targets_probs = self.compute_target_probs(
            critic_params, samples, next_probs_q_values_double, jnp.exp(log_ent_coef), next_log_probs
        )
        targets_probs_double = jnp.stack([targets_probs, targets_probs], axis=0)
        losses = -jnp.sum(targets_probs_double * log_probs_q_values_double, axis=3).mean(axis=(0, 1))

        return jnp.dot(losses, self.loss_discounts), (
            losses,
            batch_stats,
            targets_probs @ self.critic.bins,
            next_actions,
            next_log_probs,
        )

    def compute_target_probs(
        self, params, samples: ReplayElement, next_probs_q_values_double, ent_coef: float, next_log_probs: jax.Array
    ):
        next_q_values_double = next_probs_q_values_double @ self.critic.bins
        min_indices = next_q_values_double.argmin(axis=0)
        batch_indices = jnp.arange(next_probs_q_values_double.shape[1])[:, None]
        bellman_indices = jnp.arange(next_probs_q_values_double.shape[2])[None, :]
        next_probs_q_values = next_probs_q_values_double[min_indices, batch_indices, bellman_indices]

        # Compute target locations and project them back to the bins location
        # shape (batch_size, n_bins)
        targets_locations_ = jax.vmap(self.compute_target, in_axes=(None, 0, None, None, 0))(
            params, samples, self.critic.bins, ent_coef, next_log_probs
        )
        targets_locations = jnp.clip(targets_locations_, self.critic.bins[0], self.critic.bins[-1])

        def projection(bin_location):
            # Distance to bin location. shape (batch_size, n_bins)
            distances_to_bin = jnp.abs(targets_locations - bin_location) / (self.critic.bins[1] - self.critic.bins[0])
            # (batch_size, n_bellman_iterations, n_bins)
            repeated_distances_to_bin = jnp.repeat(
                distances_to_bin[:, jnp.newaxis], self.critic.n_heads // 2 - 1, axis=1
            )
            # Clip the maximum distance to 1 to weight the probabilities. shape (batch_size, n_bellman_iterations)
            return jnp.sum((1 - jnp.minimum(repeated_distances_to_bin, 1)) * next_probs_q_values, axis=2)

        # shape (batch_size, n_bellman_iterations, n_bins)
        targets_probs = jax.lax.stop_gradient(jax.vmap(projection, out_axes=2)(self.critic.bins))

        return targets_probs

    def compute_target(
        self, params, samples: ReplayElement, next_q_values: jax.Array, ent_coef: float, next_log_probs: jax.Array
    ):
        normalized_reward = self.critic.apply(params, samples.reward, method=self.critic.normalize_reward)
        return normalized_reward + (jnp.int32(1) - samples.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q_values - ent_coef * next_log_probs
        )

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        actions, log_probs = self.actor.apply(actor_params, samples.state, key)

        # shape (2, batch_size, n_bellman_iterations, n_bins)
        q_bins_logits_double_ = self.critic.apply(critic_params, samples.state, actions, use_running_average=True)
        q_bins_logits_double = self.reshape_critic(q_bins_logits_double_)
        q_bins_probs_double = nn.softmax(q_bins_logits_double, axis=-1)
        q_values_double = q_bins_probs_double[:, :, 1:] @ self.critic.bins

        losses = jnp.exp(log_ent_coef) * log_probs - jnp.min(
            jnp.dot(q_values_double, self.normalized_loss_discounts), axis=0
        )
        return losses.mean(), -log_probs.mean()

    def entropy_loss(self, log_ent_coef, entropy):
        return jnp.exp(log_ent_coef) * (entropy - self.target_entropy)

    def soft_shift_params(self, params):
        # Shift the last weight matrix with shape (last_feature, (1 + n_bellman_iterations) x n_bins)
        # Reminder: 1 + self.n_bellman_iterations = [\bar{Q_0}, Q_1, ..., Q_K]
        # Here we shifting: \bar{Q_0} <- \tau Q_1 + (1 - \tau) \bar{Q_0}
        half_heads = self.critic.n_heads // 2
        n_bins = self.critic.n_bins

        kernel = params["params"]["last_layer"]["kernel"]
        kernel = kernel.at[:, : (half_heads - 1) * n_bins].set(
            optax.incremental_update(
                kernel[:, n_bins : half_heads * n_bins], kernel[:, : (half_heads - 1) * n_bins], self.tau
            )
        )
        kernel = kernel.at[:, half_heads * n_bins : (self.critic.n_heads - 1) * n_bins].set(
            optax.incremental_update(
                kernel[:, (half_heads + 1) * n_bins : self.critic.n_heads * n_bins],
                kernel[:, half_heads * n_bins : (self.critic.n_heads - 1) * n_bins],
                self.tau,
            )
        )
        params["params"]["last_layer"]["kernel"] = kernel

        # Shift the last bias vector with shape (1 + n_bellman_iterations x n_bins)
        bias = params["params"]["last_layer"]["bias"]
        bias = bias.at[: (half_heads - 1) * n_bins].set(
            optax.incremental_update(bias[n_bins : half_heads * n_bins], bias[: (half_heads - 1) * n_bins], self.tau)
        )
        bias = bias.at[half_heads * n_bins : (self.critic.n_heads - 1) * n_bins].set(
            optax.incremental_update(
                bias[(half_heads + 1) * n_bins : self.critic.n_heads * n_bins],
                bias[half_heads * n_bins : (self.critic.n_heads - 1) * n_bins],
                self.tau,
            )
        )
        params["params"]["last_layer"]["bias"] = bias

        return params

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key):
        # only return the action
        return self.actor.apply(actor_params, state, key)[0]

    def update_observation_statistics(self, state):
        self.critic_params["running_obs_stats"]["RSObservationNorm_0"] = update_mean_var_stats(
            state.squeeze(), self.critic_params["running_obs_stats"]["RSObservationNorm_0"]
        )
        self.actor_params["running_obs_stats"] = self.critic_params["running_obs_stats"]

    def update_reward_statistics(self, reward, episode_end):
        # Update distounted return statistics
        self.critic_params["running_reward_stats"].update(
            update_g_g_max_stats(reward, episode_end, self.gamma, self.critic_params["running_reward_stats"])
        )
        # Update variance statistics
        self.critic_params["running_reward_stats"].update(
            update_mean_var_stats(
                self.critic_params["running_reward_stats"]["G"], self.critic_params["running_reward_stats"]
            ),
        )

    def get_logs(self):
        logs = {
            "train/critic_loss": self.cumulated_critic_losses.mean(),
            "train/actor_loss": self.cumulated_actor_loss,
            "train/entropy_loss": self.cumulated_entropy_loss,
            "train/entropy_coef": np.exp(self.log_ent_coef),
        }
        for idx_network in range(min(len(self.cumulated_critic_losses), 5)):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
            logs[f"networks/{idx_network}_target_churns"] = self.cumulated_target_churns[idx_network]
        return logs

    def get_model(self):
        return {"critic": self.critic_params, "actor": self.actor_params, "log_ent_coef": self.log_ent_coef}

    def weight_normalization(self, params):
        for layer_name in params.keys():
            if layer_name.startswith(("Dense")):
                # Do not normalize bias
                params[layer_name] = jax.tree.map(normalize_matrix, params[layer_name])
            if layer_name.startswith(("last_layer")):
                # Normalize heads independently
                params[layer_name] = jax.tree.map(
                    lambda w: (
                        jax.vmap(normalize_matrix, in_axes=1, out_axes=1)(
                            w.reshape((-1, self.critic.n_heads, self.critic.n_bins))
                        ).reshape((-1, self.critic.n_heads * self.critic.n_bins))
                        if w.ndim == 2
                        else w
                    ),
                    params[layer_name],
                )

        return params

    def filter_last_layer(self, params):
        params["params"]["last_layer"]["kernel"] = params["params"]["last_layer"]["kernel"][
            :, self.critic.n_bins : 2 * self.critic.n_bins
        ]
        params["params"]["last_layer"]["bias"] = params["params"]["last_layer"]["bias"][
            self.critic.n_bins : 2 * self.critic.n_bins
        ]
        return params
