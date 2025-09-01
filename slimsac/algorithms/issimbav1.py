from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.algorithms.architectures.simbav1 import SimbaV1CriticNet, SimbaV1ActorNet, update_mean_var_stats
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


@jax.jit
def compute_spearman_correlation(q1, q2):
    rank_q1 = jnp.argsort(jnp.argsort(q1))
    rank_q2 = jnp.argsort(jnp.argsort(q2))

    rank_q1_c = rank_q1 - rank_q1.mean()
    rank_q2_c = rank_q2 - rank_q2.mean()

    dot_product = jnp.dot(rank_q1_c, rank_q2_c)
    norm_q1_c = jnp.linalg.norm(rank_q1_c)
    norm_q2_c = jnp.linalg.norm(rank_q2_c)

    return dot_product / (norm_q1_c * norm_q2_c + 1e-8)

class iSSimbaV1:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        action_dim,
        learning_rate: float,
        gamma: float,
        update_horizon: int,
        tau: float,
        batch_norm: bool,
        n_bellman_iterations: int,
    ):
        actor_key, critic_key = jax.random.split(key)

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic
        self.critic = SimbaV1CriticNet(batch_norm, n_bellman_iterations + 1)
        self.critic_params = self.critic.init(critic_key, obs, action)
        self.critic_optimizer = optax.adamw(learning_rate, weight_decay=0.01)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
        self.actor = SimbaV1ActorNet(action_dim)
        self.actor_params = self.actor.init(actor_key, obs, jax.random.PRNGKey(0))
        self.actor_optimizer = optax.adamw(learning_rate, weight_decay=0.01)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.log_ent_coef = jnp.log(jnp.asarray(0.01, dtype=jnp.float32))
        self.entropy_optimizer = optax.adamw(learning_rate, weight_decay=0.01)
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim) / 2

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.tau = tau

        self.cumulated_critic_losses = np.zeros(n_bellman_iterations, dtype=np.float32)
        self.cumulated_pearson_correlations = np.zeros(n_bellman_iterations + 1, dtype=np.float32)
        self.cumulated_spearman_correlations = np.zeros(n_bellman_iterations + 1, dtype=np.float32)
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0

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
            self.cumulated_pearson_correlations,
            self.cumulated_spearman_correlations,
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
            self.cumulated_pearson_correlations,
            self.cumulated_spearman_correlations,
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
        cumulated_pearson_correlations,
        cumulated_spearman_correlations,
        batch_samples,
        key,
    ):
        critic_key, actor_key = jax.random.split(key, 2)

        # Update critic
        critic_grads, (critic_losses, batch_stats, pearson_correlation, spearman_correlation) = jax.grad(self.critic_loss_on_batch, has_aux=True)(
            critic_params, actor_params, log_ent_coef, batch_samples, critic_key
        )
        critic_updates, critic_optimizer_state = self.critic_optimizer.update(
            critic_grads, critic_optimizer_state, critic_params
        )
        critic_params = optax.apply_updates(critic_params, critic_updates)

        # Update batch_stats
        if "batch_stats" in batch_stats:
            critic_params["batch_stats"] = batch_stats["batch_stats"]

        # Update actor
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_optimizer_state = self.actor_optimizer.update(
            actor_grads, actor_optimizer_state, actor_params
        )
        actor_params = optax.apply_updates(actor_params, actor_updates)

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
        cumulated_pearson_correlations = (1 - self.tau) * cumulated_pearson_correlations + self.tau * pearson_correlation
        cumulated_spearman_correlations = (1 - self.tau) * cumulated_spearman_correlations + self.tau * spearman_correlation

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
            cumulated_pearson_correlations,
            cumulated_spearman_correlations,
        )

    def critic_loss_on_batch(self, critic_params, actor_params, log_ent_coef, samples, key):
        next_actions, next_log_probs = self.actor.apply(actor_params, samples.next_state, key)
        batch_size = samples.state.shape[0]

        # shape (2 x batch_size, n_bellman_iterations + 1) | (batch_stats)
        all_q_values, batch_stats = partial(self.critic.apply, mutable=["batch_stats"])(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
        )
        pearson_correlation = jax.vmap(lambda q1, q2: jnp.corrcoef(q1, q2)[0, 1], in_axes=(None, 1), out_axes=0)(
            all_q_values[:, 1], all_q_values
        )
        spearman_correlation = jax.vmap(compute_spearman_correlation, in_axes=(None, 1), out_axes=0)(
            all_q_values[:, 1], all_q_values
        )

        # shape (batch_size)
        targets = jax.vmap(self.compute_target, in_axes=(0, 0, None, 0))(
            samples, all_q_values[batch_size:, :-1], jnp.exp(log_ent_coef), next_log_probs
        )
        targets = jax.lax.stop_gradient(targets)
        losses = jnp.square(all_q_values[:batch_size, 1:] - targets).mean(axis=0)

        return losses.sum(), (losses, batch_stats, pearson_correlation, spearman_correlation)

    def compute_target(
        self, samples: ReplayElement, next_q_values: jax.Array, ent_coef: float, next_log_probs: jax.Array
    ):
        return samples.reward.astype(np.float32) + (jnp.int32(1) - samples.is_terminal) * (
            self.gamma**self.update_horizon
        ) * (next_q_values - ent_coef * next_log_probs)

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        actions, log_probs = self.actor.apply(actor_params, samples.state, key)

        # shape (batch_size, n_bellman_iterations + 1)
        q_values = self.critic.apply(critic_params, samples.state, actions, use_running_average=True)

        losses = jnp.exp(log_ent_coef) * log_probs - q_values[:, 1:].mean(axis=1)
        return losses.mean(), -log_probs.mean()

    def entropy_loss(self, log_ent_coef, entropy):
        return jnp.exp(log_ent_coef) * (entropy - self.target_entropy)

    def soft_shift_params(self, params):
        # Shift the last weight matrix with shape (last_feature, 1 + n_bellman_iterations)
        # Reminder: 1 + self.n_bellman_iterations = [\bar{Q_0}, Q_1, ..., Q_K]
        # Here we shifting: \bar{Q_0} <- \tau Q_1 + (1 - \tau) \bar{Q_0}
        kernel = params["params"]["last_layer"]["kernel"]
        params["params"]["last_layer"]["kernel"] = kernel.at[:, 0].set(
            optax.incremental_update(kernel[:, 1], kernel[:, 0], self.tau)
        )

        # Shift the last bias vector with shape (1 + n_bellman_iterations)
        bias = params["params"]["last_layer"]["bias"]
        params["params"]["last_layer"]["bias"] = bias.at[0].set(optax.incremental_update(bias[1], bias[0], self.tau))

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
        pass

    def get_logs(self):
        logs = {
            "train/critic_loss": self.cumulated_critic_losses.mean(),
            "train/actor_loss": self.cumulated_actor_loss,
            "train/entropy_loss": self.cumulated_entropy_loss,
            "train/entropy_coef": np.exp(self.log_ent_coef),
        }
        for idx_network in range(min(len(self.cumulated_critic_losses), 5)):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
        for idx_network in range(len(self.cumulated_pearson_correlations)):
            logs[f"correlations/{idx_network}_p_correlation"] = self.cumulated_pearson_correlations[idx_network]
            logs[f"correlations/{idx_network}_s_correlation"] = self.cumulated_spearman_correlations[idx_network]
        return logs

    def get_model(self):
        return {"critic": self.critic_params, "actor": self.actor_params, "log_ent_coef": self.log_ent_coef}

    def filter_last_layer(self, params):
        params["params"]["last_layer"]["kernel"] = params["params"]["last_layer"]["kernel"][:, 1]
        params["params"]["last_layer"]["bias"] = params["params"]["last_layer"]["bias"][1]
        return params
