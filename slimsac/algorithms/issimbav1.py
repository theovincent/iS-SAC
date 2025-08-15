from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.algorithms.architectures.simbav1 import SimbaV1CriticNet, SimbaV1ActorNet
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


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
        self.last_idx_mlp = 5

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
        self.log_ent_coef = jnp.log(0.01)
        self.entropy_optimizer = optax.adamw(learning_rate, weight_decay=0.01)
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim) / 2

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.tau = tau

        self.cumulated_critic_losses = np.zeros(n_bellman_iterations)
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0

    def update_online_params(self, replay_buffer: ReplayBuffer, key):
        # replay ratio = 2
        for _ in range(2):
            batch_samples = replay_buffer.sample()

            (
                self.critic_params,
                self.actor_params,
                self.log_ent_coef,
                self.critic_optimizer_state,
                self.actor_optimizer_state,
                self.entropy_optimizer_state,
                self.cumulated_critic_losses,
                self.cumulated_actor_loss,
                self.cumulated_entropy_loss,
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
                batch_samples,
                key,
            )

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
        batch_samples,
        key,
    ):
        critic_key, actor_key = jax.random.split(key, 2)

        # Update critic
        critic_grads, (critic_losses, batch_stats) = jax.grad(self.critic_loss_on_batch, has_aux=True)(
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
        entropy_updates, entropy_optimizer_state = self.entropy_optimizer.update(entropy_grads, entropy_optimizer_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates, log_ent_coef)

        # Update critic target head
        critic_params = self.soft_shift_params(critic_params)

        cumulated_critic_losses = (1 - self.tau) * cumulated_critic_losses + self.tau * critic_losses
        cumulated_actor_loss = (1 - self.tau) * cumulated_actor_loss + self.tau * actor_loss
        cumulated_entropy_loss = (1 - self.tau) * cumulated_entropy_loss + self.tau * entropy_loss

        return (
            critic_params,
            actor_params,
            log_ent_coef,
            critic_optimizer_state,
            actor_optimizer_state,
            entropy_optimizer_state,
            cumulated_critic_losses,
            cumulated_actor_loss,
            cumulated_entropy_loss,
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

        # shape (batch_size)
        targets = jax.vmap(self.compute_target, in_axes=(0, 0, None, 0))(
            samples, all_q_values[batch_size:, :-1], jnp.exp(log_ent_coef), next_log_probs
        )
        losses = jnp.square(all_q_values[:batch_size, 1:] - targets).mean(axis=(0, 1))

        return losses.sum(), (losses, batch_stats)

    def compute_target(
        self, samples: ReplayElement, next_q_values: jax.Array, ent_coef: float, next_log_probs: jax.Array
    ):
        return samples.reward + (1 - samples.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q_values - ent_coef * next_log_probs
        )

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
        kernel = params["params"][f"Dense_{self.last_idx_mlp}"]["kernel"]
        params["params"][f"Dense_{self.last_idx_mlp}"]["kernel"] = kernel.at[:, 0].set(
            optax.incremental_update(kernel[:, 1], kernel[:, 0], self.tau)
        )

        # Shift the last bias vector with shape (1 + n_bellman_iterations)
        bias = params["params"][f"Dense_{self.last_idx_mlp}"]["bias"]
        params["params"][f"Dense_{self.last_idx_mlp}"]["bias"] = bias.at[0].set(
            optax.incremental_update(bias[1], bias[0], self.tau)
        )

        return params

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key):
        # only return the action
        return self.actor.apply(actor_params, state, key)[0]

    def update_running_statistics(self, state):
        mean = self.critic_params["running_stats"]["RSObservationNorm_0"]["mean"]
        var = self.critic_params["running_stats"]["RSObservationNorm_0"]["var"]
        count = self.critic_params["running_stats"]["RSObservationNorm_0"]["count"]
        delta_mean = state.squeeze() - mean
        delta_var = jnp.square(delta_mean) - var

        # \mu_t = \mu_{t-1} + 1 / t * (o_t - \mu_{t-1}) -> \mu_t = 1 / t \sum_{i=0}^t o_i
        self.critic_params["running_stats"]["RSObservationNorm_0"]["mean"] = mean + 1 / count * delta_mean
        # \sigma_t = \sigma_{t-1} + 1 / t * [(o_t - \mu_{t-1})^2 - \sigma_{t-1}] -> \sigma_t = 1 / t \sum_{i=0}^t (o_i - \mu_{i-1})^2
        self.critic_params["running_stats"]["RSObservationNorm_0"]["var"] = var + 1 / count * delta_var
        self.critic_params["running_stats"]["RSObservationNorm_0"]["count"] = count + 1

        self.actor_params["running_stats"] = self.critic_params["running_stats"]

    def get_logs(self):
        logs = {
            "train/critic_loss": self.cumulated_critic_losses.mean(),
            "train/actor_loss": self.cumulated_actor_loss,
            "train/entropy_loss": self.cumulated_entropy_loss,
            "train/entropy_coef": np.exp(self.log_ent_coef),
        }
        for idx_network in range(min(len(self.cumulated_critic_losses), 5)):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
        return logs

    def get_model(self):
        return {"critic": self.critic_params, "actor": self.actor_params, "log_ent_coef": self.log_ent_coef}
