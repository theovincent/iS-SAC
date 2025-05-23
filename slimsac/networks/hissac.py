from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import update_running_stats, SimbaCriticNet
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class hiSSAC:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        action_dim,
        learning_rate: float,
        gamma: float,
        update_horizon: int,
        data_to_update: int,
        tau: float,
        features_pi: list,
        features_qf: list,
        layer_norm: bool,
        batch_norm_mode: str,
        simba_num_blocks: int,
        n_bellman_iterations: int,
        target_update_frequency: int,
        target_sync_frequency: int,
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.n_bellman_iterations = n_bellman_iterations
        self.target_update_frequency = target_update_frequency
        self.target_sync_frequency = target_sync_frequency
        self.simba_num_blocks = simba_num_blocks

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        if self.simba_num_blocks > 0:
            self.critic = SimbaCriticNet(
                features_qf[0], self.simba_num_blocks, 4 * self.n_bellman_iterations, layer_norm, batch_norm_mode
            )
        else:
            self.critic = CriticNet(features_qf, 4 * self.n_bellman_iterations, layer_norm, batch_norm_mode)
        self.critic_params = self.critic.init(critic_key, obs, action)
        self.critic_optimizer = optax.adam(learning_rate)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)
        self.last_idx_mlp_critic = sum(1 for k in self.critic_params["params"] if k.startswith("Dense_")) - 1

        # Actor
        self.actor = ActorNet(features_pi, action_dim)
        self.actor_params = self.actor.init(actor_key, obs)
        self.actor_optimizer = optax.adam(learning_rate)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.log_ent_coef = jnp.array(np.log(1.0))
        self.entropy_optimizer = optax.adam(learning_rate)
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim)

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.data_to_update = data_to_update
        self.tau = tau

        self.cumulated_critic_losses = np.zeros(self.n_bellman_iterations)
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.data_to_update == 0:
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
                update_key,
            )

        if step % self.target_update_frequency == 0:
            self.critic_params = self.shift_params(self.critic_params)
        if step % self.target_sync_frequency == 0:
            self.critic_params = self.sync_target_params(self.critic_params)

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
        self,
        critic_params,
        actor_params,
        log_ent_coef,
        critic_opt_state,
        actor_opt_state,
        entropy_opt_state,
        cumulated_critic_losses,
        cumulated_actor_loss,
        cumulated_entropy_loss,
        batch_samples,
        update_key,
    ):
        critic_key, actor_key = jax.random.split(update_key)

        if self.simba_num_blocks > 0:
            # Update RSNorm
            critic_params = update_running_stats(critic_params, batch_samples.state)
        # Update critic
        critic_grads, (critic_losses, batch_stats) = jax.grad(self.critic_loss_on_batch, has_aux=True)(
            critic_params, actor_params, log_ent_coef, batch_samples, critic_key
        )
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)

        # Update actor
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        if self.critic.batch_norm_mode in ["bn", "brn"]:
            critic_params["batch_stats"] = batch_stats["batch_stats"]

        cumulated_critic_losses = (1 - self.tau) * cumulated_critic_losses + self.tau * critic_losses
        cumulated_actor_loss = (1 - self.tau) * cumulated_actor_loss + self.tau * actor_loss
        cumulated_entropy_loss = (1 - self.tau) * cumulated_entropy_loss + self.tau * entropy_loss

        return (
            critic_params,
            actor_params,
            log_ent_coef,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            cumulated_critic_losses,
            cumulated_actor_loss,
            cumulated_entropy_loss,
        )

    def entropy_loss(self, log_ent_coef, entropy):
        return jnp.exp(log_ent_coef) * (entropy - self.target_entropy)

    def critic_loss_on_batch(self, critic_params, actor_params, log_ent_coef, samples, key):
        batch_size = samples.state.shape[0]
        next_actions, next_log_probs = self.actor.apply(actor_params, samples.next_state, noise_key=key)

        # shape (2 x batch_size, 2, 2 x n_bellman_iterations)
        all_q_values, batch_stats = self.critic.apply(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
            mutable=["batch_stats"],
        )
        all_q_values_double = all_q_values.reshape((-1, 2, 2 * self.n_bellman_iterations))

        # shape (batch_size, 2, n_bellman_iterations)
        q_values = all_q_values_double[:batch_size, :, self.n_bellman_iterations :]
        # shape (batch_size, n_bellman_iterations)
        next_q_values = jnp.min(all_q_values_double[batch_size:, :, : self.n_bellman_iterations], axis=1)
        targets = jax.vmap(self.compute_target, in_axes=(0, 0, None, 0))(
            samples, next_q_values, jnp.exp(log_ent_coef), next_log_probs
        )
        # shape (batch_size, 2, n_bellman_iterations)
        targets_reshape = jnp.repeat(targets[:, jnp.newaxis], 2, axis=1)
        stop_gradient_targets = jax.lax.stop_gradient(targets_reshape)

        # shape (n_bellman_iterations)
        td_losses = jnp.square(q_values - stop_gradient_targets).mean(axis=(0, 1))
        return td_losses.sum(), (td_losses, batch_stats)

    def compute_target(self, sample: ReplayElement, next_q_value: jax.Array, entropy_coef, next_log_prob):
        # shape of next_q_values (n_bellman_iterations)
        return sample.reward + (1 - sample.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q_value - entropy_coef * next_log_prob
        )

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        policy_key, idx_network_key = jax.random.split(key)
        actions, log_probs = self.actor.apply(actor_params, samples.state, noise_key=policy_key)

        # shape (batch_size, 2, 2 * n_bellman_iterations)
        q_values_double = self.critic.apply(critic_params, samples.state, actions, use_running_average=True).reshape(
            (-1, 2, 2 * self.n_bellman_iterations)
        )
        idx_network = jax.random.randint(idx_network_key, (), self.n_bellman_iterations, 2 * self.n_bellman_iterations)
        # shape (batch_size)
        q_values = jnp.min(q_values_double[:, :, idx_network], axis=1)

        losses = jnp.exp(log_ent_coef) * log_probs - q_values
        return losses.mean(), -log_probs.mean()

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    @partial(jax.jit, static_argnames="self")
    def shift_params(self, params):
        # Shift the last weight matrix with shape (last_feature, 4 x n_bellman_iterations)
        # Reminder: 2 * self.n_bellman_iterations = [\bar{Q_0}, ..., \bar{Q_K-1}, Q_1, ..., Q_K]
        # Here we shifting: \bar{Q_i} <- Q_i+1

        for offset in [0, 2 * self.n_bellman_iterations]:
            kernel = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"]
            params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"] = kernel.at[
                :, offset : offset + self.n_bellman_iterations
            ].set(kernel[:, offset + self.n_bellman_iterations : offset + 2 * self.n_bellman_iterations])

            # Shift the last bias vector with shape (4 x n_bellman_iterations)
            bias = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"]
            params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"] = bias.at[
                offset : offset + self.n_bellman_iterations
            ].set(bias[offset + self.n_bellman_iterations : offset + 2 * self.n_bellman_iterations])

        return params

    @partial(jax.jit, static_argnames="self")
    def sync_target_params(self, params):
        # Synchronize the last weight matrix with shape (last_feature, 2 x n_bellman_iterations x n_actions)
        # Reminder: 2 * self.n_bellman_iterations = [\bar{Q_0}, ..., \bar{Q_K-1}, Q_1, ..., Q_K]
        # Here we synchronize: \bar{Q_i} <- Q_i
        for offset in [0, 2 * self.n_bellman_iterations]:
            kernel = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"]
            params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"] = kernel.at[
                :, offset + 1 : offset + self.n_bellman_iterations
            ].set(kernel[:, offset + self.n_bellman_iterations : offset + 2 * self.n_bellman_iterations - 1])

            # Synchronize the last bias vector with shape (2 x n_bellman_iterations x n_actions)
            bias = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"]
            params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"] = bias.at[
                offset + 1 : offset + self.n_bellman_iterations
            ].set(bias[offset + self.n_bellman_iterations : offset + 2 * self.n_bellman_iterations - 1])

        return params

    def get_logs(self):
        logs = {
            "train/critic_loss": self.cumulated_critic_losses.mean(),
            "train/actor_loss": self.cumulated_actor_loss,
            "train/entropy_loss": self.cumulated_entropy_loss,
            "train/entropy_coef": np.exp(self.log_ent_coef),
        }
        for idx_network in range(min(self.n_bellman_iterations, 5)):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
        return logs

    def get_model(self):
        return {"critic": self.critic_params, "actor": self.actor_params, "log_ent_coef": self.log_ent_coef}
