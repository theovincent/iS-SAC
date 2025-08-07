from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import SimbaV2CriticNet, SimbaV2ActorNet
from slimsac.networks.architectures.utils import update_mutable_params, tree_map_until_match, l2normalize_layer, \
    normalize_params
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class DistISSAC:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        action_dim,
        learning_rate: float,
        gamma: float,
        bc_alpha: float,
        update_horizon: int,
        data_to_update: int,
        tau: float,
        features_pi: list,
        features_qf: list,
        layer_norm: bool,
        batch_norm_mode: str,
        simba_num_blocks: int,
        n_bellman_iterations: int,
        all_target_update: bool,
        loss_weights: Optional[list[float]],
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.simba_num_blocks = simba_num_blocks
        self.n_bellman_iterations = n_bellman_iterations
        self.all_target_update = all_target_update
        if loss_weights is None or len(loss_weights) != n_bellman_iterations:
            self.loss_weights = jnp.ones(n_bellman_iterations)
        else:
            self.loss_weights = jnp.array(loss_weights)
        self.normalized_loss_weights = self.loss_weights / self.loss_weights.sum()

        obs = jnp.zeros((1, observation_dim, 1), dtype=jnp.float32)
        actions = jnp.zeros((1, action_dim), dtype=jnp.float32)
        rewards = jnp.zeros((1,), dtype=jnp.float32)
        n_heads = self.n_bellman_iterations + 1

        # Critic (2 Q networks)
        if simba_num_blocks > 0:
            self.actor = SimbaV2ActorNet(action_dim)
            self.critic = SimbaV2CriticNet(
                features_qf[0], simba_num_blocks, n_heads, layer_norm, batch_norm_mode, observation_dim
            )
            self.last_layer_path = [["params", "HyperDense_6"], ["params", "value_bias"]]
        else:
            raise NotImplementedError

        self.critic_params = jax.vmap(self.critic.init, in_axes=(0, None, None, None, None))(
            jax.random.split(critic_key, 2), obs, actions, False, rewards
        )
        self.critic_params = normalize_params(self.critic_params)
        self.critic_optimizer = optax.adam(learning_rate)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
        self.actor_params = self.actor.init(actor_key, obs)
        self.actor_params = normalize_params(self.actor_params)
        self.actor_optimizer = optax.adam(learning_rate)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.log_ent_coef = jnp.array(np.log(1.0))
        self.entropy_optimizer = optax.adam(learning_rate)
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.log_ent_coef)
        self.target_entropy = -np.float32(action_dim)

        self.gamma = gamma
        self.bc_alpha = bc_alpha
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

        # Update critic
        critic_grads, (critic_losses, batch_stats) = jax.grad(self.critic_loss_on_batch, has_aux=True)(
            critic_params, actor_params, log_ent_coef, batch_samples, critic_key
        )
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        critic_params = normalize_params(critic_params)

        # Update actor
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)
        actor_params = normalize_params(actor_params)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        critic_params = self.soft_shift_params(critic_params)

        # Update batch_stats
        critic_params = update_mutable_params(critic_params, batch_stats)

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
        actor_entropy = jnp.exp(log_ent_coef) * next_log_probs

        # shape (2 x batch_size, 2, n_bellman_iterations + 1)
        (all_q_values, all_log_probs, rewards), batch_stats = jax.vmap(
            partial(self.critic.apply, mutable=["batch_stats"]), in_axes=(0, None, None, None, None), out_axes=(1, 0)
        )(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
            False,
            samples.reward,
        )

        # shape (2, batch_size, 2, n_bellman_iterations + 1)
        next_q_values = all_q_values[batch_size:, ..., :-1]
        log_probs = all_log_probs[:batch_size, ..., 1:]
        next_log_probs = all_log_probs[batch_size:, ..., :-1]

        targets_ = jax.vmap(self.compute_target, in_axes=(None, -1, -1, None, None), out_axes=-1)(
            samples, next_q_values, next_log_probs, actor_entropy, rewards[:, 0]
        )
        # shape (batch_size, 2, 1)
        targets = jnp.repeat(targets_[:, None, ...], repeats=2, axis=1)

        categorical_losses = -jnp.sum(targets * log_probs, axis=-2)
        categorical_losses = categorical_losses.mean(axis=(0, 1))
        return jnp.dot(categorical_losses, self.loss_weights), (categorical_losses, batch_stats)

    def compute_target(self, samples: ReplayElement, next_q_values, next_log_probs, actor_entropy, rewards):
        min_indices = next_q_values.argmin(axis=1)
        next_log_probs = next_log_probs[jnp.arange(min_indices.shape[0]), min_indices]
        min_v = -self.critic.normalized_g_max
        max_v = self.critic.normalized_g_max
        reward = rewards.reshape(-1, 1)
        done = samples.is_terminal.reshape(-1, 1)
        actor_entropy = actor_entropy.reshape(-1, 1)
        num_bins = self.critic.num_bins

        bin_values = jnp.linspace(start=min_v, stop=max_v, num=num_bins).reshape(1, -1)
        target_bin_values = reward + (self.gamma**self.update_horizon) * (bin_values - actor_entropy) * (1.0 - done)
        target_bin_values = jnp.clip(target_bin_values, min_v, max_v)  # (B, num_bins)

        # update indices
        b = (target_bin_values - min_v) / ((max_v - min_v) / (num_bins - 1))
        l = jnp.floor(b)
        l_mask = jax.nn.one_hot(l.reshape(-1), num_bins).reshape((-1, num_bins, num_bins))
        u = jnp.ceil(b)
        u_mask = jax.nn.one_hot(u.reshape(-1), num_bins).reshape((-1, num_bins, num_bins))

        # target label
        _target_probs = jnp.exp(next_log_probs)
        m_l = (_target_probs * (u + (l == u).astype(jnp.float32) - b)).reshape(-1, num_bins, 1)
        m_u = (_target_probs * (b - l)).reshape((-1, num_bins, 1))
        target_logs_probs = jax.lax.stop_gradient(jnp.sum(m_l * l_mask + m_u * u_mask, axis=1))

        return target_logs_probs

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, actor_key):
        actions, log_probs = self.actor.apply(actor_params, samples.state, noise_key=actor_key)

        # shape (batch_size, 2, n_bellman_iterations + 1)
        q_values, _, _ = jax.vmap(self.critic.apply, in_axes=(0, None, None, None), out_axes=1)(
            critic_params, samples.state, actions, True
        )

        q_values = jnp.min(q_values, axis=1)
        q_values = q_values[:, 1:]  # remove target network
        q_values = jnp.sum(q_values * self.normalized_loss_weights, axis=-1)
        losses = jnp.exp(log_ent_coef) * log_probs - q_values
        if self.bc_alpha > 0:
            losses = self.add_bc_alpha_loss(losses, q_values, actions, samples)
        return losses.mean(), -log_probs.mean()

    def add_bc_alpha_loss(self, losses, q_values, actions, samples):
        q_values_abs = jax.lax.stop_gradient(jnp.abs(q_values).mean())
        bc_loss = ((actions - samples.action) ** 2).mean()
        return losses + self.bc_alpha * q_values_abs * bc_loss

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    @partial(jax.jit, static_argnames="self")
    def soft_shift_params(self, params):
        n = self.n_bellman_iterations + 1

        def update(a):
            *rest, size = a.shape
            blocks = a.reshape(*rest, n, size // n)

            if not self.all_target_update:
                mixed_blocks = blocks.at[..., 0:1, :].set(
                    (1 - self.tau) * blocks[..., :1, :] + self.tau * blocks[..., 1:2, :]
                )
            else:
                tau = (self.tau * self.loss_weights)[None, :, None]
                mixed = (1 - tau) * blocks[..., : n - 1, :] + tau * blocks[..., 1:, :]
                last = blocks[..., -1:, :]
                mixed_blocks = jnp.concatenate([mixed, last], axis=-2)

            return mixed_blocks.reshape(*rest, size)

        def walk(d, keys):
            if not keys:
                return jax.tree_map(update, d)
            k, *rest = keys
            return {**d, k: walk(d[k], rest)}

        out = params
        for path in self.last_layer_path:
            out = walk(out, path)
        return out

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
