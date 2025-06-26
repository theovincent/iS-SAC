from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import SimbaCriticNet, SimbaActorNet
from slimsac.networks.architectures.utils import update_mutable_params
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class iSSAC:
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
        one_target_update: bool,
        actor_aggregation: str,
        critic_aggregation: str,
        loss_weights: Optional[list[float]],
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.simba_num_blocks = simba_num_blocks
        self.n_bellman_iterations = n_bellman_iterations
        self.one_target_update = one_target_update
        self.actor_aggregation = actor_aggregation
        self.critic_aggregation = critic_aggregation
        if loss_weights is None or len(loss_weights) != n_bellman_iterations:
            self.loss_weights = jnp.ones(n_bellman_iterations)
        else:
            self.loss_weights = jnp.array(loss_weights)

        obs = jnp.zeros((1, observation_dim, 1), dtype=jnp.float32)
        actions = jnp.zeros((1, action_dim), dtype=jnp.float32)
        n_heads = self.n_bellman_iterations + 1

        # Critic (2 Q networks)
        if simba_num_blocks > 0:
            self.actor = SimbaActorNet(action_dim)
            self.critic = SimbaCriticNet(
                features_qf[0], simba_num_blocks, n_heads, layer_norm, batch_norm_mode, observation_dim
            )
            self.last_layer_path = [["params", "Dense_5"]]
        else:
            self.actor = ActorNet(features_pi, action_dim)
            self.critic = CriticNet(features_qf, n_heads, layer_norm, batch_norm_mode)
            self.last_layer_path = [["params", f"Dense_{len(features_qf)}"]]

        self.critic_params = jax.vmap(self.critic.init, in_axes=(0, None, None))(
            jax.random.split(critic_key, 2), obs, actions
        )
        self.critic_optimizer = optax.adam(learning_rate)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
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
        all_q_values, batch_stats = jax.vmap(
            partial(self.critic.apply, mutable=["batch_stats"]), in_axes=(0, None, None), out_axes=(1, 0)
        )(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
        )

        # shape (batch_size, 2, n_bellman_iterations + 1)
        q_values = all_q_values[:batch_size, ..., 1:]
        next_q_values = jnp.min(all_q_values[batch_size:, ..., :-1], axis=1)
        targets_ = self.compute_target(samples, next_q_values, actor_entropy)
        # shape (batch_size, 2, 1)
        targets = jnp.repeat(targets_[:, None, :], repeats=2, axis=1)

        td_losses = jnp.square(q_values - jax.lax.stop_gradient(targets))
        td_losses = td_losses.mean(axis=(0, 1))
        return self.aggregate(td_losses, self.critic_aggregation), (td_losses, batch_stats)

    def compute_target(self, samples: ReplayElement, next_q_values: jax.Array, actor_entropy):
        # shape of next_q_values (batch_size)
        return samples.reward[:, None] + (1 - samples.is_terminal[:, None]) * (self.gamma**self.update_horizon) * (
            next_q_values - actor_entropy[:, None]
        )

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        policy_key, idx_network_key = jax.random.split(key)
        actions, log_probs = self.actor.apply(actor_params, samples.state, noise_key=policy_key)

        # shape (batch_size, 2, n_bellman_iterations + 1)
        q_values = jax.vmap(self.critic.apply, in_axes=(0, None, None, None), out_axes=1)(
            critic_params, samples.state, actions, True
        )

        # shape (batch_size)
        q_values = jnp.min(q_values, axis=1)
        q_values = q_values[:, 1:]  # remove target network
        losses = (jnp.exp(log_ent_coef) * log_probs)[:, None] - q_values
        losses = losses.mean(axis=0)
        return self.aggregate(losses, self.actor_aggregation, idx_network_key), -log_probs.mean()

    @partial(jax.jit, static_argnames=("self", "aggregation"))
    def aggregate(self, tensor, aggregation, idx_network_key=None):
        tensor = tensor * self.loss_weights
        if aggregation == "min":
            return jnp.min(tensor)
        elif aggregation == "mean":
            return jnp.sum(tensor)/jnp.sum(self.loss_weights)
        elif aggregation == "sum":
            return jnp.sum(tensor)
        elif aggregation == "max":
            return jnp.max(tensor)
        elif aggregation == "gamma":
            powers = jnp.power(self.gamma, jnp.arange(tensor.shape[-1]))
            return jnp.sum(tensor * powers)
        elif aggregation == "random":
            idx_network = jax.random.randint(idx_network_key, (), 0, tensor.shape[-1])
            return tensor[idx_network]
        else:
            raise ValueError(f"Unknown aggregation {aggregation}")

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    @partial(jax.jit, static_argnames="self")
    def soft_shift_params(self, params):
        n = self.n_bellman_iterations + 1
        tau = (self.tau * self.loss_weights)[None, :, None]

        def update(a):
            *rest, size = a.shape
            blocks = a.reshape(*rest, n, size // n)

            if self.one_target_update:
                mixed_blocks = blocks.at[..., 0:1, :].set(
                    (1 - tau) * blocks[..., :1, :] + tau * blocks[..., 1:2, :]
                )
            else:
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
