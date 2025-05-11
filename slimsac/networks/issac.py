from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import (
    update_running_stats,
    SimBaCriticNet,
    copy_running_stats,
    build_simba_optimizer,
)
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class isSAC:
    def __init__(
        self,
        key: jax.random.PRNGKey,
        observation_dim,
        action_dim,
        learning_rate: float,
        gamma: float,
        update_horizon: int,
        update_to_data: int,
        tau: float,
        features_pi: list,
        features_qf: list,
        layer_norm: bool,
        batch_norm: bool,
        batch_norm_mode: str,
        use_simba: bool,
        simba_num_blocks: int,
        simba_hidden_dim: int,
        n_bellman_iterations: int,
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.n_bellman_iterations = n_bellman_iterations

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic (2 Q networks with n heads)
        if use_simba:
            self.critic = SimBaCriticNet(
                simba_hidden_dim,
                simba_num_blocks,
                n_heads=2 * (self.n_bellman_iterations + 1),
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                batch_norm_mode=batch_norm_mode,
            )
            build_optimizer = lambda params: build_simba_optimizer(params, learning_rate)
        else:
            self.critic = CriticNet(
                features_qf,
                n_heads=2 * (self.n_bellman_iterations + 1),
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                batch_norm_mode=batch_norm_mode,
            )
            build_optimizer = lambda params: optax.adam(learning_rate)

        self.critic_params = self.critic.init(critic_key, obs, action)
        self.critic_optimizer = build_optimizer(self.critic_params)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)
        reformat_double = lambda x: jnp.moveaxis(x.reshape(*x.shape[:-1], 2, self.n_bellman_iterations + 1), -2, 0)
        self.critic_apply = lambda *args, **kwargs: (
            (lambda x, batch_stats: (reformat_double(x), batch_stats))(
                *self.critic.apply(*args, mutable=["batch_stats"], **kwargs)
            )
            if batch_norm
            else (reformat_double(self.critic.apply(*args, **kwargs)), None)
        )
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
        self.update_to_data = update_to_data
        self.tau = tau
        self.use_simba = use_simba

        self.cumulated_critic_losses = np.zeros(self.n_bellman_iterations)
        self.cumulated_critic_variances = np.zeros(self.n_bellman_iterations)

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.update_to_data != 0:
            return None

        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_critic_variances,
            losses,
        ) = self.learn_on_batch(
            self.critic_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_critic_variances,
            batch_samples,
            update_key,
        )

        logs = {"train/critic_loss": losses[0], "train/actor_loss": losses[1], "train/ent_coef": losses[2]}
        for idx_network in range(self.n_bellman_iterations):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
            logs[f"networks/{idx_network}_critic_variance"] = self.cumulated_critic_variances[idx_network]
        return logs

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
        cumulated_critic_variances,
        batch_samples,
        update_key,
    ):
        critic_key, actor_key, policy_critic_key = jax.random.split(update_key, 3)

        if self.use_simba:
            # Update RSNorm
            critic_params_0 = update_running_stats(jax.tree.map(lambda x: x[0], critic_params), batch_samples.state)
            critic_params = jax.vmap(copy_running_stats, in_axes=(None, 0))(critic_params_0, critic_params)
        # Update critic
        critic_grads, (critic_losses, critic_variances, batch_stats) = jax.grad(
            self.critic_loss_on_batch, has_aux=True
        )(critic_params, actor_params, log_ent_coef, batch_samples, critic_key)
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        critic_loss = critic_losses.mean()

        # Update actor
        idxs = jax.random.randint(policy_critic_key, (batch_samples.action.shape[0],), 0, self.n_bellman_iterations) + 1
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_key, idxs
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        critic_params = self.soft_shift_params(critic_params)
        if self.critic.batch_norm:
            critic_params["batch_stats"] = batch_stats["batch_stats"]

        cumulated_critic_losses = optax.incremental_update(critic_losses, cumulated_critic_losses, self.tau)
        cumulated_critic_variances = optax.incremental_update(critic_variances, cumulated_critic_variances, self.tau)

        return (
            critic_params,
            actor_params,
            log_ent_coef,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            cumulated_critic_losses,
            cumulated_critic_variances,
            (critic_loss, actor_loss, entropy_loss),
        )

    def entropy_loss(self, log_ent_coef, entropy):
        return log_ent_coef * (entropy - self.target_entropy)

    def critic_loss_on_batch(self, critic_params, actor_params, log_ent_coef, samples, key):
        batch_size = samples.state.shape[0]
        next_action, next_log_prob = self.actor.apply(actor_params, samples.next_state, noise_key=key)
        all_q_values_double, batch_stats = self.critic_apply(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_action)),
        )
        next_q = jnp.min(all_q_values_double[:, batch_size:, :-1], axis=0)
        q_value = all_q_values_double[:, :batch_size, 1:]
        target = samples.reward[..., None] + (1 - samples.is_terminal[..., None]) * (
            self.gamma**self.update_horizon
        ) * (next_q - jnp.exp(log_ent_coef) * next_log_prob[..., None])

        target = jax.lax.stop_gradient(target)

        td_losses = jnp.mean(jnp.square(q_value - target), axis=0)
        variances = jnp.mean(jnp.square(target) - q_value * target, axis=0)

        return td_losses.mean(), (td_losses.mean(axis=0), variances.mean(axis=0), batch_stats)

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key, idxs):
        action, log_prob = self.actor.apply(actor_params, samples.state, noise_key=key)
        q_value_double, _ = self.critic_apply(critic_params, samples.state, action, True)
        q_value = jnp.min(q_value_double, axis=0)

        losses = jnp.exp(log_ent_coef) * log_prob - q_value[jnp.arange(q_value.shape[0]), idxs]
        entropies = -log_prob
        return losses.mean(), entropies.mean()

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    @partial(jax.jit, static_argnames="self")
    def soft_shift_params(self, params):
        kernel = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"]
        bias = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"]

        updated_kernel = jax.vmap(optax.incremental_update, in_axes=(0, 0, None))(
            kernel[..., [1, self.n_bellman_iterations + 2]], kernel[..., [0, self.n_bellman_iterations + 1]], self.tau
        )
        updated_bias = jax.vmap(optax.incremental_update, in_axes=(0, 0, None))(
            bias[..., [1, self.n_bellman_iterations + 2]], bias[..., [0, self.n_bellman_iterations + 1]], self.tau
        )

        params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"] = kernel.at[
            ..., [0, self.n_bellman_iterations + 1]
        ].set(updated_kernel)
        params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"] = bias.at[
            ..., [0, self.n_bellman_iterations + 1]
        ].set(updated_bias)

        return params

    def get_model(self):
        return {
            "critic": self.critic_params,
            "actor": self.actor_params,
            "log_ent_coef": self.log_ent_coef,
        }
