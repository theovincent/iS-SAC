from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax import Array

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import (
    update_running_stats,
    SimBaCriticNet,
    copy_running_stats,
    build_simba_optimizer,
)
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


#TODO: fully implement batch norm
class isHLSAC:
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
        n_networks: int,
        n_bins: int,
        min_value: float,
        max_value: float,
        sigma: float,
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.n_networks = n_networks
        self.n_bins = n_bins

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic (n x 2 Q networks with each n_bins output dim)
        if use_simba:
            self.critic = SimBaCriticNet(
                simba_hidden_dim,
                simba_num_blocks,
                n_heads=(self.n_networks + 1) * n_bins,
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                batch_norm_mode=batch_norm_mode,
            )
            build_optimizer = lambda params: build_simba_optimizer(params, learning_rate)
        else:
            self.critic = CriticNet(
                features_qf,
                n_heads=(self.n_networks + 1) * n_bins,
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                batch_norm_mode=batch_norm_mode,
            )
            build_optimizer = lambda params: optax.adam(learning_rate)
        self.critic.apply_fn = lambda params, state, action: (
            lambda out: out.reshape(*out.shape[:-1], n_networks + 1, self.n_bins)
        )(self.critic.apply(params, state, action))
        self.critic_params = jax.vmap(self.critic.init, in_axes=[0, None, None])(
            jax.random.split(critic_key, 2), obs, action
        )
        self.critic_optimizer = build_optimizer(self.critic_params)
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
        self.update_to_data = update_to_data
        self.tau = tau
        self.use_simba = use_simba

        # Histogram
        self.cumulated_unsupported_probs = np.zeros(self.n_networks)
        self.support = jnp.linspace(min_value, max_value, self.n_bins + 1, dtype=jnp.float32)
        self.bin_centers = (self.support[:-1] + self.support[1:]) / 2
        self.clip_target = lambda target: jnp.clip(target, min_value, max_value)
        self.sigma = sigma

        self.cumulated_critic_losses = np.zeros(self.n_networks)
        self.cumulated_critic_entropies = np.zeros(self.n_networks)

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
            self.cumulated_unsupported_probs,
            self.cumulated_critic_entropies,
            losses,
        ) = self.learn_on_batch(
            self.critic_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_unsupported_probs,
            self.cumulated_critic_entropies,
            batch_samples,
            update_key,
        )

        logs = {"train/critic_loss": losses[0], "train/actor_loss": losses[1], "train/ent_coef": losses[2]}
        for idx_network in range(self.n_networks):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
            logs[f"networks/{idx_network}_cumulated_unsupported_prob"] = self.cumulated_unsupported_probs[idx_network]
            logs[f"networks/{idx_network}_cumulated_critic_entropy"] = self.cumulated_critic_entropies[idx_network]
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
        cumulated_unsupported_probs,
        cumulated_critic_entropies,
        batch_samples,
        update_key,
    ):
        critic_key, actor_key, policy_critic_key = jax.random.split(update_key, 3)

        if self.use_simba:
            # Update RSNorm
            critic_params_0 = update_running_stats(jax.tree.map(lambda x: x[0], critic_params), batch_samples.state)
            critic_params = jax.vmap(copy_running_stats, in_axes=(None, 0))(critic_params_0, critic_params)
        # Update critic
        critic_keys = jax.random.split(critic_key, batch_samples.action.shape[0])
        critic_grads, (critic_losses, unsupported_probs, critic_entropies) = jax.grad(
            self.critic_loss_on_batch, has_aux=True
        )(critic_params, actor_params, log_ent_coef, batch_samples, critic_keys)
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        critic_loss = critic_losses.mean()

        # Update actor
        # select random critic for actor update
        actor_keys = jax.random.split(actor_key, batch_samples.action.shape[0])
        idxs = jax.random.randint(policy_critic_key, (batch_samples.action.shape[0],), 0, self.n_networks) + 1
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, log_ent_coef, batch_samples, actor_keys, idxs
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        critic_params = self.soft_shift_params(critic_params)

        cumulated_critic_losses = optax.incremental_update(critic_losses, cumulated_critic_losses, self.tau)
        cumulated_unsupported_probs = optax.incremental_update(unsupported_probs, cumulated_unsupported_probs, self.tau)
        cumulated_critic_entropies = optax.incremental_update(critic_entropies, cumulated_critic_entropies, self.tau)

        return (
            critic_params,
            actor_params,
            log_ent_coef,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            cumulated_critic_losses,
            cumulated_unsupported_probs,
            cumulated_critic_entropies,
            (critic_loss, actor_loss, entropy_loss),
        )

    def entropy_loss(self, log_ent_coef, entropy):
        return log_ent_coef * (entropy - self.target_entropy)

    def critic_loss_on_batch(self, critic_params, actor_params, log_ent_coef, samples, keys):
        losses, cross_entropy_losses, unsupported_probs, critic_entropies = jax.vmap(
            self.critic_loss, in_axes=(None, None, None, 0, 0)
        )(critic_params, actor_params, log_ent_coef, samples, keys)
        return losses.mean(axis=0).sum(axis=0), (
            cross_entropy_losses.mean(axis=0),
            unsupported_probs.mean(axis=0),
            critic_entropies.mean(axis=0),
        )

    def critic_loss(self, critic_params, actor_params, log_ent_coef, sample: ReplayElement, key):
        next_action, next_log_prob = self.actor.apply(actor_params, sample.next_state, noise_key=key)
        all_q_values_double = jax.vmap(self.critic.apply_fn, in_axes=(0, None, None))(
            critic_params,
            jnp.stack([sample.state, sample.next_state], axis=0),
            jnp.stack([sample.action, next_action], axis=0),
        )
        q_logits_double = all_q_values_double[:, 0, 1:, :]
        next_q_logits = jnp.min(all_q_values_double[:, 1, :-1, :], axis=0)
        next_q = jax.nn.softmax(next_q_logits) @ self.bin_centers
        target = sample.reward + (1 - sample.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q - jnp.exp(log_ent_coef) * next_log_prob
        )
        projected_target, unsupported_prob = jax.vmap(self.project_target_on_support, in_axes=0)(target)
        projected_target_double = jnp.stack([projected_target, projected_target], axis=0)

        projected_target_double = jax.lax.stop_gradient(projected_target_double)

        cross_entropy = optax.softmax_cross_entropy(q_logits_double, projected_target_double).mean(axis=0)
        log_probs = jnp.log(jnp.maximum(projected_target_double, 1e-5))
        entropy = -jnp.sum(projected_target * jax.lax.stop_gradient(log_probs), axis=-1)
        return cross_entropy, cross_entropy, unsupported_prob, entropy.mean(axis=0)

    def project_target_on_support(self, target: jax.Array) -> tuple[Array, Array]:
        erf_support = jax.scipy.special.erf((self.support - self.clip_target(target)) / (jnp.sqrt(2) * self.sigma))
        return (
            (erf_support[1:] - erf_support[:-1]) / (erf_support[-1] - erf_support[0] + 1e-9),
            erf_support[0] / 2 + 1 - erf_support[-1] / 2,
        )

    def get_mean_q(self, critic_params, state, action):
        q_logits_double = jax.vmap(self.critic.apply_fn, in_axes=(0, None, None))(critic_params, state, action)
        return jax.nn.softmax(q_logits_double) @ self.bin_centers

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, keys, idxs):
        losses, critic_entropies = jax.vmap(self.actor_loss, in_axes=(None, None, None, 0, 0, 0))(
            actor_params, critic_params, log_ent_coef, samples, keys, idxs
        )
        return losses.mean(), critic_entropies.mean()

    def actor_loss(self, actor_params, critic_params, log_ent_coef, sample: ReplayElement, key, idx):
        action, log_prob = self.actor.apply(actor_params, sample.state, noise_key=key)
        q_value_double = self.get_mean_q(critic_params, sample.state, action)
        q_value = jnp.min(q_value_double, axis=0)
        return jnp.exp(log_ent_coef) * log_prob - q_value[idx], -log_prob

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    @partial(jax.jit, static_argnames="self")
    def soft_shift_params(self, params):
        kernel = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"]
        bias = params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"]
        shift = self.n_bins

        updated_kernel = jax.vmap(optax.incremental_update, in_axes=(0, 0, None))(
            kernel[..., shift:], kernel[..., :-shift], self.tau
        )
        updated_bias = jax.vmap(optax.incremental_update, in_axes=(0, 0, None))(
            bias[..., shift:], bias[..., :-shift], self.tau
        )

        params["params"][f"Dense_{self.last_idx_mlp_critic}"]["kernel"] = kernel.at[..., :-shift].set(updated_kernel)
        params["params"][f"Dense_{self.last_idx_mlp_critic}"]["bias"] = bias.at[..., :-shift].set(updated_bias)

        return params

    def get_model(self):
        return {
            "critic": self.critic_params,
            "actor": self.actor_params,
            "log_ent_coef": self.log_ent_coef,
        }
