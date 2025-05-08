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


@jax.jit
def extract_first_params(params):
    return jax.tree.map(lambda param: param[0], params)


@jax.jit
def build_target(critic_params, critic_target_params):
    return jax.tree.map(
        lambda critic_param, critic_target_param: jnp.vstack([critic_target_param[jnp.newaxis], critic_param[:-1]]),
        critic_params,
        critic_target_params,
    )


class iSAC:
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
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.n_networks = n_networks

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic (n x 2 Q networks)
        if use_simba:
            self.critic = SimBaCriticNet(
                simba_hidden_dim,
                simba_num_blocks,
                layer_norm=layer_norm,
                batch_norm=batch_norm,
                batch_norm_mode=batch_norm_mode,
            )
            build_optimizer = lambda params: build_simba_optimizer(params, learning_rate)
        else:
            self.critic = CriticNet(
                features_qf, layer_norm=layer_norm, batch_norm=batch_norm, batch_norm_mode=batch_norm_mode
            )
            build_optimizer = lambda params: optax.adam(learning_rate)
        self.critic_params = jax.vmap(jax.vmap(self.critic.init, in_axes=(0, None, None)), in_axes=(0, None, None))(
            jax.random.split(critic_key, self.n_networks * 2).reshape(self.n_networks, 2, 2), obs, action
        )
        self.critic_target_params = extract_first_params(self.critic_params.copy())
        self.critic_optimizer = build_optimizer(self.critic_params)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)
        self.critic_apply = lambda *args, **kwargs: (
            self.critic.apply(*args, mutable=["batch_stats"], **kwargs)
            if batch_norm
            else (self.critic.apply(*args, **kwargs), None)
        )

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

        self.cumulated_critic_losses = np.zeros(self.n_networks)
        self.cumulated_critic_variances = np.zeros(self.n_networks)

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.update_to_data != 0:
            return None

        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            self.critic_target_params,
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
            self.critic_target_params,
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
        for idx_network in range(self.n_networks):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
            logs[f"networks/{idx_network}_critic_variance"] = self.cumulated_critic_variances[idx_network]
        return logs

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
        self,
        critic_params,
        critic_target_params,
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
            critic_params_0 = update_running_stats(jax.tree.map(lambda x: x[0, 0], critic_params), batch_samples.state)
            critic_params = jax.vmap(jax.vmap(copy_running_stats, in_axes=(None, 0)), in_axes=(None, 0))(
                critic_params_0, critic_params
            )
            critic_target_params = jax.vmap(copy_running_stats, in_axes=(None, 0))(
                critic_params_0, critic_target_params
            )
        # Update critic
        critic_grads, (critic_losses, critic_variances, batch_stats) = jax.grad(
            self.critic_loss_on_batch, has_aux=True
        )(critic_params, critic_target_params, actor_params, log_ent_coef, batch_samples, critic_key)
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        critic_loss = critic_losses.mean()

        # Update actor
        # select random critic for actor update
        idx = jax.random.randint(policy_critic_key, (), 0, self.n_networks)
        selected_critic_params = jax.tree.map(lambda x: x[idx], critic_params)
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, selected_critic_params, log_ent_coef, batch_samples, actor_key
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        # Update critic target
        critic_target_params = optax.incremental_update(
            extract_first_params(critic_params), critic_target_params, self.tau
        )
        if self.critic.batch_norm:
            critic_params["batch_stats"] = batch_stats["batch_stats"]
            critic_target_params["batch_stats"] = extract_first_params(critic_params)["batch_stats"]

        cumulated_critic_losses = optax.incremental_update(critic_losses, cumulated_critic_losses, self.tau)
        cumulated_critic_variances = optax.incremental_update(critic_variances, cumulated_critic_variances, self.tau)

        return (
            critic_params,
            critic_target_params,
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

    def critic_loss_on_batch(self, critic_params, critic_target_params, actor_params, log_ent_coef, samples, keys):
        full_target_params = build_target(critic_params, critic_target_params)
        losses, td_losses, variances, batch_stats = jax.vmap(self.critic_loss, in_axes=(0, 0, None, None, None, None))(
            critic_params, full_target_params, actor_params, log_ent_coef, samples, keys
        )
        return losses.sum(), (td_losses, variances, batch_stats)

    def critic_loss(self, critic_params, critic_target_params, actor_params, log_ent_coef, samples: ReplayElement, key):
        next_action, next_log_prob = self.actor.apply(actor_params, samples.next_state, noise_key=key)
        next_q_double, _ = jax.vmap(self.critic_apply, in_axes=(0, None, None, None))(
            critic_target_params, samples.next_state, next_action, True
        )
        next_q = jnp.min(next_q_double, axis=0)
        target = samples.reward[..., None] + (1 - samples.is_terminal[..., None]) * (
            self.gamma**self.update_horizon
        ) * (next_q - jnp.exp(log_ent_coef) * next_log_prob[..., None])
        q_value, batch_stats = jax.vmap(self.critic_apply, in_axes=(0, None, None))(
            critic_params, samples.state, samples.action
        )

        target = jax.lax.stop_gradient(target)

        td_loss = jnp.square(q_value - target).mean()
        variance = jnp.square(target) - q_value * target
        return td_loss, td_loss, variance.mean(), batch_stats

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        action, log_prob = self.actor.apply(actor_params, samples.state, noise_key=key)
        q_value_double, _ = jax.vmap(self.critic_apply, in_axes=(0, None, None, None))(
            critic_params, samples.state, action, True
        )
        q_value = jnp.min(q_value_double, axis=0)

        losses = jnp.exp(log_ent_coef) * log_prob[..., None] - q_value
        entropies = -log_prob
        return losses.mean(), entropies.mean()

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    def get_model(self):
        return {
            "critic": self.critic_params,
            "critic_target_params": self.critic_target_params,
            "actor": self.actor_params,
            "log_ent_coef": self.log_ent_coef,
        }
