from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.networks.architectures.simba import (
    SimbaCriticNet,
    update_mutable_params,
    SimbaV2Critic,
)
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class iSSAC:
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
        simba_mode: str,
        simba_num_blocks: int,
        n_bellman_iterations: int,
        double_q: bool,
        one_target_update: bool,
    ):
        self.key, actor_key, critic_key = jax.random.split(key, 3)
        self.n_bellman_iterations = n_bellman_iterations
        self.n_double_q = 2 if double_q else 1
        self.one_target_update = one_target_update

        obs = jnp.zeros((1, observation_dim, 1), dtype=jnp.float32)
        actions = jnp.zeros((1, action_dim), dtype=jnp.float32)
        n_heads = self.n_bellman_iterations + 1
        if self.n_double_q == 1:
            n_heads = n_heads * 2

        self.loss_function = self.l2_loss
        # Critic (2 Q networks)
        if simba_mode == "v1":
            self.critic = SimbaCriticNet(
                features_qf[0], simba_num_blocks, n_heads, layer_norm, batch_norm_mode, observation_dim
            )
            self.last_layer_path = ["params", "predictor"]
        elif simba_mode == "v2":
            self.critic = SimbaV2Critic(
                features_qf[0], simba_num_blocks, n_heads, layer_norm, batch_norm_mode, observation_dim
            )
            self.loss_function = self.categorical_loss
            self.last_layer_path = ["params", "predictor"]
        else:
            self.critic = CriticNet(features_qf, n_heads, layer_norm, batch_norm_mode)
            self.last_layer_path = ["params", f"Dense_{len(features_qf)}"]

        self.critic_params = jax.vmap(self.critic.init, in_axes=(0, None, None))(
            jax.random.split(critic_key, self.n_double_q), obs, actions
        )

        self.critic_optimizer = optax.adam(learning_rate)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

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
        self.bc_alpha = bc_alpha
        self.update_horizon = update_horizon
        self.data_to_update = data_to_update
        self.tau = tau
        self.simba_mode = simba_mode

        self.cumulated_critic_losses = np.zeros(self.n_bellman_iterations)
        self.cumulated_actor_loss = 0
        self.cumulated_entropy_loss = 0

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.data_to_update == 0:
            batch_samples = replay_buffer.sample()
            # self.update_rolling_stats(batch_samples.state.squeeze(-1), batch_samples.current_return)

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
        critic_params = self.critic.after_critic_update(critic_params)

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
        (all_q_values_double, all_infos), batch_stats = jax.vmap(
            partial(self.critic.apply, mutable=["batch_stats"]), in_axes=(0, None, None), out_axes=(1, 0)
        )(
            critic_params,
            jnp.concatenate((samples.state, samples.next_state)),
            jnp.concatenate((samples.action, next_actions)),
        )

        if self.n_double_q == 1:
            all_q_values_double = jnp.stack(
                [all_q_values_double.squeeze(axis=1)[..., ::2], all_q_values_double.squeeze(axis=1)[..., 1::2]], axis=1
            )
            all_infos = jax.tree_util.tree_map(
                lambda leaf: jnp.stack([leaf.squeeze(axis=1)[..., ::2], leaf.squeeze(axis=1)[..., 1::2]], axis=1),
                all_infos,
            )

        # shape (2, batch_size, 2, n_bellman_iterations + 1)
        all_q_values_double = all_q_values_double.reshape((2, batch_size) + all_q_values_double.shape[1:])
        all_infos = jax.tree_util.tree_map(lambda leaf: leaf.reshape((2, batch_size) + leaf.shape[1:]), all_infos)

        # shape (2, batch_size, 2, n_bellman_iterations)
        all_q_values_double = jnp.stack([all_q_values_double[0, ..., 1:], all_q_values_double[1, ..., :-1]], axis=0)
        all_infos = jax.tree_util.tree_map(lambda x: jnp.stack([x[0, ..., 1:], x[1, ..., :-1]], axis=0), all_infos)

        loss = jax.vmap(self.loss_function, in_axes=(None, -1, -1, None, None))(
            critic_params, all_q_values_double, all_infos, actor_entropy, samples
        )
        return loss.mean(), (loss.mean(axis=tuple(range(1, loss.ndim))), batch_stats)

    def categorical_loss(self, critic_params, all_q_values_double, all_infos, actor_entropy, samples):

        min_indices = all_q_values_double[1].argmin(axis=1)
        next_log_prob = all_infos["log_prob"][1][jnp.arange(min_indices.shape[0]), min_indices]
        next_log_prob = next_log_prob[:, None, :].repeat(2, axis=1)

        loss = jax.vmap(
            partial(self.critic.apply, method=self.critic.loss), in_axes=(None, None, 1, 1, None, None, None, None)
        )(
            critic_params,
            critic_params["reward_stats"],
            all_infos["log_prob"][0],
            next_log_prob,
            samples.reward,
            samples.is_terminal,
            actor_entropy,
            self.gamma**self.update_horizon,
        )

        return loss

    def l2_loss(self, critic_params, all_q_values_double, all_infos, actor_entropy, samples):
        next_q_values = jnp.min(all_q_values_double[1], axis=1)
        targets_ = self.compute_target(samples, next_q_values, actor_entropy)
        targets = jnp.repeat(targets_[:, jnp.newaxis], 2, axis=1)
        return jnp.square(all_q_values_double[0] - jax.lax.stop_gradient(targets))

    def compute_target(self, sample: ReplayElement, next_q_value: jax.Array, actor_entropy):
        # shape of next_q_values (batch_size)
        return sample.reward + (1 - sample.is_terminal) * (self.gamma**self.update_horizon) * (
            next_q_value - actor_entropy
        )

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, key):
        policy_key, idx_network_key = jax.random.split(key)
        actions, log_probs = self.actor.apply(actor_params, samples.state, noise_key=policy_key)

        # shape (batch_size, 2, n_bellman_iterations + 1)
        q_values_double, _ = jax.vmap(self.critic.apply, in_axes=(0, None, None, None), out_axes=1)(
            critic_params, samples.state, actions, True
        )
        if self.n_double_q == 1:
            q_values_double = jnp.stack(
                [q_values_double.squeeze(axis=1)[..., ::2], q_values_double.squeeze(axis=1)[..., 1::2]], axis=1
            )
        idx_network = jax.random.randint(idx_network_key, (), 1, self.n_bellman_iterations)
        # shape (batch_size)
        q_values = jnp.min(q_values_double[:, :, idx_network], axis=1)

        losses = jnp.exp(log_ent_coef) * log_probs - q_values

        if self.bc_alpha > 0:
            q_values_abs = jax.lax.stop_gradient(jnp.abs(q_values).mean())
            bc_loss = ((actions - samples.action) ** 2).mean()
            losses = losses + self.bc_alpha * q_values_abs * bc_loss

        return losses.mean(), -log_probs.mean()

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    def update_rolling_stats(self, obs, current_return):
        update = self._update_rolling_stats(self.critic_params, obs, current_return)
        self.critic_params = update_mutable_params(self.critic_params, update)

    @partial(jax.jit, static_argnames="self")
    def _update_rolling_stats(self, critic_params, obs, current_return):
        _, update = jax.vmap(
            partial(
                self.critic.apply, method=self.critic.update_rolling_stats, mutable=["running_stats", "reward_stats"]
            ),
            in_axes=(0, None, None),
        )(critic_params, obs, current_return)
        return update

    @partial(jax.jit, static_argnames="self")
    def soft_shift_params(self, params):
        n = self.n_bellman_iterations + 1

        def update(a):
            *rest, size = a.shape
            blocks = a.reshape(*rest, n, size // n)

            if self.one_target_update:
                mixed_blocks = blocks.at[..., 0:1, :].set(
                    (1 - self.tau) * blocks[..., :1, :] + self.tau * blocks[..., 1:2, :]
                )
            else:
                mixed = (1 - self.tau) * blocks[..., : n - 1, :] + self.tau * blocks[..., 1:, :]
                last = blocks[..., -1:, :]
                mixed_blocks = jnp.concatenate([mixed, last], axis=-2)

            return mixed_blocks.reshape(*rest, size)

        def walk(d, keys):
            if not keys:
                return jax.tree_map(update, d)
            k, *rest = keys
            return {**d, k: walk(d[k], rest)}

        return walk(params, self.last_layer_path)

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
