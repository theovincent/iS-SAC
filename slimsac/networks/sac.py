from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax
from gymnasium import spaces

from slimsac.networks.architectures.sac import CriticNet, ActorNet, EntropyCoef
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


class SAC:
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
    ):
        self.key, actor_key, critic_key, ent_key = jax.random.split(key, 4)

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)[..., None]
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic (2 Q networks)
        self.critic = CriticNet(features_qf)
        self.critic_params = jax.vmap(self.critic.init, in_axes=[0, None, None])(
            jax.random.split(critic_key, 2), obs, action
        )
        self.critic_target_params = self.critic_params.copy()
        self.critic_optimizer = optax.adam(learning_rate)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)

        # Actor
        self.actor = ActorNet(features_pi, action_dim)
        self.actor_params = self.actor.init(actor_key, obs)
        self.actor_optimizer = optax.adam(learning_rate)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.entropy = EntropyCoef(1.0)
        self.entropy_params = self.entropy.init(ent_key)
        self.entropy_optimizer = optax.adam(learning_rate)
        self.entropy_optimizer_state = self.entropy_optimizer.init(self.entropy_params)
        self.target_entropy = -np.float32(action_dim)

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.update_to_data = update_to_data
        self.tau = tau

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.update_to_data != 0:
            return None

        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            self.critic_target_params,
            self.actor_params,
            self.entropy_params,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            losses
        ) = self.learn_on_batch(
            self.critic_params,
            self.critic_target_params,
            self.actor_params,
            self.entropy_params,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            batch_samples,
            update_key
        )

        return losses

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
            self,
            critic_params,
            critic_target_params,
            actor_params,
            entropy_params,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            batch_samples,
            update_key
    ):
        critic_key, actor_key = jax.random.split(update_key, 2)

        # Update critic
        critic_keys = jax.random.split(critic_key, batch_samples.action.shape[0])
        critic_loss, critic_grads = jax.value_and_grad(self.critic_loss_on_batch)(
            critic_params, critic_target_params, actor_params, entropy_params, batch_samples, critic_keys
        )
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)

        # Update actor
        actor_keys = jax.random.split(actor_key, batch_samples.action.shape[0])
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, critic_params, entropy_params, batch_samples, actor_keys
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(entropy_params, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        entropy_params = optax.apply_updates(entropy_params, entropy_updates)

        # Update critic target
        critic_target_params = optax.incremental_update(critic_params, critic_target_params, self.tau)

        return (
            critic_params,
            critic_target_params,
            actor_params,
            entropy_params,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            (critic_loss, actor_loss, entropy_loss)
        )

    def entropy_loss(self, entropy_params, entropy):
        entropy_value = self.entropy.apply(entropy_params)
        return jnp.log(entropy_value) * (entropy - self.target_entropy)

    def critic_loss_on_batch(self, critic_params, critic_target_params, actor_params, entropy_params, samples, keys):
        losses = jax.vmap(self.critic_loss, in_axes=(None, None, None, None, 0, 0))(
            critic_params, critic_target_params, actor_params, entropy_params, samples, keys
        )
        return losses.mean()

    def critic_loss(self, critic_params, critic_target_params, actor_params, entropy_params, sample: ReplayElement, key):
        next_action, next_log_prob, entropy_value = self.sample_action_and_log_prob(
            actor_params, entropy_params, sample.next_state, key
        )
        next_q_double = jax.vmap(self.critic.apply, in_axes=(0, None, None))(
            critic_target_params, sample.next_state, next_action
        )
        next_q = jnp.min(next_q_double, axis=0)
        target = sample.reward + (1 - sample.is_terminal) * (self.gamma ** self.update_horizon) * next_q \
                 - entropy_value * next_log_prob
        q_value = jax.vmap(self.critic.apply, in_axes=(0, None, None))(critic_params, sample.state, sample.action)
        return jnp.mean(jnp.square(q_value - target))

    def actor_loss_on_batch(self, actor_params, critic_params, entropy_params, samples, keys):
        losses, entropies = jax.vmap(self.actor_loss, in_axes=(None, None, None, 0, 0))(
            actor_params, critic_params, entropy_params, samples, keys
        )
        return losses.mean(), entropies.mean()

    def actor_loss(self, actor_params, critic_params, entropy_params, sample: ReplayElement, key):
        action, log_prob, entropy_value = self.sample_action_and_log_prob(
            actor_params, entropy_params, sample.state, key
        )
        q_value_double = jax.vmap(self.critic.apply, in_axes=(0, None, None))(critic_params, sample.state, action)
        q_value = jnp.min(q_value_double, axis=0)
        return entropy_value * log_prob - q_value, -log_prob

    def sample_action_and_log_prob(self, actor_params, entropy_params, state, key):
        action, log_prob = self.actor.apply(actor_params, state, noise_key=key)
        entropy_value = self.entropy.apply(entropy_params)
        return action, log_prob, entropy_value

    @partial(jax.jit, static_argnames="self")
    def sample_action(self, state, actor_params, key=None):
        return self.actor.apply(actor_params, state, noise_key=key)[0]

    def get_model(self):
        return {
            "critic": self.critic_params,
            "critic_target_params": self.critic_target_params,
            "actor": self.actor_params,
            "entropy": self.entropy_params,
        }
