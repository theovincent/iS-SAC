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
        observation_space: spaces.Space,
        action_space: spaces.Space,
        learning_rate: float,
        gamma: float,
        update_horizon: int,
        update_to_data: int,
        tau: float,
        net_arch_pi: list,
        net_arch_qf: list,
        adam_eps: float = 1e-8,
    ):
        self.key, actor_key, critic_key, ent_key = jax.random.split(key, 4)

        obs = jnp.array(observation_space.sample())[..., None]
        action = jnp.array(action_space.sample())
        action_dim = int(np.prod(action_space.shape))

        # Critic (2 Q networks)
        self.critic = CriticNet(net_arch_qf)
        self.critic_params = jax.vmap(self.critic.init, in_axes=[0, None, None])(jax.random.split(critic_key, 2), obs, action)
        self.target_params = self.critic_params.copy()
        self.critic_optimizer = optax.adam(learning_rate, eps=adam_eps)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)
        self.critic.apply = jax.vmap(self.critic.apply, in_axes=(0, None, None))

        # Actor
        self.actor = ActorNet(net_arch_pi, action_dim)
        self.actor_params = self.actor.init(actor_key, obs)
        self.actor_optimizer = optax.adam(learning_rate, eps=adam_eps)
        self.actor_optimizer_state = self.actor_optimizer.init(self.actor_params)

        # Entropy coefficient
        self.ent_coef = EntropyCoef(1.0)
        self.ent_coef_params = self.ent_coef.init(ent_key)
        self.ent_coef_optimizer = optax.adam(learning_rate, eps=adam_eps)
        self.ent_coef_optimizer_state = self.ent_coef_optimizer.init(self.ent_coef_params)
        self.target_entropy = -np.float32(action_dim)

        self.gamma = gamma
        self.update_horizon = update_horizon
        self.update_to_data = update_to_data
        self.tau = tau
        self.cumulated_loss = 0

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.update_to_data != 0:
            return

        critic_key, actor_key = jax.random.split(update_key, 2)
        batch_samples = replay_buffer.sample()
        batch_size = batch_samples.action.shape[0]
        critic_keys = jax.random.split(critic_key, batch_size)
        actor_keys = jax.random.split(actor_key, batch_size)

        # Critic update
        self.critic_params, self.critic_optimizer_state, critic_loss = self.update_critic(
            self.critic_params,
            self.actor_params,
            self.ent_coef_params,
            self.target_params,
            self.critic_optimizer_state,
            batch_samples,
            critic_keys
        )

        # Actor update
        self.actor_params, self.actor_optimizer_state, actor_loss, entropy = self.update_actor(
            self.critic_params,
            self.actor_params,
            self.ent_coef_params,
            self.actor_optimizer_state,
            batch_samples,
            actor_keys
        )

        # Entropy coefficient update
        self.ent_coef_params, self.ent_coef_optimizer_state, ent_coef_loss = self.update_ent_coef(
            self.ent_coef_params,
            self.ent_coef_optimizer_state,
            entropy,
            self.target_entropy
        )

        # Target update
        self.target_params = optax.incremental_update(self.critic_params, self.target_params, self.tau)
        self.cumulated_loss += critic_loss

    @partial(jax.jit, static_argnames="self")
    def update_critic(self, critic_params, actor_params, ent_coef_params, target_params, opt_state, samples, keys):
        def loss_fn(params):
            return self.critic_loss_on_batch(params, actor_params, ent_coef_params, target_params, samples, keys)
        return self._update(loss_fn, critic_params, opt_state)

    @partial(jax.jit, static_argnames="self")
    def update_actor(self, critic_params, actor_params, ent_coef_params, opt_state, samples, keys):
        def loss_fn(params):
            return self.actor_loss_on_batch(params, critic_params, ent_coef_params, samples, keys)
        return self._update(loss_fn, actor_params, opt_state, return_aux=True)

    @partial(jax.jit, static_argnames="self")
    def update_ent_coef(self, ent_coef_params, opt_state, entropy, target_entropy):
        def loss_fn(params):
            ent_coef_value = self.ent_coef.apply(params)
            loss = jnp.log(ent_coef_value) * (entropy - target_entropy)
            return loss
        return self._update(loss_fn, ent_coef_params, opt_state)

    def _update(self, loss_fn, params, opt_state, return_aux=False):
        if return_aux:
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        else:
            loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = self.actor_optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return (params, opt_state, loss, aux) if return_aux else (params, opt_state, loss)

    def sample_action_and_log_prob(self, actor_params, ent_coef_params, state, key):
        action, log_prob = self.actor.apply(actor_params, state, noise_key=key)
        ent_coef_value = self.ent_coef.apply(ent_coef_params)
        return action, log_prob, ent_coef_value

    def critic_loss_on_batch(self, critic_params, actor_params, ent_coef_params, target_params, samples, keys):
        losses = jax.vmap(self.critic_loss, in_axes=(None, None, None, None, 0, 0))(critic_params, actor_params, ent_coef_params, target_params, samples, keys)
        return losses.mean()

    def critic_loss(self, critic_params, actor_params, ent_coef_params, target_params, sample: ReplayElement, key):
        next_action, next_log_prob, ent_coef_value = self.sample_action_and_log_prob(actor_params, ent_coef_params, sample.next_state, key)
        next_q_double = self.critic.apply(target_params, sample.next_state, next_action)
        next_q = jnp.min(next_q_double, axis=0)
        target = sample.reward + (1 - sample.is_terminal) * (self.gamma ** self.update_horizon) * next_q - ent_coef_value * next_log_prob
        q_value = self.critic.apply(critic_params, sample.state, sample.action)
        return 0.5 * jnp.sum(jnp.square(q_value - target))

    def actor_loss_on_batch(self, actor_params, critic_params, ent_coef_params, samples, keys):
        results = jax.vmap(self.actor_loss, in_axes=(None, None, None, 0, 0))(actor_params, critic_params, ent_coef_params, samples, keys)
        losses, entropies = results
        return losses.mean(), entropies.mean()

    def actor_loss(self, actor_params, critic_params, ent_coef_params, sample: ReplayElement, key):
        action, log_prob, ent_coef_value = self.sample_action_and_log_prob(actor_params, ent_coef_params, sample.state, key)
        q_value_double = self.critic.apply(critic_params, sample.state, action)
        q_value = jnp.min(q_value_double, axis=0)
        return ent_coef_value * log_prob - q_value, -log_prob

    def get_model(self):
        return {
            "actor": self.actor_params,
            "critic": self.critic_params,
            "target_critic": self.target_params,
            "ent_coef": self.ent_coef_params,
        }
