from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax
from gymnasium import spaces

from slimsac.networks.architectures.sac import CriticNet, ActorNet, EntropyCoef
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


@jax.jit
def extract_first_params(params):
    return jax.tree.map(lambda param: param[0], params)

@jax.jit
def build_target(critic_params, target_params):
    return jax.tree.map(
        lambda critic_param, target_param: jnp.vstack([target_param[jnp.newaxis], critic_param[:-1]]), critic_params, target_params
    )

class iSAC:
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
        features_pi: list,
        features_qf: list,
        n_networks: int,
        adam_eps: float = 1e-8,
    ):
        self.key, actor_key, critic_key, ent_key = jax.random.split(key, 4)
        self.n_networks = n_networks

        obs = jnp.array(observation_space.sample())[..., None]
        action = jnp.array(action_space.sample())
        action_dim = int(np.prod(action_space.shape))

        # Critic (2 Q networks)
        self.critic = CriticNet(features_qf)
        self.critic_params = jax.vmap(jax.vmap(self.critic.init, in_axes=(0, None, None)), in_axes=(0, None, None))(
            jax.random.split(critic_key, self.n_networks * 2).reshape(self.n_networks, 2, 2), obs, action
        )
        self.target_params = extract_first_params(self.critic_params.copy())
        self.critic_optimizer = optax.adam(learning_rate, eps=adam_eps)
        self.critic_optimizer_state = self.critic_optimizer.init(self.critic_params)
        self.critic.apply = jax.vmap(self.critic.apply, in_axes=(0, None, None))

        # Actor
        self.actor = ActorNet(features_pi, action_dim)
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

    def update_online_params(self, step: int, replay_buffer: ReplayBuffer, update_key):
        if step % self.update_to_data != 0:
            return

        batch_samples = replay_buffer.sample()

        (
            self.critic_params,
            self.actor_params,
            self.ent_coef_params,
            self.target_params,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.ent_coef_optimizer_state,
            losses
        ) = self.learn_on_batch(
            self.critic_params,
            self.actor_params,
            self.ent_coef_params,
            self.target_params,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.ent_coef_optimizer_state,
            batch_samples,
            update_key
        )

        return losses

    @partial(jax.jit, static_argnames="self")
    def learn_on_batch(
            self,
            critic_params,
            actor_params,
            ent_coef_params,
            target_params,
            critic_opt_state,
            actor_opt_state,
            ent_coef_opt_state,
            batch_samples,
            update_key
    ):
        critic_key, actor_key, policy_critic_key = jax.random.split(update_key, 3)

        # Update Critic
        critic_keys = jax.random.split(critic_key, batch_samples.action.shape[0])
        def critic_loss_fn(params):
            return self.critic_loss_on_batch(params, actor_params, ent_coef_params, target_params, batch_samples, critic_keys)
        new_critic_params, new_critic_opt_state, critic_loss = self._update(critic_loss_fn, critic_params, self.critic_optimizer, critic_opt_state)

        # Update Actor
        idx = jax.random.randint(policy_critic_key, (), 0, self.n_networks)
        selected_critic_params = jax.tree.map(lambda x: x[idx], new_critic_params)
        actor_keys = jax.random.split(actor_key, batch_samples.action.shape[0])
        def actor_loss_fn(params):
            return self.actor_loss_on_batch(params, selected_critic_params, ent_coef_params, batch_samples, actor_keys)
        new_actor_params, new_actor_opt_state, actor_loss, mean_entropy = self._update(actor_loss_fn, actor_params, self.actor_optimizer, actor_opt_state, return_aux=True)

        # Update Entropy Coefficient
        def ent_loss_fn(params):
            ent_coef_value = self.ent_coef.apply(params)
            return jnp.log(ent_coef_value) * (mean_entropy - self.target_entropy)
        new_ent_coef_params, new_ent_coef_opt_state, ent_coef_loss = self._update(ent_loss_fn, ent_coef_params, self.ent_coef_optimizer, ent_coef_opt_state)

        # Update Target
        full_target_params = build_target(new_critic_params, target_params)
        new_target_params = jax.vmap(lambda critic_param, target_param: optax.incremental_update(critic_param, target_param, self.tau))(new_critic_params, full_target_params)
        new_critic_params = jax.tree.map(lambda target_param, critic_param: jnp.concatenate([target_param[1:], critic_param[-1:]], axis=0), new_target_params, new_critic_params)
        new_target_params = extract_first_params(new_target_params)

        return (
            new_critic_params,
            new_actor_params,
            new_ent_coef_params,
            new_target_params,
            new_critic_opt_state,
            new_actor_opt_state,
            new_ent_coef_opt_state,
            (critic_loss, actor_loss, ent_coef_loss)
        )

    def _update(self, loss_fn, params, optimizer, opt_state, return_aux=False):
        if return_aux:
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        else:
            loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return (params, opt_state, loss, aux) if return_aux else (params, opt_state, loss)

    def sample_action_and_log_prob(self, actor_params, ent_coef_params, state, key):
        action, log_prob = self.actor.apply(actor_params, state, noise_key=key)
        ent_coef_value = self.ent_coef.apply(ent_coef_params)
        return action, log_prob, ent_coef_value

    def critic_loss_on_batch(self, critic_params, actor_params, ent_coef_params, target_params, samples, keys):
        full_target_params = build_target(jax.lax.stop_gradient(critic_params), target_params)
        losses = jax.vmap(jax.vmap(self.critic_loss, in_axes=(None, None, None, None, 0, 0)), in_axes=(0, None, None, 0, None, None))(
            critic_params, actor_params, ent_coef_params, full_target_params, samples, keys
        )
        return losses.mean(axis=1).sum(axis=0)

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

    @partial(jax.jit, static_argnames="self")
    def select_action(self, state, actor_params, key=None):
        action, _ = self.actor.apply(actor_params, state, noise_key=key)
        return action

    def get_model(self):
        return {
            "actor": self.actor_params,
            "critic": self.critic_params,
            "target_critic": self.target_params,
            "ent_coef": self.ent_coef_params,
        }
