from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax import Array

from slimsac.networks.architectures.sac import CriticNet, ActorNet
from slimsac.sample_collection.replay_buffer import ReplayBuffer, ReplayElement


@jax.jit
def extract_first_params(params):
    return jax.tree.map(lambda param: param[0], params)

@jax.jit
def build_target(critic_params, critic_target_params):
    return jax.tree.map(
        lambda critic_param, critic_target_param:
        jnp.vstack([critic_target_param[jnp.newaxis], critic_param[:-1]]), critic_params, critic_target_params
    )

@jax.jit
def build_online(critic_params, full_target_params):
    return jax.tree.map(
        lambda critic_param, full_target_param:
        jnp.concatenate([full_target_param[1:], critic_param[-1:]], axis=0), critic_params, full_target_params
    )


class GIHLSAC:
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
        n_networks: int,
        n_bins: int,
        min_value: float,
        max_value: float,
        sigma: float,
    ):
        self.key, actor_key, critic_key, ent_key = jax.random.split(key, 4)
        self.n_networks = n_networks
        self.n_bins = n_bins

        obs = jnp.zeros(observation_dim, dtype=jnp.float32)
        action = jnp.zeros(action_dim, dtype=jnp.float32)

        # Critic (n x 2 Q networks with each n_bins output dim)
        self.critic = CriticNet(features_qf, n_bins=n_bins)
        self.critic_params = jax.vmap(jax.vmap(self.critic.init, in_axes=(0, None, None)), in_axes=(0, None, None))(
            jax.random.split(critic_key, self.n_networks * 2).reshape(self.n_networks, 2, 2), obs, action
        )
        self.critic_target_params = extract_first_params(self.critic_params.copy())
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
        self.update_horizon = update_horizon
        self.update_to_data = update_to_data
        self.tau = tau

        # Histogram
        self.cumulated_unsupported_probs = np.zeros(self.n_networks)
        self.support = jnp.linspace(min_value, max_value, self.n_bins + 1, dtype=jnp.float32)
        self.bin_centers = (self.support[:-1] + self.support[1:]) / 2
        self.sigma = sigma

        self.cumulated_critic_losses = np.zeros(self.n_networks)
        self.cumulated_entropies = np.zeros(self.n_networks)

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
            self.cumulated_unsupported_probs,
            self.cumulated_entropies,
            losses
        ) = self.learn_on_batch(
            self.critic_params,
            self.critic_target_params,
            self.actor_params,
            self.log_ent_coef,
            self.critic_optimizer_state,
            self.actor_optimizer_state,
            self.entropy_optimizer_state,
            self.cumulated_critic_losses,
            self.cumulated_unsupported_probs,
            self.cumulated_entropies,
            batch_samples,
            update_key
        )

        logs = {
            "train/critic_loss": losses[0],
            "train/actor_loss": losses[1],
            "train/ent_coef": losses[2]
        }
        for idx_network in range(self.n_networks):
            logs[f"networks/{idx_network}_critic_loss"] = self.cumulated_critic_losses[idx_network]
            logs[f"networks/{idx_network}_cumulated_unsupported_prob"] = self.cumulated_unsupported_probs[idx_network]
            logs[f"networks/{idx_network}_cumulated_entropies"] = self.cumulated_entropies[idx_network]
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
            cumulated_unsupported_probs,
            cumulated_entropies,
            batch_samples,
            update_key
    ):
        critic_key, actor_key, policy_critic_key = jax.random.split(update_key, 3)

        # Update critic
        critic_keys = jax.random.split(critic_key, batch_samples.action.shape[0])
        (critic_loss, (critic_losses, unsupported_probs, entropies)), critic_grads = jax.value_and_grad(self.critic_loss_on_batch, has_aux=True)(
            critic_params, critic_target_params, actor_params, log_ent_coef, batch_samples, critic_keys
        )
        critic_updates, critic_opt_state = self.critic_optimizer.update(critic_grads, critic_opt_state)
        critic_params = optax.apply_updates(critic_params, critic_updates)

        # Update actor
        # select random critic for actor update
        idx = jax.random.randint(policy_critic_key, (), 0, self.n_networks)
        selected_critic_params = jax.tree.map(lambda x: x[idx], critic_params)
        actor_keys = jax.random.split(actor_key, batch_samples.action.shape[0])
        (actor_loss, entropy), actor_grads = jax.value_and_grad(self.actor_loss_on_batch, has_aux=True)(
            actor_params, selected_critic_params, log_ent_coef, batch_samples, actor_keys
        )
        actor_updates, actor_opt_state = self.actor_optimizer.update(actor_grads, actor_opt_state)
        actor_params = optax.apply_updates(actor_params, actor_updates)

        # Update entropy coefficient
        entropy_loss, entropy_grads = jax.value_and_grad(self.entropy_loss)(log_ent_coef, entropy)
        entropy_updates, entropy_opt_state = self.entropy_optimizer.update(entropy_grads, entropy_opt_state)
        log_ent_coef = optax.apply_updates(log_ent_coef, entropy_updates)

        # Update critic target
        # append n - 1 critic params to single critic target params to create full target params
        full_target_params = build_target(critic_params, critic_target_params)
        # update each target with the corresponding online network
        full_target_params = jax.vmap(
            lambda critic_param, target_param: optax.incremental_update(critic_param, target_param, self.tau))(
            critic_params, full_target_params)
        # extract the now (as target) updated online params and append the not updated, nth online params to form
        # the new online params
        critic_params = build_online(critic_params, full_target_params)
        # extract the only actual target, which is not optimized, from the full list again
        critic_target_params = extract_first_params(full_target_params)

        cumulated_critic_losses = optax.incremental_update(critic_losses, cumulated_critic_losses, self.tau)
        cumulated_unsupported_probs = optax.incremental_update(unsupported_probs, cumulated_unsupported_probs, self.tau)
        cumulated_entropies = optax.incremental_update(entropies, cumulated_entropies, self.tau)

        return (
            critic_params,
            critic_target_params,
            actor_params,
            log_ent_coef,
            critic_opt_state,
            actor_opt_state,
            entropy_opt_state,
            cumulated_critic_losses,
            cumulated_unsupported_probs,
            cumulated_entropies,
            (critic_loss, actor_loss, entropy_loss)
        )

    def entropy_loss(self, log_ent_coef, entropy):
        return log_ent_coef * (entropy - self.target_entropy)

    def critic_loss_on_batch(self, critic_params, critic_target_params, actor_params, log_ent_coef, samples, keys):
        full_target_params = build_target(critic_params, critic_target_params)
        losses, cross_entropy_losses, unsupported_probs, entropies = jax.vmap(
            jax.vmap(self.critic_loss, in_axes=(None, None, None, None, 0, 0)), in_axes=(0, 0, None, None, None, None))(
            critic_params, full_target_params, actor_params, log_ent_coef, samples, keys
        )
        return losses.mean(axis=1).sum(axis=0), (cross_entropy_losses.mean(axis=1), unsupported_probs.mean(axis=1), entropies.mean(axis=1))

    def critic_loss(self, critic_params, critic_target_params, actor_params, log_ent_coef, sample: ReplayElement, key):
        next_action, next_log_prob = self.actor.apply(actor_params, sample.next_state, noise_key=key)
        next_q_double = self.get_mean_q(critic_target_params, sample.next_state, next_action)
        next_q = jnp.min(next_q_double, axis=0)
        target = (sample.reward + (1 - sample.is_terminal) * (self.gamma ** self.update_horizon)
                  * (next_q - jnp.exp(log_ent_coef) * next_log_prob))
        q_logits_double = jax.vmap(self.critic.apply, in_axes=(0, None, None))(critic_params, sample.state, sample.action)
        projected_target, unsupported_prob = self.project_target_on_support(target)
        projected_target_double = jnp.tile(projected_target, (2, 1))

        cross_entropy_double = optax.softmax_cross_entropy(q_logits_double, projected_target_double)
        log_probs = jnp.log(jnp.maximum(projected_target_double, 1e-5))
        entropy = -jnp.sum(projected_target * jax.lax.stop_gradient(log_probs), axis=1)
        return jnp.mean(cross_entropy_double - entropy), cross_entropy_double.mean(), unsupported_prob, entropy.mean()

    def project_target_on_support(self, target: jax.Array) -> tuple[Array, Array]:
        erf_support = jax.scipy.special.erf((self.support - target) / (jnp.sqrt(2) * self.sigma))
        return (
            (erf_support[1:] - erf_support[:-1]) / (erf_support[-1] - erf_support[0] + 1e-6),
            erf_support[0] / 2 + 1 - erf_support[-1] / 2,
        )

    def get_mean_q(self, critic_params, state, action):
        q_logits_double = jax.vmap(self.critic.apply, in_axes=(0, None, None))(critic_params, state, action)
        return jax.nn.softmax(q_logits_double) @ self.bin_centers

    def actor_loss_on_batch(self, actor_params, critic_params, log_ent_coef, samples, keys):
        losses, entropies = jax.vmap(self.actor_loss, in_axes=(None, None, None, 0, 0))(
            actor_params, critic_params, log_ent_coef, samples, keys
        )
        return losses.mean(), entropies.mean()

    def actor_loss(self, actor_params, critic_params, log_ent_coef, sample: ReplayElement, key):
        action, log_prob = self.actor.apply(actor_params, sample.state, noise_key=key)
        q_value_double = self.get_mean_q(critic_params, sample.state, action)
        q_value = jnp.min(q_value_double, axis=0)
        return jnp.exp(log_ent_coef) * log_prob - q_value, -log_prob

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
