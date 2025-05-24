from __future__ import annotations

from typing import Tuple, Dict, Any

import flax.linen as nn
import jax.numpy as jnp
import jax

from slimsac.networks.architectures.batch_renorm import BatchRenorm
from slimsac.networks.architectures.simba_utils import (
    PreLNResidualBlock,
    LinearCritic,
    HyperEmbedder,
    HyperLERPBlock,
    HyperCategoricalValue,
    tree_map_until_match,
    l2normalize_layer,
)


def normalize_obs(x, obs_norm):
    obs_mean, obs_var = obs_norm(x)
    return (x - obs_mean) / jnp.sqrt(obs_var + 1e-8)


def normalize_rewards(rewards, r_norm, G, G_r_max, normalized_g_max):
    _, r_var = r_norm(G)
    var_denominator = jnp.sqrt(r_var + 1e-8)
    min_required_denominator = G_r_max / normalized_g_max
    denominator = jnp.maximum(var_denominator, min_required_denominator)
    return rewards / denominator


def update_mutable_params(params, mutable_stats):
    return {k: mutable_stats[k] if k in mutable_stats else v for k, v in params.items()}


class SimbaCriticNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")

    def setup(self):
        # taken from SimBaV2
        self.embedder = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))
        self.encoder = nn.Sequential(
            [
                *[PreLNResidualBlock(hidden_dim=self.hidden_dim) for _ in range(self.num_blocks)],
                nn.LayerNorm(),
            ]
        )
        self.predictor = LinearCritic(self.n_heads)

        # own additions
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm
        else:
            BN = lambda: lambda x, **kwargs: x

        self.batch_norm_1 = BN()
        self.batch_norm_2 = BN()
        self.obs_norm = RSNorm()

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm)
        x = jnp.concatenate((x, actions), axis=-1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x = self.predictor(x)
        return x, {}

    def after_critic_update(self, critic_params):
        return critic_params

    def update_stats(self, obs, reward, episode_end, gamma):
        self.obs_norm(obs[None, :], update_stats=True)


class SimbaV2Critic(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    c_shift: float = 3.0
    num_bins: int = 101
    normalized_g_max: float = 5.0

    def setup(self):
        # taken from SimBaV2
        scaler_init = jnp.sqrt(2 / self.hidden_dim)
        scaler_scale = jnp.sqrt(2 / self.hidden_dim)
        alpha_init = 1 / (self.num_blocks + 1)
        alpha_scale = 1 / jnp.sqrt(self.hidden_dim)

        self.embedder = HyperEmbedder(
            hidden_dim=self.hidden_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=self.c_shift,
        )
        self.encoder = nn.Sequential(
            [
                HyperLERPBlock(
                    hidden_dim=self.hidden_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                )
                for _ in range(self.num_blocks)
            ]
        )

        self.predictor = HyperCategoricalValue(
            hidden_dim=self.hidden_dim,
            num_bins=self.num_bins,
            min_v=-self.normalized_g_max,
            max_v=self.normalized_g_max,
            scaler_init=1.0,
            scaler_scale=1.0,
        )

        # own additions
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm
        else:
            BN = lambda: lambda x, **kwargs: x

        self.batch_norm_1 = BN()
        self.batch_norm_2 = BN()
        self.obs_norm = RSNorm()
        self.r_norm = RSNorm()

        self.G = self.variable("reward_stats", "G", lambda: jnp.zeros((1,), dtype=jnp.float32))
        self.G_r_max = self.variable("reward_stats", "G_r_max", lambda: jnp.array(0.0, dtype=jnp.float32))

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        if self.is_initializing():
            dummy = jnp.zeros((1,), dtype=observations.dtype)
            self.r_norm(dummy, update_stats=False)

        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm)
        x = jnp.concatenate((x, actions), axis=-1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x, info = self.predictor(x)
        return x, info

    def after_critic_update(self, critic_params):
        new_params = tree_map_until_match(
            f=lambda x: l2normalize_layer(x), tree=critic_params, target_re="hyper_dense", keep_values=True
        )
        return new_params

    def update_stats(self, obs, reward, episode_end, gamma):
        self.obs_norm(obs[None, :], update_stats=True)
        self.G.value = gamma * (1 - episode_end) * self.G.value + reward
        self.G_r_max.value = jnp.maximum(self.G_r_max.value, jnp.max(jnp.abs(self.G.value)))
        self.r_norm(self.G.value, update_stats=True)

    def loss(self, reward_stats, pred_log_probs, target_log_probs, reward, done, actor_entropy, gamma):
        reward = normalize_rewards(
            reward,
            self.r_norm,
            reward_stats["G"],
            reward_stats["G_r_max"],
            self.normalized_g_max,
        )

        min_v = -self.normalized_g_max
        max_v = self.normalized_g_max
        reward = reward.reshape(-1, 1)
        done = done.reshape(-1, 1)
        actor_entropy = actor_entropy.reshape(-1, 1)

        bin_values = jnp.linspace(start=min_v, stop=max_v, num=self.num_bins).reshape(1, -1)
        target_bin_values = reward + gamma * (bin_values - actor_entropy) * (1.0 - done)
        target_bin_values = jnp.clip(target_bin_values, min_v, max_v)  # (B, num_bins)

        # update indices
        b = (target_bin_values - min_v) / ((max_v - min_v) / (self.num_bins - 1))
        l = jnp.floor(b)
        l_mask = jax.nn.one_hot(l.reshape(-1), self.num_bins).reshape((-1, self.num_bins, self.num_bins))
        u = jnp.ceil(b)
        u_mask = jax.nn.one_hot(u.reshape(-1), self.num_bins).reshape((-1, self.num_bins, self.num_bins))

        # target label
        _target_probs = jnp.exp(target_log_probs)
        m_l = (_target_probs * (u + (l == u).astype(jnp.float32) - b)).reshape(-1, self.num_bins, 1)
        m_u = (_target_probs * (b - l)).reshape((-1, self.num_bins, 1))
        target_probs = jax.lax.stop_gradient(jnp.sum(m_l * l_mask + m_u * u_mask, axis=1))

        # cross entropy loss
        loss = -jnp.mean(jnp.sum(target_probs * pred_log_probs, axis=1))
        return loss


class RSNorm(nn.Module):

    @nn.compact
    def __call__(self, x: jnp.ndarray, update_stats=False) -> Tuple[jnp.ndarray, jnp.ndarray]:
        feature_dim = x.shape[-1]

        mean = self.variable("running_stats", "mean", lambda: jnp.zeros((feature_dim,), dtype=x.dtype))
        var = self.variable("running_stats", "var", lambda: jnp.ones((feature_dim,), dtype=x.dtype))
        count = self.variable("running_stats", "count", lambda: jnp.array(0.0, dtype=jnp.float32))

        if update_stats:
            batch_mean = jnp.mean(x, 0)
            batch_var = jnp.var(x, 0)
            batch_count = x.shape[0]

            delta = batch_mean - mean.value
            tot_count = count.value + batch_count
            m2 = var.value * count.value + batch_var * batch_count + delta**2 * count.value * batch_count / tot_count

            var.value = m2 / tot_count
            count.value = tot_count
            mean.value = mean.value + delta * batch_count / tot_count

        return jax.lax.stop_gradient(mean.value), jax.lax.stop_gradient(var.value)
