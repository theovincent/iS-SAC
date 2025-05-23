from __future__ import annotations

from typing import Tuple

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
)


def normalize_obs(x, obs_norm, update_stats):
    obs_mean, obs_var = obs_norm(x, update_stats=update_stats)
    return (x - obs_mean) / jnp.sqrt(obs_var + 1e-8)


def normalize_rewards(rewards, r_norm, dones, gamma, G, G_r_max, normalized_g_max, update_stats):
    if update_stats:
        G.value = jnp.mean(gamma * (1 - dones) * G.value + rewards)[..., None]
        G_r_max.value = jnp.maximum(G_r_max.value, jnp.max(jnp.abs(G.value)))
    _, r_var = r_norm(G.value, update_stats=update_stats)
    if rewards is not None:
        var_denominator = jnp.sqrt(r_var + 1e-8)
        min_required_denominator = G_r_max.value / normalized_g_max
        denominator = jnp.maximum(var_denominator, min_required_denominator)
        return rewards / denominator

    return rewards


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
        rewards: jnp.array,
        dones: jnp.array,
        use_running_average=False,
        update_stats=False,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm, update_stats)
        x = jnp.concatenate((x, actions), axis=1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x = self.predictor(x)
        return x, rewards


class SimbaV2Critic(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    gamma: float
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
        rewards: jnp.array,
        dones: jnp.array,
        use_running_average=False,
        update_stats=False,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm, update_stats)
        rewards = normalize_rewards(
            rewards, self.r_norm, dones, self.gamma, self.G, self.G_r_max, self.normalized_g_max, update_stats
        )
        x = jnp.concatenate((x, actions), axis=1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.encoder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x = self.predictor(x)
        return x, rewards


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


def update_mutable_params(params, mutable_stats):
    return {k: mutable_stats[k] if k in mutable_stats else v for k, v in params.items()}
