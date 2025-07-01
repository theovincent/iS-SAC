from __future__ import annotations

from typing import Tuple

import flax.linen as nn
import jax.numpy as jnp
import jax

from slimsac.networks.architectures.utils import OptionalBatchNorm


def independent_orthogonal(gain=1.0):
    def init(key, shape, dtype=jnp.float32):
        in_dim, out_dim = shape[-2], shape[-1]
        subkeys = jax.random.split(key, out_dim)
        mats = [nn.initializers.orthogonal(gain)(k, (in_dim, 1), dtype) for k in subkeys]
        return jnp.concatenate(mats, axis=-1)

    return init


class SimbaCriticNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    observation_dim: int
    expansion: int = 4

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> jnp.ndarray:
        x = jnp.squeeze(observations, -1)
        x = RSObservationNorm()(x)
        x = jnp.concatenate((x, actions), axis=-1)

        x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)
        x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)

        for _ in range(self.num_blocks):
            res = x
            x = nn.LayerNorm()(x)
            x = nn.Dense(self.hidden_dim * self.expansion, kernel_init=nn.initializers.he_normal())(x)
            x = nn.relu(x)
            x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)
            x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
            x = res + x
        x = nn.LayerNorm()(x)

        x = nn.Dense(self.n_heads, kernel_init=independent_orthogonal(1.0))(x)
        return x


class SimbaActorNet(nn.Module):
    action_dim: int
    hidden_dim: int = 128
    num_blocks: int = 1
    log_std_min: float = -20
    log_std_max: float = 2
    expansion: int = 4

    @nn.compact
    def __call__(self, observations: jnp.ndarray, noise_key=None) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.squeeze(observations, -1)
        x = RSObservationNorm()(x)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)

        for _ in range(self.num_blocks):
            res = x
            x = nn.LayerNorm()(x)
            x = nn.Dense(self.hidden_dim * self.expansion, kernel_init=nn.initializers.he_normal())(x)
            x = nn.relu(x)
            x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
            x = res + x
        x = nn.LayerNorm()(x)

        mean = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)
        log_std = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
        std = jnp.exp(log_std)

        if noise_key is None:
            pre_tanh = mean  # deterministic
        else:
            noise = jax.random.normal(noise_key, shape=(self.action_dim,))
            pre_tanh = mean + std * noise

        action = jnp.tanh(pre_tanh)

        # Gaussian log-prob
        log_prob = -0.5 * (((pre_tanh - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi))
        log_prob = jnp.sum(log_prob, axis=-1)

        # Tanh correction
        log_prob -= jnp.sum(2.0 * (jnp.log(2.0) - pre_tanh - nn.softplus(-2.0 * pre_tanh)), axis=-1)

        return action, log_prob


class RSObservationNorm(nn.Module):

    @nn.compact
    def __call__(self, x) -> Tuple[jnp.ndarray, jnp.ndarray]:
        mean = self.variable("running_stats", "mean", lambda: jnp.zeros((x.shape[-1],), dtype=jnp.float32))
        var = self.variable("running_stats", "var", lambda: jnp.ones((x.shape[-1],), dtype=jnp.float32))
        count = self.variable("running_stats", "count", lambda: jnp.array(0.0, dtype=jnp.float32))

        mean = jax.lax.stop_gradient(mean.value)
        var = jax.lax.stop_gradient(var.value) + 1e-8
        x = (x - mean) / jnp.sqrt(var)
        return x
