from __future__ import annotations

from typing import Tuple

import flax.linen as nn
import jax.numpy as jnp
import jax

from slimsac.networks.architectures.utils import OptionalBatchNorm, l2normalize


def independent_orthogonal(block_size: int = 1, gain: float = 1.0, column_axis: int = -1):
    def init(key, shape, dtype=jnp.float32):
        fan_in, fan_out = shape[-2], shape[-1]
        assert fan_out % block_size == 0
        n_blocks = fan_out // block_size

        subkeys = jax.random.split(key, n_blocks)
        blocks = [
            nn.initializers.orthogonal(gain, column_axis=column_axis)(
                k, (fan_in, block_size), dtype
            )
            for k in subkeys
        ]
        return jnp.concatenate(blocks, axis=-1)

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

        x = nn.Dense(self.n_heads, kernel_init=independent_orthogonal())(x)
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


class HyperDense(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, x):
        return nn.Dense(
            name="hyper_dense",
            features=self.hidden_dim,
            kernel_init=nn.initializers.orthogonal(scale=1.0, column_axis=0),
            use_bias=False,
        )(x)


class Scaler(nn.Module):
    dim: int
    init: float = 1.0
    scale: float = 1.0

    @nn.compact
    def __call__(self, x):
        scaler = self.param("scaler", nn.initializers.constant(1.0 * self.scale), self.dim)
        return scaler * self.init / self.scale * x


class SimbaV2CriticNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    observation_dim: int
    c_shift: float = 3.0
    num_bins: int = 101
    normalized_g_max: float = 5.0
    expansion: int = 4

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
        rewards: jnp.ndarray = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        # scaler values
        scaler_init = jnp.sqrt(2 / self.hidden_dim)
        scaler_scale = jnp.sqrt(2 / self.hidden_dim)
        alpha_init = 1 / (self.num_blocks + 1)
        alpha_scale = 1 / jnp.sqrt(self.hidden_dim)
        # bin values
        bin_values = jnp.linspace(start=-self.normalized_g_max, stop=self.normalized_g_max, num=self.num_bins)
        bin_values = bin_values.reshape(1, -1)

        # beginning of call
        x = jnp.squeeze(observations, -1)
        x = RSObservationNorm()(x)
        x = jnp.concatenate((x, actions), axis=-1)
        x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)

        # embedder
        new_axis = jnp.ones((x.shape[:-1] + (1,))) * self.c_shift
        x = jnp.concatenate([x, new_axis], axis=-1)
        x = l2normalize(x)
        x = HyperDense(self.hidden_dim)(x)
        x = Scaler(self.hidden_dim, scaler_init, scaler_scale)(x)
        x = l2normalize(x)

        x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)

        # encoder
        for _ in range(self.num_blocks):
            res = x
            x = HyperDense(self.hidden_dim * self.expansion)(x)
            x = Scaler(
                self.hidden_dim * self.expansion,
                scaler_init / jnp.sqrt(self.expansion),
                scaler_scale / jnp.sqrt(self.expansion),
            )(x)
            x = nn.relu(x) + 1e-8
            x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)
            x = HyperDense(self.hidden_dim)(x)
            x = l2normalize(x)
            x = res + Scaler(self.hidden_dim, alpha_init, alpha_scale)(x - res)
            x = l2normalize(x)

        x = OptionalBatchNorm(self.batch_norm_mode)(x, use_running_average)

        # predictor
        x = HyperDense(self.hidden_dim)(x)
        x = Scaler(self.hidden_dim)(x)
        x = nn.Dense(
            name="hyper_dense",
            features=self.num_bins * self.n_heads,
            kernel_init=independent_orthogonal(self.num_bins, 1.0, 0),
            use_bias=False,
        )(x)
        x = x + self.param("value_bias", nn.initializers.zeros, (self.num_bins * self.n_heads,))
        x = x.reshape(x.shape[:-1] + (self.num_bins, self.n_heads))

        log_prob = nn.log_softmax(x, axis=1)
        x = jnp.sum(jnp.exp(log_prob) * bin_values[..., None].repeat(self.n_heads, axis=-1), axis=1)
        if rewards is not None:
            rewards = RSRewardNorm(self.normalized_g_max)(rewards)

        return x, log_prob, rewards


class SimbaV2ActorNet(nn.Module):
    action_dim: int
    hidden_dim: int = 128
    num_blocks: int = 1
    c_shift: float = 3.0
    log_std_min: float = -20
    log_std_max: float = 2
    expansion: int = 4

    @nn.compact
    def __call__(self, observations: jnp.ndarray, noise_key=None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        # scaler values
        scaler_init = jnp.sqrt(2 / self.hidden_dim)
        scaler_scale = jnp.sqrt(2 / self.hidden_dim)
        alpha_init = 1 / (self.num_blocks + 1)
        alpha_scale = 1 / jnp.sqrt(self.hidden_dim)

        # beginning of call
        x = jnp.squeeze(observations, -1)
        x = RSObservationNorm()(x)

        # embedder
        new_axis = jnp.ones((x.shape[:-1] + (1,))) * self.c_shift
        x = jnp.concatenate([x, new_axis], axis=-1)
        x = l2normalize(x)
        x = HyperDense(self.hidden_dim)(x)
        x = Scaler(self.hidden_dim, scaler_init, scaler_scale)(x)
        x = l2normalize(x)

        # encoder
        for _ in range(self.num_blocks):
            res = x
            x = HyperDense(self.hidden_dim * self.expansion)(x)
            x = Scaler(
                self.hidden_dim * self.expansion,
                scaler_init / jnp.sqrt(self.expansion),
                scaler_scale / jnp.sqrt(self.expansion),
            )(x)
            x = nn.relu(x) + 1e-8
            x = HyperDense(self.hidden_dim)(x)
            x = l2normalize(x)
            x = res + Scaler(self.hidden_dim, alpha_init, alpha_scale)(x - res)
            x = l2normalize(x)

        # predictor
        mean = HyperDense(self.hidden_dim)(x)
        mean = Scaler(self.hidden_dim)(mean)
        mean = HyperDense(self.action_dim)(mean)
        mean = mean + self.param("mean_bias", nn.initializers.zeros, (self.action_dim,))

        log_std = HyperDense(self.hidden_dim)(x)
        log_std = Scaler(self.hidden_dim)(log_std)
        log_std = HyperDense(self.action_dim)(log_std)
        log_std = log_std + self.param("std_bias", nn.initializers.zeros, (self.action_dim,))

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


class RSRewardNorm(nn.Module):
    normalized_g_max: float = 5.0

    @nn.compact
    def __call__(self, x) -> Tuple[jnp.ndarray, jnp.ndarray]:
        mean = self.variable("running_stats", "mean", lambda: jnp.zeros((x.shape[-1],), dtype=jnp.float32))
        var = self.variable("running_stats", "var", lambda: jnp.ones((x.shape[-1],), dtype=jnp.float32))
        count = self.variable("running_stats", "count", lambda: jnp.array(0.0, dtype=jnp.float32))
        current_return_max = self.variable(
            "running_stats", "current_return_max", lambda: jnp.array(0.0, dtype=jnp.float32)
        )

        var = jax.lax.stop_gradient(var.value) + 1e-8
        min_required_denominator = current_return_max.value / self.normalized_g_max
        denominator = jnp.maximum(jnp.sqrt(var), min_required_denominator)
        return x / denominator
