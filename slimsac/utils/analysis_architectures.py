from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp

from slimsac.algorithms.architectures.simbav1 import RSObservationNorm


class CriticAnalysisNet(nn.Module):
    features: Sequence[int]
    layer_norm: bool
    batch_norm: bool
    n_heads: int = 1

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, use_running_average=False):
        score_neurons = []
        x = jnp.squeeze(state)
        x = jnp.concatenate([x, action.astype(jnp.float32)], -1)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)

        for n_units in self.features:
            x = nn.Dense(n_units)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)
            score_neurons.append(x.sum(axis=0))
            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
        return x, score_neurons


class SimbaV1CriticAnalysisNet(nn.Module):
    hidden_dim = 512
    batch_norm: bool
    n_heads: int = 1

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, use_running_average=False):
        score_neurons = []
        x = RSObservationNorm()(jnp.squeeze(state))
        x = jnp.concatenate([x, action], -1)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)

        for _ in range(2):
            res = x
            x = nn.LayerNorm()(x)
            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
            x = nn.Dense(self.hidden_dim * 4, kernel_init=nn.initializers.he_normal())(x)
            x = nn.relu(x)
            score_neurons.append(x.sum(axis=0))
            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
            x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
            x = res + x

        x = nn.LayerNorm()(x)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        return x, score_neurons


class SimbaV2CriticAnalysisNet(nn.Module):
    hidden_dim = 512
    batch_norm: bool
    n_heads: int = 1
    n_bins = 101
    bins = jnp.linspace(-5, 5, 101, dtype=jnp.float32)

    def setup(self):
        self.mean = self.variable("running_reward_stats", "mean", lambda: jnp.array(0.0, dtype=jnp.float64))
        self.var = self.variable("running_reward_stats", "var", lambda: jnp.array(1.0, dtype=jnp.float64))
        self.count = self.variable("running_reward_stats", "count", lambda: jnp.array(1.0, dtype=jnp.float64))
        self.g = self.variable("running_reward_stats", "G", lambda: jnp.array(0.0, dtype=jnp.float64))
        self.g_max = self.variable("running_reward_stats", "G_max", lambda: jnp.array(0.0, dtype=jnp.float64))

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, use_running_average=False):
        score_neurons = []
        x = RSObservationNorm()(jnp.squeeze(state))
        x = jnp.concatenate([x, action.astype(jnp.float32)], -1)

        # -- Embedder -- #
        # Shift: (x.shape[:-1] + (1,)) = (batch_size, 1) OR (1,)
        x = jnp.append(x, jnp.ones((x.shape[:-1] + (1,)), dtype=jnp.float32) * 3.0, axis=-1)
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        scaler = self.param(
            "scaler_embedder",
            nn.initializers.constant(jnp.sqrt(2 / self.hidden_dim), dtype=jnp.float32),
            self.hidden_dim,
        )
        x = scaler * x
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        # -- Encoder -- #
        for idx_block in range(2):
            res = x

            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
            x = nn.Dense(
                features=self.hidden_dim * 4, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
            )(x)
            scaler = self.param(
                f"scaler_{idx_block}",
                nn.initializers.constant(jnp.sqrt(2 / (self.hidden_dim * 4)), dtype=jnp.float32),
                self.hidden_dim * 4,
            )
            x = scaler * x
            x = nn.relu(x)
            score_neurons.append(x.sum(axis=0))
            x = x + 1e-8
            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
            x = nn.Dense(
                features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
            )(x)
            x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

            scaler = self.param(
                f"scaler_interp_{idx_block}",
                nn.initializers.constant(1 / jnp.sqrt(self.hidden_dim), dtype=jnp.float32),
                self.hidden_dim,
            )
            scale = (1 / 3) / (1 / jnp.sqrt(self.hidden_dim))
            x = res + scale * scaler * (x - res)
            x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        # -- Predictor -- #
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        scaler = self.param("scaler_predictor", nn.initializers.constant(1.0, dtype=jnp.float32), self.hidden_dim)
        x = scaler * x
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        return x, score_neurons
