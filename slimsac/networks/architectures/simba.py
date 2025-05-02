from __future__ import annotations
from typing import Any, Callable
import flax.linen as nn
import flax.core as fx
import jax
import jax.numpy as jnp
import optax

# Keys for RSNorm
_RUNNING_STATS_KEYS = ("rs_mean", "rs_var", "rs_count")


# Initializers
def orthogonal_init(scale: float = jnp.sqrt(2.0)):
    return nn.initializers.orthogonal(scale)


def he_normal_init():
    return nn.initializers.he_normal()


class ResidualBlock(nn.Module):
    hidden_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        x = nn.LayerNorm(dtype=self.dtype)(inputs)
        x = nn.Dense(self.hidden_dim * 4, kernel_init=he_normal_init(), dtype=self.dtype)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=he_normal_init(), dtype=self.dtype)(x)
        return inputs + x


class SimBaCriticNet(nn.Module):
    hidden_dim: int = 512
    num_blocks: int = 2
    eps: float = 1e-8
    num_q_heads: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        obs = jnp.squeeze(obs)

        mean = self.param("rs_mean", lambda _, s: jnp.zeros(s, obs.dtype), (obs.shape[-1],))
        var = self.param("rs_var", lambda _, s: jnp.ones(s, obs.dtype), (obs.shape[-1],))
        count = self.param("rs_count", lambda *_: jnp.array(1e-4, obs.dtype))

        normalized_obs = (obs - mean) / jnp.sqrt(var + self.eps)
        x = jnp.concatenate([normalized_obs, action], -1)

        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x)
        for _ in range(self.num_blocks):
            x = ResidualBlock(self.hidden_dim, dtype=self.dtype)(x)

        x = nn.LayerNorm(dtype=self.dtype)(x)
        return nn.Dense(self.num_q_heads, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x)


def update_running_stats(params: fx.FrozenDict, batch_obs: jnp.ndarray):
    """Update RSNorm using Welford's algorithm."""
    stats = params["params"]
    batch_obs = jnp.squeeze(batch_obs)

    # Compute batch mean and variance
    batch_mean = jnp.mean(batch_obs, 0)
    batch_var = jnp.var(batch_obs, 0)
    n = batch_obs.shape[0]  # batch size

    # Current (stored) running stats
    mu, var, count = stats["rs_mean"], stats["rs_var"], stats["rs_count"]

    # Difference between batch mean and current running mean
    delta = batch_mean - mu
    total_count = count + n

    # Update running mean (incremental average)
    new_mu = mu + delta * n / total_count

    # Update running variance using Welford's algorithm
    m_a = var * count  # scaled existing variance
    m_b = batch_var * n  # scaled new variance
    m2 = m_a + m_b + delta**2 * count * n / total_count  # combined second moment
    new_var = m2 / total_count

    # Store updated stats
    stats.update(
        {
            "rs_mean": new_mu,
            "rs_var": new_var,
            "rs_count": total_count,
        }
    )

    return {"params": stats}


def copy_running_stats(from_params: fx.FrozenDict, to_params: fx.FrozenDict) -> fx.FrozenDict:
    updated = to_params.copy()
    for key in _RUNNING_STATS_KEYS:
        updated["params"][key] = from_params["params"][key]
    return updated


def _is_trainable(path, leaf):
    return not path or path[-1].key not in _RUNNING_STATS_KEYS


def build_simba_optimizer(
    params: fx.FrozenDict,
    learning_rate: float | Callable[[float], float],
    base_opt_fn: Callable = optax.adam,
) -> optax.GradientTransformation:
    mask = jax.tree_util.tree_map_with_path(_is_trainable, params, is_leaf=lambda x: isinstance(x, jax.Array))
    return optax.multi_transform(
        {
            True: base_opt_fn(learning_rate),
            False: optax.set_to_zero(),
        },
        mask,
    )
