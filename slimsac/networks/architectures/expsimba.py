from __future__ import annotations
from typing import Any
import flax.linen as nn
import jax.numpy as jnp

from slimsac.networks.architectures.simba import orthogonal_init, ResidualBlock


class ExpSimBaCriticNet(nn.Module):
    hidden_dim: int = 512
    num_blocks: int = 2
    eps: float = 1e-8
    n_heads: int = 1
    layer_norm: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        x = jnp.squeeze(x)

        mean = self.param("rs_mean", lambda _, s: jnp.zeros(s, x.dtype), (x.shape[-1],))
        var = self.param("rs_var", lambda _, s: jnp.ones(s, x.dtype), (x.shape[-1],))
        count = self.param("rs_count", lambda *_: jnp.array(0.0, dtype=self.dtype))

        normalized_x = (x - mean) / jnp.sqrt(var + self.eps)
        x = jnp.concatenate([normalized_x, action], -1)

        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x)
        for _ in range(self.num_blocks):
            x = ResidualBlock(self.hidden_dim, dtype=self.dtype)(x)

        x = nn.LayerNorm(dtype=self.dtype)(x)
        return nn.Dense(self.n_heads, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x), x
