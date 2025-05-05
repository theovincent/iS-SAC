from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp


class ExpCriticNet(nn.Module):
    features: Sequence[int]
    n_heads: int = 1
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        x = jnp.squeeze(x)
        x = jnp.concatenate([x, action], -1)
        for n_units in self.features:
            x = nn.Dense(n_units)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)
        return nn.Dense(self.n_heads)(x), x
