from __future__ import annotations
import flax.linen as nn
import jax.numpy as jnp
import re
import jax
from tensorflow_probability.substrates import jax as tfp
tfd = tfp.distributions
tfb = tfp.bijectors


def l2normalize(
    x: jnp.ndarray,
    axis: int,
) -> jnp.ndarray:
    l2norm = jnp.linalg.norm(x, ord=2, axis=axis, keepdims=True)
    x = x / jnp.maximum(l2norm, 1e-8)

    return x


def l2normalize_layer(tree):
    """
    apply l2-normalization to the all leaf nodes
    """
    if len(tree["kernel"].shape) == 2:
        axis = 0
    elif len(tree["kernel"].shape) == 3 or len(tree["kernel"].shape) == 4:
        axis = 1
    else:
        raise ValueError
    return jax.tree.map(f=lambda x: l2normalize(x, axis=axis), tree=tree)


def tree_map_until_match(f, tree, target_re, *rest, keep_structure=True, keep_values=False):
    """
    Similar to `jax.tree_util.tree_map_with_path`, but `is_leaf` is a regex condition.
    args:
        f: A function to map the discovered nodes (i.e., dict key matches `target_re`).
           Inputs to f will be (1) the discovered node and (2) the corresponding nodes in `*rest``.
        target_re: A regex string condition that triggers `f`.
        tree: A pytree to be searched by `target_re` and mapped by `f`.
        *rest: List of pytrees that are at least 'almost' identical structure to `tree`.
               'Almost', since the substructure of matching nodes don't have to be identical.
               i.e., The tree structure of `tree` and `*rest` should be identical only up to the matching nodes.
        keep_structure: If false, the returned tree will only contain subtrees that lead to the matching nodes.
        keep_values: If false, unmatched leaves will become `None`. Assumes `keep_structure=True`.
    """

    if not isinstance(tree, dict):
        return tree if keep_values else None

    ret_tree = {}
    for k, v in tree.items():
        v_rest = [r[k] for r in rest]
        if re.fullmatch(target_re, k):
            ret_tree[k] = f(v, *v_rest)
        else:
            subtree = tree_map_until_match(
                f,
                v,
                target_re,
                *v_rest,
                keep_structure=keep_structure,
                keep_values=keep_values,
            )
            if keep_structure or subtree:
                ret_tree[k] = subtree

    return ret_tree


class PreLNResidualBlock(nn.Module):
    hidden_dim: int
    expansion: int = 4

    def setup(self):
        self.pre_ln = nn.LayerNorm()
        self.w1 = nn.Dense(self.hidden_dim * self.expansion, kernel_init=nn.initializers.he_normal())
        self.w2 = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        res = x
        x = self.pre_ln(x)
        x = self.w1(x)
        x = nn.relu(x)
        x = self.w2(x)
        return res + x


class LinearCritic(nn.Module):
    def setup(self):
        self.w = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        value = self.w(x).squeeze(-1)
        info = {}
        return value, info


class HyperDense(nn.Module):
    hidden_dim: int

    def setup(self):
        self.w = nn.Dense(
            name="hyper_dense",
            features=self.hidden_dim,
            kernel_init=nn.initializers.orthogonal(scale=1.0, column_axis=0),
            use_bias=False,  # important!
        )

    def __call__(self, x):
        return self.w(x)


class Scaler(nn.Module):
    dim: int
    init: float = 1.0
    scale: float = 1.0

    def setup(self):
        self.scaler = self.param(
            "scaler",
            nn.initializers.constant(1.0 * self.scale),
            self.dim,
        )
        self.forward_scaler = self.init / self.scale

    def __call__(self, x):
        return self.scaler * self.forward_scaler * x


class HyperEmbedder(nn.Module):
    hidden_dim: int
    scaler_init: float
    scaler_scale: float
    c_shift: float

    def setup(self):
        self.w = HyperDense(self.hidden_dim)
        self.scaler = Scaler(self.hidden_dim, self.scaler_init, self.scaler_scale)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        new_axis = jnp.ones((x.shape[:-1] + (1,))) * self.c_shift
        x = jnp.concatenate([x, new_axis], axis=-1)
        x = l2normalize(x, axis=-1)
        x = self.w(x)
        x = self.scaler(x)
        x = l2normalize(x, axis=-1)

        return x


class HyperMLP(nn.Module):
    hidden_dim: int
    out_dim: int
    scaler_init: float
    scaler_scale: float
    eps: float = 1e-8

    def setup(self):
        self.w1 = HyperDense(self.hidden_dim)
        self.scaler = Scaler(self.hidden_dim, self.scaler_init, self.scaler_scale)
        self.w2 = HyperDense(self.out_dim)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = self.w1(x)
        x = self.scaler(x)
        # `eps` is required to prevent zero vector.
        x = nn.relu(x) + self.eps
        x = self.w2(x)
        x = l2normalize(x, axis=-1)
        return x


class HyperLERPBlock(nn.Module):
    hidden_dim: int
    scaler_init: float
    scaler_scale: float
    alpha_init: float
    alpha_scale: float

    expansion: int = 4

    def setup(self):
        self.mlp = HyperMLP(
            hidden_dim=self.hidden_dim * self.expansion,
            out_dim=self.hidden_dim,
            scaler_init=self.scaler_init / jnp.sqrt(self.expansion),
            scaler_scale=self.scaler_scale / jnp.sqrt(self.expansion),
        )
        self.alpha_scaler = Scaler(
            self.hidden_dim,
            init=self.alpha_init,
            scale=self.alpha_scale,
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x
        x = self.mlp(x)
        x = residual + self.alpha_scaler(x - residual)
        x = l2normalize(x, axis=-1)

        return x


class HyperCategoricalValue(nn.Module):
    hidden_dim: int
    num_bins: int
    min_v: float
    max_v: float
    scaler_init: float
    scaler_scale: float

    def setup(self):
        self.w1 = HyperDense(self.hidden_dim)
        self.scaler = Scaler(self.hidden_dim, self.scaler_init, self.scaler_scale)
        self.w2 = HyperDense(self.num_bins)
        self.bias = self.param("value_bias", nn.initializers.zeros, (self.num_bins,))
        self.bin_values = jnp.linspace(start=self.min_v, stop=self.max_v, num=self.num_bins).reshape(1, -1)

    def __call__(
        self,
        x: jnp.ndarray,
    ) -> jnp.ndarray:
        value = self.w1(x)
        value = self.scaler(value)
        value = self.w2(value) + self.bias

        # return log probability of bins
        log_prob = nn.log_softmax(value, axis=1)
        value = jnp.sum(jnp.exp(log_prob) * self.bin_values, axis=1)

        info = {"log_prob": log_prob}
        return value, info


class NormalTanhPolicy(nn.Module):
    action_dim: int
    log_std_min: float = -10.0
    log_std_max: float = 2.0

    def setup(self):
        self.mean_w = nn.Dense(
            self.action_dim, kernel_init=nn.initializers.orthogonal(1.0)
        )
        self.std_w = nn.Dense(
            self.action_dim, kernel_init=nn.initializers.orthogonal(1.0)
        )

    def __call__(
        self,
        x: jnp.ndarray,
        temperature: float = 1.0,
    ) -> tfd.Distribution:
        mean = self.mean_w(x)
        log_std = self.std_w(x)

        # normalize log-stds for stability
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1 + nn.tanh(log_std)
        )

        # N(mu, exp(log_sigma))
        dist = tfd.MultivariateNormalDiag(
            loc=mean,
            scale_diag=jnp.exp(log_std) * temperature,
        )

        # tanh(N(mu, sigma))
        dist = tfd.TransformedDistribution(distribution=dist, bijector=tfb.Tanh())

        info = {}
        return dist, info