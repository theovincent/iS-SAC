import flax.linen as nn
import jax.numpy as jnp
import re
import jax
from slimsac.networks.architectures.batch_renorm import BatchRenorm


class OptionalBatchNorm(nn.Module):
    batch_norm_mode: str

    @nn.compact
    def __call__(self, x, use_running_average: bool):
        if "brn" in self.batch_norm_mode:
            return BatchRenorm(use_running_average=use_running_average)(x)
        elif "bn" in self.batch_norm_mode:
            return nn.BatchNorm(use_running_average=use_running_average)(x)
        else:
            return x


class OptionalLayerNorm(nn.Module):
    layer_norm: str

    @nn.compact
    def __call__(self, x):
        if self.layer_norm:
            return nn.LayerNorm()(x)
        else:
            return x


def update_mutable_params(params, mutable_stats):
    return {k: mutable_stats[k] if k in mutable_stats else v for k, v in params.items()}


def l2normalize(x: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    l2norm = jnp.linalg.norm(x, ord=2, axis=axis, keepdims=True)
    return x / jnp.maximum(l2norm, 1e-8)


def l2normalize_layer(tree):
    if len(tree["kernel"].shape) == 2:
        axis = 0
    elif len(tree["kernel"].shape) == 3 or len(tree["kernel"].shape) == 4:
        axis = 1
    else:
        raise ValueError
    return jax.tree.map(f=lambda x: l2normalize(x, axis=axis), tree=tree)


def tree_map_until_match(f, tree, target_re, *rest, keep_structure=True, keep_values=False):
    if not isinstance(tree, dict):
        return tree if keep_values else None

    ret_tree = {}
    for k, v in tree.items():
        v_rest = [r[k] for r in rest]
        if re.fullmatch(target_re, k):
            ret_tree[k] = f(v, *v_rest)
        else:
            subtree = tree_map_until_match(
                f, v, target_re, *v_rest, keep_structure=keep_structure, keep_values=keep_values
            )
            if keep_structure or subtree:
                ret_tree[k] = subtree

    return ret_tree


def normalize_params(params):
    return tree_map_until_match(
        f=lambda x: l2normalize_layer(x), tree=params, target_re="hyper_dense", keep_values=True
    )
