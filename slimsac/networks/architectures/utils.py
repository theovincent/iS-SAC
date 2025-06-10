import flax.linen as nn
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
