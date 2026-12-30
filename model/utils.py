import math
from collections.abc import Iterable
from itertools import repeat
import torch.nn.functional as F
import torch
from torch import nn


def default_initialize(x, scale=1.):
    """
    PyTorch Xavier uniform initialization: w ~ Uniform(-a, a), where a = gain * (6 / (fan_in + fan_out)) ** .5
    TensorFlow Variance-Scaling initialization (mode="fan_avg", distribution="uniform"):
    w ~ Uniform(-a, a), where a = (6 * scale / (fan_in + fan_out)) ** .5
    Therefore, gain = scale ** .5
    """
    return nn.init.xavier_uniform_(x, gain=math.sqrt(scale or 1e-10))


def n_tuple(n, name="parse"):
    def parse(x):
        if isinstance(x, Iterable):
            return tuple(x)
        else:
            return tuple(repeat(x, n))
    parse.__name__ = name
    return parse
pair = n_tuple(2, "pair")


@torch.jit.script
def get_timestep_embedding(timesteps, embed_dim: int, dtype: torch.dtype = torch.float32):
    """
    Adapted from fairseq/fairseq/modules/sinusoidal_positional_embedding.py
    The implementation is slightly different from the decription in Section 3.5 of [1]
    [1] Vaswani, Ashish, et al. "Attention is all you need."
     Advances in neural information processing systems 30 (2017).
    """
    half_dim = embed_dim // 2
    embed = math.log(10000) / (half_dim - 1)
    embed = torch.exp(-torch.arange(half_dim, dtype=dtype, device=timesteps.device) * embed)
    embed = torch.outer(timesteps.ravel().to(dtype), embed)
    embed = torch.cat([torch.sin(embed), torch.cos(embed)], dim=1)
    if embed_dim % 2 == 1:
        embed = F.pad(embed, [0, 1])  # padding the last dimension
    assert embed.dtype == dtype
    return embed


def gamma_fn(tensor):
    return torch.exp(torch.special.gammaln(tensor))


def generalized_gaussian_noise(x, p=2., mu=0., sigma=1., device=torch.device('cpu'), generator=None):
    shape = x.shape if isinstance(x, torch.Tensor) else x
    device = x.device if isinstance(x, torch.Tensor) else device
    with torch.random.fork_rng(enabled=generator is not None):
        if generator is not None:
            torch.manual_seed(1234)
        noise = 2. * torch.rand(shape, device=device, generator=generator) - 1.
        p = torch.as_tensor(p, dtype=torch.float32, device=device)
        gamma = torch.distributions.Gamma(1. + 1. / p, 2. ** (-p / 2.), validate_args=False).sample(shape)
        deta = sigma * p ** (1. / p) * gamma ** (1. / p) / math.sqrt(2.)
        noise = mu + deta * noise
    return noise


def flat_mean(x, start_dim=1):
    reduce_dim = [i for i in range(start_dim, x.ndim)]
    return torch.mean(x, dim=reduce_dim)