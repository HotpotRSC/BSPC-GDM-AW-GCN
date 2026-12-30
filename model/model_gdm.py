import sys
import weakref

import numpy as np
import torch.nn.functional as F
from scipy.optimize import minimize
from torch import nn
from tqdm import tqdm
from model.utils import gamma_fn, generalized_gaussian_noise, flat_mean, pair, default_initialize, get_timestep_embedding
import math
import torch


class DiffusionModel:
    def __init__(self, betas, model_var_type='fixed-large', distribution_p=2., p_rec=2.):
        self.model_var_type = model_var_type
        self.p_rec = torch.as_tensor(p_rec)
        self.p = torch.as_tensor(distribution_p)

        self.gamma = (3. * gamma_fn(1. + 1. / self.p)) / (self.p ** (2. / self.p) * gamma_fn(1. + 3. / self.p))
        self.timesteps = len(betas)

        self.betas = betas
        self.alphas = 1 - betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)
        self.alphas_bar_prev = torch.cat([torch.as_tensor([1.], dtype=torch.float32), self.alphas_bar[:-1]])

        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1. - self.alphas_bar)
        self.sqrt_recip_alphas_bar = torch.sqrt(1. / self.alphas_bar)

        self.posterior_var = betas * (1. - self.alphas_bar_prev) / (1. - self.alphas_bar)
        self.posterior_logvar = torch.log(torch.cat([self.posterior_var[[1]], self.posterior_var[1:]]))

        self.fixed_model_var, self.fixed_model_logvar = {"fixed-large": (self.betas, torch.log(torch.cat([self.posterior_var[[1]], self.betas[1:]]))),
                                                         "fixed-small": (self.posterior_var, self.posterior_logvar)
                                                         }[self.model_var_type]

    @staticmethod
    def initialize_p(dataloader, log_like_funtion, mu=None, sigma=None,  initiation_value=2.0):
        dataset = []
        for data in dataloader:
            dataset.append(data.cpu().numpy())
        dataset = np.concatenate(dataset, axis=0)

        pbar = tqdm(desc="Adapting", file=sys.stdout)
        if mu is None:
            mu = np.mean(dataset, axis=(0, 1, 2))
        if sigma is None:
            sigma = np.std(dataset, axis=(0, 1, 2))

        def callback(xk):
            pbar.update(1)

        result = minimize(lambda p: -log_like_funtion(p, dataset, mu, sigma),
                          initiation_value,
                          bounds=[(1e-10, None)],
                          callback=callback)
        p_est = result.x[0]
        return p_est

    @staticmethod
    def _extract(arr, t, x, dtype=torch.float32, device=torch.device("cpu"), ndim=4):
        if x is not None:
            dtype = x.dtype
            device = x.device
            ndim = x.ndim
        out = torch.as_tensor(arr, dtype=dtype, device=device).gather(0, t)
        return out.reshape((-1,) + (1,) * (ndim - 1))

    def q_mean_var(self, x_start, t):
        sqrt_alphas_bar_t = self._extract(self.sqrt_alphas_bar, t, x_start)
        one_minus_alphas_bar_t = self._extract(1. - self.alphas_bar, t, x_start)
        log_one_minus_alphas_bar_t = self._extract(torch.log(1. - self.alphas_bar), t, x_start)

        mean = sqrt_alphas_bar_t * x_start
        var = (1. / self.gamma) * one_minus_alphas_bar_t
        logvar = (1. / self.gamma) * log_one_minus_alphas_bar_t

        return mean, var, logvar

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = generalized_gaussian_noise(x_start, p=self.p)
        coef1 = self._extract(self.sqrt_alphas_bar, t, x_start)
        coef2 = torch.sqrt(1. / self.gamma) * self._extract(self.sqrt_one_minus_alphas_bar, t, x_start)
        return coef1 * x_start + coef2 * noise

    def q_posterior_mean_var(self, x_start, x_t, t):
        p = self.p_rec
        alphas_t = self._extract(self.alphas, t, x_start)
        sqrt_betas_t = torch.sqrt(self._extract(self.betas, t, x_start))
        sqrt_alphas_t = torch.sqrt(self._extract(self.alphas, t, x_start))
        one_minus_alphas_bar_prev = self._extract(1. - self.alphas_bar_prev, t, x_start)
        sqrt_alphas_bar_prev = torch.sqrt(self._extract(self.alphas_bar_prev, t, x_start))

        coef1 = (p - 1.) * sqrt_alphas_t * one_minus_alphas_bar_prev
        coef2 = self.gamma * (p - 1.) * sqrt_alphas_bar_prev * sqrt_betas_t ** p

        coef3 = (p - 1.) * alphas_t * one_minus_alphas_bar_prev
        coef4 = self.gamma * sqrt_betas_t ** p

        posterior_mean = (coef1 * x_t ** (p - 1.) + coef2 * x_start) / (coef3 * x_t ** (p - 2.) + coef4)
        posterior_var = self._extract(self.posterior_var, t, x_start)
        posterior_logvar = self._extract(self.posterior_logvar, t, x_start)
        return posterior_mean, posterior_var, posterior_logvar

    def _pred_x_start_from_eps(self, x_t, eps, t):
        coef1 = self._extract(self.sqrt_recip_alphas_bar, t, x_t)
        coef2 = torch.sqrt(1. / self.gamma * self._extract(1. / self.alphas_bar - 1, t, x_t))
        x_start = coef1 * x_t - coef2 * eps
        return x_start

    def p_mean_var(self, denoise_fn, x_t, t, clip_denoised, return_pred):
        B, C, H, W = x_t.shape
        out = denoise_fn(x_t, t)

        if self.model_var_type == 'learned':
            assert all(out.shape == (B, 2 * C, H, W))
            out, model_logvar = out.chunk(2, dim=1)
            model_var = torch.exp(model_logvar)
        elif self.model_var_type in ['fixed-large', 'fixed-small']:
            model_var, model_logvar = self._extract(self.fixed_model_var, t, x_t), self._extract(self.fixed_model_logvar, t, x_t)
        else:
            raise NotImplementedError(self.model_var_type)

        _clip = (lambda x: x.clip(-1, 1)) if clip_denoised else (lambda x: x)
        pred_x_start = _clip(self._pred_x_start_from_eps(x_t, out, t))
        model_mean, *_ = self.q_posterior_mean_var(pred_x_start, x_t, t)

        if return_pred:
            return model_mean, model_var, model_logvar, pred_x_start
        else:
            return model_mean, model_var, model_logvar

    def p_sample_step(self, denoise_fn, x_t, t, clip_denoised=True, return_pred=False, generator=None):
        model_mean, _, model_logvar, pred_x_start = self.p_mean_var(denoise_fn, x_t, t, clip_denoised, return_pred=True)
        noise = generalized_gaussian_noise(x_t, p=self.p, generator=generator)
        nonzero_mask = (t > 0).reshape((-1,) + (1,) * (x_t.ndim - 1)).to(x_t)

        sample = model_mean + nonzero_mask * torch.exp(0.5 * model_logvar) * noise
        return (sample, pred_x_start) if return_pred else sample

    @torch.inference_mode()
    def p_sample(self, denoise_fn, shape=None, device=torch.device('cpu'), noise=None, seed=None):
        B = (shape or noise.shape)[0]
        t = torch.empty((B,), dtype=torch.int64, device=device)
        rng = None

        if seed is not None:
            rng = torch.Generator(device=device).manual_seed(seed)
        if noise is None:
            x_t = generalized_gaussian_noise(shape, p=self.p, device=device, generator=rng)
        else:
            x_t = noise.to(device=device)

        for ti in tqdm(range(self.timesteps - 1, -1, -1), desc="Sampling", mininterval=5, file=sys.stdout):
            t.fill_(ti)
            x_t = self.p_sample_step(denoise_fn, x_t, t, generator=rng)
        return x_t

    @torch.inference_mode()
    def p_sample_progressive(self, denoise_fn, shape, device=torch.device('cpu'), noise=None, pred_freq=10, seed=None):
        B = (shape or noise.shape)[0]
        t = torch.empty((B,), dtype=torch.int64, device=device)
        rng = None

        if seed is not None:
            rng = torch.Generator(device=device).manual_seed(seed)
        if noise is None:
            x_t = generalized_gaussian_noise(shape, p=self.p, device=device, generator=rng)
        else:
            x_t = noise.to(device=device)

        L = self.timesteps // pred_freq
        preds = torch.zeros((L, B) + shape[1:], device=device)
        idx = L

        for ti in range(self.timesteps - 1, -1, -1):
            t.fill_(ti)
            x_t, pred = self.p_sample_step(denoise_fn, x_t, t, generator=rng, return_pred=True)
            if (ti + 1) % pred_freq == 0:
                idx -= 1
                preds[idx] = pred.cpu()

        return x_t.cpu(), preds

    def train_losses_mse(self, denoise_fn, x_start, t, noise=None):
        if noise is None:
            noise = generalized_gaussian_noise(x_start, p=self.p)
        x_t = self.q_sample(x_start, t, noise)

        assert self.model_var_type != 'learned'

        model_out = denoise_fn(x_t, t)
        losses = flat_mean((noise - model_out).pow(2))
        return losses


class Linear(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            bias=True,
            init_scale=1.
    ):
        super(Linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features, ), dtype=torch.float32))
        else:
            self.register_parameter('bias', None)
        self.init_scale = init_scale
        self.reset_parameters()

    def reset_parameters(self):
        default_initialize(self.weight, scale=self.init_scale)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input):
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None)


class Conv2d(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=True,
            padding_mode="zeros",
            init_scale=1.
    ):
        super(Conv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size = pair(kernel_size)
        self.weight = nn.Parameter(
            torch.empty((
                out_channels, in_channels // groups, kernel_size[0], kernel_size[1]
            ), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_channels, ), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        self.stride = pair(stride)
        self.padding = padding if isinstance(padding, str) else pair(padding)
        self.dilation = pair(dilation)
        self.groups = groups
        self.padding_mode = padding_mode
        self.init_scale = init_scale
        self.reset_parameter()

    def reset_parameter(self):
        default_initialize(self.weight, scale=self.init_scale)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def extra_repr(self):
        s = ('{in_channels}, {out_channels}, kernel_size={kernel_size}'
             ', stride={stride}')
        if self.padding != (0,) * len(self.padding):
            s += ', padding={padding}'
        if self.dilation != (1,) * len(self.dilation):
            s += ', dilation={dilation}'
        if self.groups != 1:
            s += ', groups={groups}'
        if self.bias is None:
            s += ', bias=False'
        if self.padding_mode != 'zeros':
            s += ', padding_mode={padding_mode}'
        return s.format(**self.__dict__)

    def forward(self, x):
        return F.conv2d(
            x, self.weight, self.bias, stride=self.stride, padding=self.padding,
            dilation=self.dilation, groups=self.groups)


class ValidPad2d(nn.Module):
    def __init__(self, kernel_size, stride, mode="constant", value=0.0):
        super(ValidPad2d, self).__init__()
        self.kernel_size = pair(kernel_size)
        self.stride = pair(stride)
        self.mode = mode
        self.value = value

    def forward(self, x):
        _, _, h, w = x.shape
        (k1, k2), (s1, s2) = self.kernel_size, self.stride
        h_pad, w_pad = s1 * math.ceil((h - k1 + 1) / s1 - 1) + k1 - h, \
                       s2 * math.ceil((w - k2 + 1) / s2 - 1) + k2 - w
        top_pad, bottom_pad = (math.floor(h_pad / 2), math.ceil(h_pad / 2)) if h_pad else (0, 0)
        left_pad, right_pad = (math.floor(w_pad / 2), math.ceil(w_pad / 2)) if w_pad else (0, 0)
        x = F.pad(x, pad=(left_pad, right_pad, top_pad, bottom_pad), mode=self.mode, value=self.value)
        return x


class SamePad2d(nn.Module):
    def __init__(self, kernel_size, stride, mode="constant", value=0.0):
        super(SamePad2d, self).__init__()
        self.kernel_size = pair(kernel_size)
        self.stride = pair(stride)
        self.mode = mode
        self.value = value

    def forward(self, x):
        _, _, h, w = x.shape
        (k1, k2), (s1, s2) = self.kernel_size, self.stride
        h_pad, w_pad = s1 * math.ceil(h / s1 - 1) + k1 - h, s2 * math.ceil(w / s2 - 1) + k2 - w
        top_pad, bottom_pad = (math.floor(h_pad / 2), math.ceil(h_pad / 2)) if h_pad else (0, 0)
        left_pad, right_pad = (math.floor(w_pad / 2), math.ceil(w_pad / 2)) if w_pad else (0, 0)
        x = F.pad(x, pad=(left_pad, right_pad, top_pad, bottom_pad), mode=self.mode, value=self.value)
        return x


class Sequential(nn.Sequential):
    def forward(self, input, **kwargs):
        for module in self:
            input = module(input, **kwargs)
        return input


class Normalize(nn.GroupNorm):
    def __init__(self, num_channels, num_groups=32):
        super().__init__(num_groups=num_groups, num_channels=num_channels, eps=1e-6)  # PyTorch default eps is 1e-5


class AttentionBlock(nn.Module):
    normalize = Normalize

    def __init__(
            self,
            in_channels,
            mid_channels=None,
            out_channels=None
    ):
        super(AttentionBlock, self).__init__()
        mid_channels = mid_channels or in_channels
        out_channels = out_channels or in_channels
        self.norm = self.normalize(in_channels)
        self.project_in = Conv2d(in_channels, 3 * mid_channels, 1)
        self.project_out = Conv2d(mid_channels, out_channels, 1, init_scale=0.)
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self.skip = nn.Identity() if in_channels == out_channels else Conv2d(in_channels, out_channels, 1)

    @staticmethod
    def qkv(q, k, v):
        B, C, H, W = q.shape
        q, k, v = [x.flatten(2).transpose(1, 2).contiguous().unsqueeze(1) for x in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v)
        return out.squeeze(1).transpose(1, 2).reshape(B, C, H, W).contiguous()

    def forward(self, x, **kwargs):
        skip = self.skip(x)
        C = x.shape[1]
        assert C == self.in_channels
        q, k, v = self.project_in(self.norm(x)).chunk(3, dim=1)
        x = self.qkv(q, k, v)
        x = self.project_out(x)
        return x + skip


class ResidualBlock(nn.Module):
    normalize = Normalize
    nonlinearity = nn.SiLU()

    def __init__(
            self,
            in_channels,
            out_channels,
            embed_dim,
            drop_rate=0.
    ):
        super(ResidualBlock, self).__init__()
        self.norm1 = self.normalize(in_channels)
        self.conv1 = Conv2d(in_channels, out_channels, 3, 1, 1)
        self.fc = Linear(embed_dim, out_channels)
        self.norm2 = self.normalize(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels, 3, 1, 1, init_scale=0.)
        self.skip = nn.Identity() if in_channels == out_channels else Conv2d(in_channels, out_channels, 1)
        self.dropout = nn.Dropout(p=drop_rate, inplace=True)

    def forward(self, x, t_emb=None):
        skip = self.skip(x)
        x = self.conv1(self.nonlinearity(self.norm1(x)))
        if t_emb is not None:
            x += self.fc(self.nonlinearity(t_emb))[:, :, None, None]
        x = self.dropout(self.nonlinearity(self.norm2(x)))
        x = self.conv2(x)
        return x + skip


class UNet(nn.Module):
    normalize = Normalize
    nonlinearity = nn.SiLU()

    def __init__(
            self,
            in_channels,
            hid_channels,
            out_channels,
            ch_multipliers,
            num_res_blocks,
            apply_attn,
            time_embedding_dim=None,
            drop_rate=0.,
            resample_with_conv=True
    ):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels
        self.time_embedding_dim = time_embedding_dim or 4 * self.hid_channels
        levels = len(ch_multipliers)
        self.ch_multipliers = ch_multipliers
        if isinstance(apply_attn, bool):
            apply_attn = [apply_attn for _ in range(levels)]
        self.apply_attn = apply_attn
        self.num_res_blocks = num_res_blocks
        self.drop_rate = drop_rate
        self.resample_with_conv = resample_with_conv

        self.embed = Sequential(
            Linear(self.hid_channels, self.time_embedding_dim),
            self.nonlinearity,
            Linear(self.time_embedding_dim, self.time_embedding_dim)
        )
        self.in_conv = Conv2d(in_channels, hid_channels, 3, 1, (3, 1))
        self.levels = levels
        self.downsamples = nn.ModuleDict({f"level_{i}": self._get_downsample_by_level(i) for i in range(levels)})
        mid_channels = ch_multipliers[-1] * hid_channels
        embed_dim = self.time_embedding_dim
        self.middle = Sequential(
            ResidualBlock(mid_channels, mid_channels, embed_dim=embed_dim, drop_rate=drop_rate),
            AttentionBlock(mid_channels),
            ResidualBlock(mid_channels, mid_channels, embed_dim=embed_dim, drop_rate=drop_rate)
        )
        self.upsamples = nn.ModuleDict({f"level_{i}": self._get_upsample_by_level(i) for i in range(levels)})
        self.out_conv = Sequential(
            self.normalize(hid_channels),
            self.nonlinearity,
            Conv2d(hid_channels, out_channels, 3, 1, (0, 1), init_scale=0.),
            Conv2d(out_channels, out_channels, 3, 1, (0, 1), init_scale=0.)
        )

        # self.lstms = nn.ModuleDict({f"level_{i}": self._get_lstm_layer_by_level(i) for i in range(levels)})

    def _get_block_by_level(self, level):
        block_kwargs = {"embed_dim": self.time_embedding_dim, "drop_rate": self.drop_rate}
        if self.apply_attn[level]:
            def block(in_chans, out_chans):
                return Sequential(
                    ResidualBlock(in_chans, out_chans, **block_kwargs),
                    AttentionBlock(out_chans))
        else:
            def block(in_chans, out_chans):
                return ResidualBlock(in_chans, out_chans, **block_kwargs)
        return block

    def _get_downsample_by_level(self, level):
        block = self._get_block_by_level(level)
        prev_chans = (self.ch_multipliers[level - 1] if level else 1) * self.hid_channels
        curr_chans = self.ch_multipliers[level] * self.hid_channels
        modules = nn.ModuleList([block(prev_chans, curr_chans)])
        for _ in range(self.num_res_blocks - 1):
            modules.append(block(curr_chans, curr_chans))
        if level != self.levels - 1:
            if self.resample_with_conv:
                downsample = Sequential(
                    SamePad2d(3, 2),  # custom same padding
                    Conv2d(curr_chans, curr_chans, 3, 2))
            else:
                downsample = nn.AvgPool2d(2)
            modules.append(downsample)
        return modules

    def _get_upsample_by_level(self, level):
        block = self._get_block_by_level(level)
        ch = self.hid_channels
        chs = list(map(lambda x: ch * x, self.ch_multipliers))
        next_chans = ch if level == 0 else chs[level - 1]
        prev_chans = chs[-1] if level == self.levels - 1 else chs[level + 1]
        curr_chans = chs[level]
        modules = nn.ModuleList([block(prev_chans + curr_chans, curr_chans)])
        for _ in range(self.num_res_blocks - 1):
            modules.append(block(2 * curr_chans, curr_chans))
        modules.append(block(next_chans + curr_chans, curr_chans))
        if level != 0:
            """
            Note: the official TensorFlow implementation specifies `align_corners=True`
            However, PyTorch does not support align_corners for nearest interpolation
            to see the difference, run the following example:
            ---------------------------------------------------------------------------
            import numpy as np
            import torch
            import tensorflow as tf

            x = np.arange(9.).reshape(3, 3)
            print(torch.nn.functional.interpolate(torch.as_tensor(x).reshape(1, 1, 3, 3), size=7, mode="nearest"))  # asymmetric
            print(tf.squeeze(tf.compat.v1.image.resize(tf.reshape(tf.convert_to_tensor(x), shape=(3, 3, 1)), size=(7, 7), method="nearest", align_corners=True)))  # symmetric
            ---------------------------------------------------------------------------
            """  # noqa
            upsample = [nn.Upsample(scale_factor=2, mode="nearest")]
            if self.resample_with_conv:
                upsample.append(Conv2d(curr_chans, curr_chans, 3, 1, 1))
            modules.append(Sequential(*upsample))
        return modules

    def _get_lstm_layer_by_level(self, level):
        input_size = self.time_embedding_dim // (2 ** level) if level != 0 else self.time_embedding_dim
        lstm_layer = nn.LSTM(input_size, input_size // 2, batch_first=True, bidirectional=True)
        return lstm_layer

    def forward(self, x, t=None):
        t_emb = None
        if t is not None:
            t_emb = get_timestep_embedding(t, self.hid_channels)
            t_emb = self.embed(t_emb)

        # downsample
        hs = [self.in_conv(x)]
        for i in range(self.levels):
            downsample = self.downsamples[f"level_{i}"]
            for j, layer in enumerate(downsample):  # noqa
                h = hs[-1]
                if j != self.num_res_blocks:
                    hs.append(layer(h, t_emb=t_emb))
                else:
                    hs.append(layer(h))

        # middle
        h = self.middle(hs[-1], t_emb=t_emb)

        # upsample
        for i in range(self.levels - 1, -1, -1):
            upsample = self.upsamples[f"level_{i}"]
            for j, layer in enumerate(upsample):  # noqa
                if j != self.num_res_blocks + 1:
                    # h_pop = hs.pop()
                    # h_lstm = self.lstms[f'level_{i}'](h_pop.view(-1, h_pop.size(1) * h_pop.size(2), h_pop.size(3)))[0].view(-1, h_pop.size(1), h_pop.size(2), h_pop.size(3))
                    # h = layer(torch.cat([h, h_lstm], dim=1), t_emb=t_emb)
                    h = layer(torch.cat([h, hs.pop()], dim=1), t_emb=t_emb)
                else:
                    h = layer(h)

        h = self.out_conv(h)
        return h


class EMA:
    """
    exponential moving average
    inspired by:
    [1] https://github.com/fadel/pytorch_ema
    [2] https://github.com/tensorflow/tensorflow/blob/v2.9.1/tensorflow/python/training/moving_averages.py#L281-L685
    """

    def __init__(self, model, decay=0.9999):
        shadow = []
        refs = []
        for k, v in model.named_parameters():
            if v.requires_grad:
                shadow.append((k, v.detach().clone()))
                refs.append((k, weakref.ref(v)))
        self.shadow = dict(shadow)
        self._refs = dict(refs)
        self.decay = decay
        self.num_updates = -1
        self.backup = None

    def update(self):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for k, _ref in self._refs.items():
            assert _ref() is not None, "referenced object no longer exists!"
            self.shadow[k] += (1 - decay) * (_ref().data - self.shadow[k])

    def apply(self):
        self.backup = dict([
            (k, _ref().detach().clone()) for k, _ref in self._refs.items()])
        for k, _ref in self._refs.items():
            _ref().data.copy_(self.shadow[k])

    def restore(self):
        for k, _ref in self._refs.items():
            _ref().data.copy_(self.backup[k])
        self.backup = None

    def __enter__(self):
        self.apply()

    def __exit__(self, *exc):
        self.restore()

    def state_dict(self):
        return {
            "decay": self.decay,
            "shadow": self.shadow,
            "num_updates": self.num_updates
        }

    @property
    def extra_states(self):
        return {"decay", "num_updates"}

    def load_state_dict(self, state_dict, strict=True):
        _dict_keys = set(self.__dict__["shadow"]).union(self.extra_states)
        dict_keys = set(state_dict["shadow"]).union(self.extra_states)
        incompatible_keys = set.symmetric_difference(_dict_keys, dict_keys) \
            if strict else set.difference(_dict_keys, dict_keys)
        if incompatible_keys:
            raise RuntimeError(
                "Key mismatch!\n"
                f"Missing key(s): {', '.join(set.difference(_dict_keys, dict_keys))}."
                f"Unexpected key(s): {', '.join(set.difference(dict_keys, _dict_keys))}"
            )
        self.__dict__.update(state_dict)