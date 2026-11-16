# Adapted from FunAudioLLM/CosyVoice2 HiFT-GAN (Apache-2.0)
import math

import torch
import torch.nn as nn
from torch.nn import Conv1d
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def init_weights(m, mean=0.0, std=0.01):
    if "Conv" in m.__class__.__name__:
        m.weight.data.normal_(mean, std)


class Snake(nn.Module):
    """Sine-based periodic activation: x + sin^2(x*a)/a, a trainable per channel."""

    def __init__(self, in_features, alpha=1.0, alpha_trainable=True, alpha_logscale=False):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        # log-scale alphas start at 0, linear-scale at 1 (higher = higher frequency)
        self.alpha = nn.Parameter(
            torch.zeros(in_features) * alpha if alpha_logscale else torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x):
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)  # [1, C, 1] to match [B, C, T]
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class ResBlock(torch.nn.Module):
    """Residual block module in HiFiGAN/BigVGAN."""

    def __init__(self, channels: int = 512, kernel_size: int = 3, dilations: tuple = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(weight_norm(Conv1d(
                channels, channels, kernel_size, 1, dilation=dilation,
                padding=get_padding(kernel_size, dilation))))
            self.convs2.append(weight_norm(Conv1d(
                channels, channels, kernel_size, 1, dilation=1,
                padding=get_padding(kernel_size, 1))))
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)
        self.activations1 = nn.ModuleList([Snake(channels) for _ in self.convs1])
        self.activations2 = nn.ModuleList([Snake(channels) for _ in self.convs2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx in range(len(self.convs1)):
            xt = self.convs1[idx](self.activations1[idx](x))
            xt = self.convs2[idx](self.activations2[idx](xt))
            x = xt + x
        return x

    def remove_weight_norm(self):
        for idx in range(len(self.convs1)):
            remove_weight_norm(self.convs1[idx])
            remove_weight_norm(self.convs2[idx])


class SineGen2(torch.nn.Module):
    """Harmonic sine generator: f0 -> sine excitation (+ uv flag)."""

    def __init__(self, samp_rate, upsample_scale, harmonic_num=0, sine_amp=0.1,
                 noise_std=0.003, voiced_threshold=0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.upsample_scale = upsample_scale

    def _f02uv(self, f0):
        return (f0 > self.voiced_threshold).type(torch.float32)

    def _f02sine(self, f0_values):
        """f0_values: (batch, length, dim); dim = fundamental + overtones."""
        # f0 in rad; the integer part n is ignored (2*pi*n doesn't affect phase)
        rad_values = (f0_values / self.sampling_rate) % 1
        # random initial phase (no noise on the fundamental)
        rand_ini = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device)
        rand_ini[:, 0] = 0
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
        # instantaneous phase, upsampled to the waveform rate
        rad_values = nn.functional.interpolate(
            rad_values.transpose(1, 2), scale_factor=1 / self.upsample_scale,
            mode="linear").transpose(1, 2)
        phase = torch.cumsum(rad_values, dim=1) * 2 * math.pi
        phase = nn.functional.interpolate(
            phase.transpose(1, 2) * self.upsample_scale,
            scale_factor=self.upsample_scale, mode="linear").transpose(1, 2)
        return torch.sin(phase)

    def forward(self, f0):
        """f0 (batch=1, length, 1), 0 at unvoiced steps -> (sine_waves, uv, noise)."""
        fn = torch.multiply(f0, torch.arange(
            1, self.harmonic_num + 2, device=f0.device, dtype=torch.float32).view(1, 1, -1))
        sine_waves = self._f02sine(fn) * self.sine_amp
        uv = self._f02uv(f0)
        # unvoiced: noise ~ sine_amp/3; voiced: low-level noise (std = noise_std)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        noise = noise_amp * torch.randn_like(sine_waves)
        return sine_waves * uv + noise, uv, noise


class SourceModuleHnNSF2(torch.nn.Module):
    """Harmonic-noise source (hn-nsf): f0 -> (sine_source, noise_source, uv)."""

    def __init__(self, sampling_rate, upsample_scale, harmonic_num=0, sine_amp=0.1,
                 add_noise_std=0.003, voiced_threshold=0):
        super().__init__()
        self.sine_amp = sine_amp
        self.l_sin_gen = SineGen2(sampling_rate, upsample_scale, harmonic_num,
                                  sine_amp, add_noise_std, voiced_threshold)
        self.l_linear = torch.nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = torch.nn.Tanh()

    def forward(self, x):
        """x: f0 (batch, length, 1) -> (sine_merge, noise, uv)."""
        with torch.no_grad():
            sine_wavs, uv, _ = self.l_sin_gen(x)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        noise = torch.randn_like(uv) * self.sine_amp / 3
        return sine_merge, noise, uv
