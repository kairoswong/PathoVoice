# Adapted from FunAudioLLM/CosyVoice2 (Apache-2.0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import get_window
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm

from .layers import ResBlock, SourceModuleHnNSF2, init_weights


class ConvRNNF0Predictor(nn.Module):
    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512):
        super().__init__()
        self.num_class = num_class
        layers = []
        for i in range(5):
            layers.append(weight_norm(nn.Conv1d(
                in_channels if i == 0 else cond_channels, cond_channels, 3, padding=1)))
            layers.append(nn.ELU())
        self.condnet = nn.Sequential(*layers)
        self.classifier = nn.Linear(cond_channels, num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.condnet(x).transpose(1, 2)
        return torch.abs(self.classifier(x).squeeze(-1))


class HiFTGenerator(nn.Module):
    """HiFTNet generator: neural source filter + ISTFTNet (https://arxiv.org/abs/2309.09493)."""

    def __init__(
            self,
            in_channels: int = 80,
            base_channels: int = 512,
            nb_harmonics: int = 8,
            sampling_rate: int = 24000,
            nsf_alpha: float = 0.1,
            nsf_sigma: float = 0.003,
            nsf_voiced_threshold: float = 10,
            lrelu_slope: float = 0.1,
            audio_limit: float = 0.99,
            upsample_rates: tuple = (8, 5, 3),
            upsample_kernel_sizes: tuple = (16, 11, 7),
            istft_params: dict = None,
            resblock_kernel_sizes: tuple = (3, 7, 11),
            resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
            source_resblock_kernel_sizes: tuple = (7, 7, 11),
            source_resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
            f0_predictor: torch.nn.Module = None,
    ):
        super().__init__()
        istft_params = istft_params or {"n_fft": 16, "hop_len": 4}
        self.istft_params = istft_params
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        source_upscale = np.prod(upsample_rates) * istft_params["hop_len"]
        self.m_source = SourceModuleHnNSF2(
            sampling_rate=sampling_rate, upsample_scale=source_upscale,
            harmonic_num=nb_harmonics, sine_amp=nsf_alpha, add_noise_std=nsf_sigma,
            voiced_threshold=nsf_voiced_threshold)
        self.f0_upsamp = torch.nn.Upsample(scale_factor=source_upscale)

        self.conv_pre = weight_norm(Conv1d(in_channels, base_channels, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(weight_norm(ConvTranspose1d(
                base_channels // 2 ** i, base_channels // 2 ** (i + 1),
                k, u, padding=(k - u) // 2)))

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        downsample_rates = [1] + list(upsample_rates[::-1][:-1])
        for i, (u, k, d) in enumerate(zip(np.cumprod(downsample_rates)[::-1],
                                          source_resblock_kernel_sizes,
                                          source_resblock_dilation_sizes)):
            ch = base_channels // 2 ** (i + 1)
            if u == 1:
                self.source_downs.append(Conv1d(istft_params["n_fft"] + 2, ch, 1, 1))
            else:
                self.source_downs.append(
                    Conv1d(istft_params["n_fft"] + 2, ch, u * 2, u, padding=u // 2))
            self.source_resblocks.append(ResBlock(ch, k, d))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = base_channels // 2 ** (i + 1)
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, k, d))
        self.conv_post = weight_norm(Conv1d(ch, istft_params["n_fft"] + 2, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.stft_window = torch.from_numpy(
            get_window("hann", istft_params["n_fft"], fftbins=True).astype(np.float32))
        self.f0_predictor = ConvRNNF0Predictor() if f0_predictor is None else f0_predictor

    def remove_weight_norm(self):
        for up in self.ups:
            remove_weight_norm(up)
        for resblock in self.resblocks:
            resblock.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)
        for source_down in self.source_downs:
            remove_weight_norm(source_down)
        for source_resblock in self.source_resblocks:
            source_resblock.remove_weight_norm()

    def _stft(self, x):
        spec = torch.stft(x, self.istft_params["n_fft"], self.istft_params["hop_len"],
                          self.istft_params["n_fft"],
                          window=self.stft_window.to(x.device), return_complex=True)
        spec = torch.view_as_real(spec)  # [B, F, TT, 2]
        return spec[..., 0], spec[..., 1]

    def _istft(self, magnitude, phase):
        magnitude = torch.clip(magnitude, max=1e2)
        real = magnitude * torch.cos(phase)
        img = magnitude * torch.sin(phase)
        return torch.istft(torch.complex(real, img), self.istft_params["n_fft"],
                           self.istft_params["hop_len"], self.istft_params["n_fft"],
                           window=self.stft_window.to(magnitude.device))

    def decode(self, x: torch.Tensor, s: torch.Tensor = None) -> torch.Tensor:
        if s is None:
            s = torch.zeros(1, 1, 0, device=x.device)
        s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
        s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)

        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)
            # source fusion
            x = x + self.source_resblocks[i](self.source_downs[i](s_stft))
            xs = None
            for j in range(self.num_kernels):
                xt = self.resblocks[i * self.num_kernels + j](x)
                xs = xt if xs is None else xs + xt
            x = xs / self.num_kernels

        x = self.conv_post(F.leaky_relu(x))
        magnitude = torch.exp(x[:, :self.istft_params["n_fft"] // 2 + 1, :])
        phase = torch.sin(x[:, self.istft_params["n_fft"] // 2 + 1:, :])
        return torch.clamp(self._istft(magnitude, phase), -self.audio_limit, self.audio_limit)

    @torch.inference_mode()
    def forward(self, speech_feat: torch.Tensor, cache_source: torch.Tensor = None):
        """mel (b, 80, t) -> (wav, source); cache_source splices past source to avoid glitches."""
        if cache_source is None:
            cache_source = torch.zeros(1, 1, 0, device=speech_feat.device)
        f0 = self.f0_predictor(speech_feat)
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)  # bs, n, t
        s, _, _ = self.m_source(s)
        s = s.transpose(1, 2)
        if cache_source.shape[2] != 0:
            s[:, :, :cache_source.shape[2]] = cache_source
        return self.decode(x=speech_feat, s=s), s
