# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
A universal vocoder that needs no training here: BigVGAN v2 (Lee et al., ICLR 2023; NVIDIA's v2 weights of 2024).

BigVGAN turns a log-mel spectrogram into a waveform. NVIDIA trained the 24 kHz, 100-band model on speech in many
languages, singing, instruments and environmental sound, for millions of steps on many GPUs, and published it
under the MIT licence. A codec trained from nothing in a few hours cannot match that: with this vocoder the
sound of a consonant, a breath or a belted note is as good as the mel spectrogram it is given, and every GPU hour
of a run can go to the model that predicts the mel.

This file is a compact re-implementation of the generator for inference (plain convolutions: the weight
normalization of the published checkpoint is folded in at load), so the package needs none of the original
project's training dependencies. The weights are NVIDIA's, fetched from the Hub by :func:`load_bigvgan`.
The architecture and the mel settings follow https://github.com/NVIDIA/BigVGAN (MIT, Copyright (c) 2024 NVIDIA
CORPORATION): anti-aliased periodic activations (Snake with a magnitude term, applied at twice the rate between
Kaiser-windowed sinc filters) in residual blocks after each transposed-convolution upsampler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

#: the published model this file loads, at a fixed revision
BIGVGAN_REPO = "nvidia/bigvgan_v2_24khz_100band_256x"
BIGVGAN_REVISION = "c329ede9e9bbc100ddf5c91e2330a61921262370"


@dataclass
class VocoderConfig:
    """The settings of ``bigvgan_v2_24khz_100band_256x`` (its ``config.json``)."""

    sample_rate: int = 24000
    n_fft: int = 1024
    hop: int = 256
    num_mels: int = 100
    fmin: float = 0.0
    fmax: float | None = None  # half the sample rate
    initial_channels: int = 1536
    upsample_rates: tuple[int, ...] = (4, 4, 2, 2, 2, 2)
    upsample_kernels: tuple[int, ...] = (8, 8, 4, 4, 4, 4)
    block_kernels: tuple[int, ...] = (3, 7, 11)
    block_dilations: tuple[tuple[int, ...], ...] = field(default_factory=lambda: ((1, 3, 5), (1, 3, 5), (1, 3, 5)))

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop


# -------------------------------------------------------------------------------------------- mel --
def slaney_mel_basis(sample_rate: int, n_fft: int, num_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """``(num_mels, n_fft // 2 + 1)`` triangular filters on the Slaney mel scale with Slaney's area
    normalization: what ``librosa.filters.mel`` gives by default, and what the vocoder was trained on."""
    step, break_hz, log_step = 200.0 / 3, 1000.0, math.log(6.4) / 27.0
    break_mel = break_hz / step

    def to_mel(hz: float) -> float:
        return hz / step if hz < break_hz else break_mel + math.log(hz / break_hz) / log_step

    mels = torch.linspace(to_mel(fmin), to_mel(fmax), num_mels + 2, dtype=torch.float64)
    edges = torch.where(mels < break_mel, step * mels, break_hz * torch.exp(log_step * (mels - break_mel)))
    bins = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1, dtype=torch.float64)
    ramps = edges[:, None] - bins[None, :]
    widths = edges[1:] - edges[:-1]
    rising = -ramps[:-2] / widths[:-1, None]
    falling = ramps[2:] / widths[1:, None]
    weights = torch.minimum(rising, falling).clamp(min=0)
    weights = weights * (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.float()


def log_mel(wave: torch.Tensor, config: VocoderConfig, basis: torch.Tensor | None = None) -> torch.Tensor:
    """``wave (B, N)`` in -1..1 -> ``(B, num_mels, N // hop)`` natural-log mel magnitudes, exactly as the
    vocoder's training code computed them: reflect padding of ``(n_fft - hop) / 2`` at both ends, a Hann
    window, no centring, magnitude with a floor of 1e-9 under the root, the log of at least 1e-5."""
    if basis is None:
        fmax = config.fmax or config.sample_rate / 2
        basis = slaney_mel_basis(config.sample_rate, config.n_fft, config.num_mels, config.fmin, fmax)
    basis = basis.to(wave.device)
    pad = (config.n_fft - config.hop) // 2
    padded = F.pad(wave.float()[:, None], (pad, pad), mode="reflect")[:, 0]
    window = torch.hann_window(config.n_fft, device=wave.device)
    spec = torch.stft(padded, config.n_fft, config.hop, config.n_fft, window, center=False, return_complex=True)
    magnitude = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    return torch.log((basis @ magnitude).clamp(min=1e-5))


# ---------------------------------------------------------------------------------------- BigVGAN --
def kaiser_sinc(cutoff: float, half_width: float, size: int) -> torch.Tensor:
    """A low-pass filter ``(1, 1, size)``: a sinc under a Kaiser window, its sum 1."""
    half = size // 2
    attenuation = 2.285 * (half - 1) * math.pi * 4 * half_width + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(size, beta=beta, periodic=False)
    time = torch.arange(-half, half) + 0.5 if size % 2 == 0 else torch.arange(size) - half
    kernel = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    return (kernel / kernel.sum()).view(1, 1, size)


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, size: int = 12) -> None:
        super().__init__()
        self.ratio, self.size = ratio, size
        self.pad = size // ratio - 1
        self.pad_left = self.pad * ratio + (size - ratio) // 2
        self.pad_right = self.pad * ratio + (size - ratio + 1) // 2
        self.register_buffer("filter", kaiser_sinc(0.5 / ratio, 0.6 / ratio, size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        kernel = self.filter.expand(channels, -1, -1)
        x = self.ratio * F.conv_transpose1d(x, kernel, stride=self.ratio, groups=channels)
        return x[..., self.pad_left : -self.pad_right]


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff: float, half_width: float, stride: int, size: int) -> None:
        super().__init__()
        self.stride = stride
        self.pad_left, self.pad_right = size // 2 - int(size % 2 == 0), size // 2
        self.register_buffer("filter", kaiser_sinc(cutoff, half_width, size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, size: int = 12) -> None:
        super().__init__()
        self.lowpass = LowPassFilter1d(0.5 / ratio, 0.6 / ratio, ratio, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class SnakeBeta(nn.Module):
    """``x + sin^2(alpha x) / beta`` per channel, ``alpha`` and ``beta`` kept as logarithms."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha.exp()[None, :, None], self.beta.exp()[None, :, None]
        return x + torch.sin(x * alpha).pow(2) / (beta + 1e-9)


class Activation1d(nn.Module):
    """The activation at twice the rate, between an upsampling and a low-pass filter: no aliasing."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.act = SnakeBeta(channels)
        self.upsample = UpSample1d()
        self.downsample = DownSample1d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


class AMPBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel, dilation=d, padding=(kernel * d - d) // 2) for d in dilations
        )
        self.convs2 = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel, padding=(kernel - 1) // 2) for _ in dilations
        )
        self.activations = nn.ModuleList(Activation1d(channels) for _ in range(2 * len(dilations)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (first, second) in enumerate(zip(self.convs1, self.convs2, strict=True)):
            x = x + second(self.activations[2 * i + 1](first(self.activations[2 * i](x))))
        return x


class BigVGAN(nn.Module):
    """The BigVGAN v2 generator: ``(B, num_mels, T)`` log-mel -> ``(B, 1, T * hop)`` waveform in -1..1."""

    def __init__(self, config: VocoderConfig | None = None) -> None:
        super().__init__()
        self.config = c = config or VocoderConfig()
        self.conv_pre = nn.Conv1d(c.num_mels, c.initial_channels, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = c.initial_channels
        for rate, kernel in zip(c.upsample_rates, c.upsample_kernels, strict=True):
            up = nn.ConvTranspose1d(channels, channels // 2, kernel, rate, padding=(kernel - rate) // 2)
            self.ups.append(nn.ModuleList([up]))
            channels //= 2
            for block_kernel, dilations in zip(c.block_kernels, c.block_dilations, strict=True):
                self.resblocks.append(AMPBlock(channels, block_kernel, tuple(dilations)))
        self.activation_post = Activation1d(channels)
        self.conv_post = nn.Conv1d(channels, 1, 7, padding=3, bias=False)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        blocks = len(self.config.block_kernels)
        x = self.conv_pre(mel)
        for i, ups in enumerate(self.ups):
            x = ups[0](x)
            x = sum(self.resblocks[i * blocks + j](x) for j in range(blocks)) / blocks
        return self.conv_post(self.activation_post(x)).clamp(-1.0, 1.0)


def fold_weight_norm(state: dict) -> dict:
    """A checkpoint saved with weight normalization (``weight_g`` and ``weight_v`` for each convolution) as
    plain weights: ``weight = g * v / |v|``, the norm over everything but the first axis."""
    out = {}
    for key, value in state.items():
        if key.endswith("weight_v"):
            g = state[key[: -len("weight_v")] + "weight_g"]
            norm = value.flatten(1).norm(dim=1).reshape(-1, *([1] * (value.dim() - 1)))
            out[key[: -len("weight_v")] + "weight"] = g * value / norm
        elif not key.endswith("weight_g"):
            out[key] = value
    return out


def load_bigvgan(device=None, repo: str = BIGVGAN_REPO, revision: str = BIGVGAN_REVISION) -> BigVGAN:
    """NVIDIA's published generator, from the Hub (450 MB, cached), strict about every weight."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "bigvgan_generator.pt", revision=revision)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = BigVGAN()
    model.load_state_dict(fold_weight_norm(state.get("generator", state)), strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval().to(device or "cpu")


__all__ = ["BIGVGAN_REPO", "BIGVGAN_REVISION", "BigVGAN", "VocoderConfig", "fold_weight_norm", "load_bigvgan",
           "log_mel", "slaney_mel_basis"]
