# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
A published singing voice converter, used as a teacher.

``Soul-AILab/SoulX-Singer`` (Apache-2.0) ships a zero-shot singing voice converter, ``model-svc.pt``. It hears a
singer and a few seconds of another voice, and sings the first one's performance in the second one's voice. The
singing model of this package learns to convert from recordings in which the voice heard and the voice asked for
are the same singer; a converter that already works can show it the real thing, a take in one voice next to the
same take in another. :mod:`helix_lm.music.distill` makes those pairs and checks them.

Only the conversion path is here, written against the released files so that their weights load by name:

* the words come from the encoder of Whisper base (``openai/whisper-base``, MIT), run as its authors run it: on
  log-mel features of the sound at 16 kHz, in a window of 30 seconds;
* the pitch is one of 361 steps of 20 cents from C1, added to the words frame by frame;
* a transformer of 22 layers turns noise into a mel spectrogram in 32 steps, with the voice prompt's own
  spectrogram in front of it, pushed away from what it draws with no words and no prompt;
* a Vocos vocoder turns the spectrogram into sound at 24 kHz.

The converter's own code needs an old ``transformers`` and would replace the installed PyTorch. Nothing of either
is needed here. ``tests/test_tristream_teacher.py`` holds the checks that need no weights; the comparison with the
original code, value by value, is described in ``docs/TRISTREAM.md``.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocoder import slaney_mel_basis

TEACHER_REPO = "Soul-AILab/SoulX-Singer"
TEACHER_REVISION = "40493ad90286056c7a9095035164434a79daa8c9"
TEACHER_FILE = "model-svc.pt"
WHISPER_REPO = "openai/whisper-base"
WHISPER_REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"
WHISPER_RATE = 16000
WHISPER_FRAMES = 3000  # the encoder's window: 30 seconds of features at 100 a second


@dataclass
class TeacherConfig:
    sample_rate: int = 24000
    hop: int = 480
    n_fft: int = 1920
    num_mels: int = 128
    fmax: float = 12000.0
    mel_mean: float = -4.92
    mel_var: float = 8.14
    f0_bins: int = 361
    f0_min: float = 32.7031956625  # C1; one bin is 20 cents
    hidden: int = 1024
    layers: int = 22
    heads: int = 16
    vocoder_dim: int = 1024
    vocoder_layers: int = 30
    content_dim: int = 512
    content_layers: int = 6
    content_heads: int = 8
    content_mels: int = 80
    steps: int = 32
    guidance: float = 3.0
    rescale: float = 0.75
    max_seconds: float = 30.0

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop


# ------------------------------------------------------------------------------------- the sound --
def sinc_kernel(orig: int, new: int, width: int = 6, rolloff: float = 0.99) -> tuple[torch.Tensor, int, int, int]:
    """The windowed-sinc filters that take a sound from ``orig`` to ``new`` samples a second, with the reach of
    the filter and the two rates over their common divisor. The same filters as ``torchaudio.functional.resample``
    with its defaults, which is what the converter was trained behind."""
    divisor = math.gcd(int(orig), int(new))
    orig, new = int(orig) // divisor, int(new) // divisor
    base = min(orig, new) * rolloff
    reach = math.ceil(width * orig / base)
    index = torch.arange(-reach, reach + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + index
    t = (t * base).clamp(-width, width)
    window = torch.cos(t * math.pi / width / 2) ** 2
    t = t * math.pi
    safe = torch.where(t == 0, torch.ones_like(t), t)
    kernels = torch.where(t == 0, torch.ones_like(t), safe.sin() / safe) * window * (base / orig)
    return kernels.float(), reach, orig, new


def sinc_resample(wave: torch.Tensor, orig: int, new: int) -> torch.Tensor:
    """``wave (..., N)`` at ``orig`` samples a second -> ``(..., ceil(N * new / orig))`` at ``new``."""
    if int(orig) == int(new):
        return wave
    kernels, reach, step, count = sinc_kernel(orig, new)
    length = wave.shape[-1]
    rows = F.pad(wave.reshape(-1, length), (reach, reach + step))
    out = F.conv1d(rows[:, None], kernels.to(device=wave.device, dtype=wave.dtype), stride=step)
    out = out.transpose(1, 2).reshape(rows.shape[0], -1)[:, : math.ceil(count * length / step)]
    return out.reshape(*wave.shape[:-1], out.shape[-1])


def whisper_features(wave: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """``wave (B, N)`` at 16 kHz -> ``(B, mels, N // 160)``: Whisper's log-mel features, as its feature extractor
    makes them (power spectrum of 25 ms windows every 10 ms, a floor 8 below each clip's loudest value)."""
    # in full precision whatever the caller's autocast says: in float16 the clamp below is a clamp at 0, and a
    # stretch of digital silence became log10(0), a rendition that is not a number, and the end of the stage
    with torch.autocast(wave.device.type, enabled=False):
        window = torch.hann_window(400, device=wave.device)
        spec = torch.stft(wave.float(), 400, 160, window=window, return_complex=True)
        power = spec[..., :-1].abs() ** 2
        log = (basis.to(power) @ power).clamp(min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0


def fit_frames(values: torch.Tensor, frames: int) -> torch.Tensor:
    """``values (B, T, ...)`` cut to ``frames`` or filled with zeros up to it."""
    if values.shape[1] >= frames:
        return values[:, :frames]
    pad = [0, 0] * (values.dim() - 2) + [0, frames - values.shape[1]]
    return F.pad(values, pad)


# ------------------------------------------------------------------------------------- the words --
class WhisperAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(b, t, self.heads, d // self.heads).transpose(1, 2)

        out = F.scaled_dot_product_attention(heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)))
        return self.out_proj(out.transpose(1, 2).reshape(b, t, d))


class WhisperLayer(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.self_attn = WhisperAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class WhisperContent(nn.Module):
    """The encoder of Whisper, with the parameter names of the released file. ``forward`` takes sound at the
    converter's rate and gives one vector for every 20 ms of it."""

    def __init__(self, dim: int = 512, layers: int = 6, heads: int = 8, mels: int = 80):
        super().__init__()
        self.conv1 = nn.Conv1d(mels, dim, 3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, 3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(WHISPER_FRAMES // 2, dim)
        self.layers = nn.ModuleList(WhisperLayer(dim, heads) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(dim)
        self.register_buffer("mel_filters", slaney_mel_basis(WHISPER_RATE, 400, mels, 0.0, 8000.0), persistent=False)

    def forward(self, wave: torch.Tensor, sample_rate: int = 24000) -> torch.Tensor:
        """``wave (B, N)`` -> ``(B, T, dim)``, ``T`` the frames that hold sound. The encoder sees its whole
        window, the rest of it filled with zeros, as it did when the converter was trained."""
        wave = sinc_resample(wave.float(), sample_rate, WHISPER_RATE)
        features = whisper_features(wave, self.mel_filters)
        valid = min((math.ceil(wave.shape[-1] / 160) + 1) // 2, WHISPER_FRAMES // 2)
        features = fit_frames(features.transpose(1, 2), WHISPER_FRAMES).transpose(1, 2)
        x = F.gelu(self.conv1(features.to(self.conv1.weight.dtype)))
        x = F.gelu(self.conv2(x)).transpose(1, 2) + self.embed_positions.weight
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)[:, :valid]


# -------------------------------------------------------------------------- noise to spectrogram --
def step_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """``t (B,)`` in 0..1 -> ``(B, dim)`` sines and cosines, as the converter embeds its step."""
    half = dim // 2
    rates = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
    angles = t.float()[:, None] * rates[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def rotary(length: int, dim: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines and sines that turn queries and keys by their position: ``(1, 1, length, dim)`` each."""
    rates = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    angles = torch.arange(length, device=device).float()[:, None] * rates[None]
    angles = torch.cat([angles, angles], dim=-1)[None, None]
    return angles.cos(), angles.sin()


def turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos.to(x.dtype) + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin.to(x.dtype)


class StepNorm(nn.Module):
    """A root-mean-square norm whose scale comes from the step of the sampler."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.to_weight = nn.Linear(dim, dim)
        self.eps = eps

    def forward(self, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        scaled = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        weight = self.to_weight(step)
        if weight.dim() == 2:
            weight = weight[:, None]
        return (weight * scaled).to(x.dtype)


class RotaryAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.view(b, t, self.heads, d // self.heads).transpose(1, 2)

        q, k = turn(heads(self.q_proj(x)), cos, sin), turn(heads(self.k_proj(x)), cos, sin)
        out = F.scaled_dot_product_attention(q, k, heads(self.v_proj(x)))
        return self.o_proj(out.transpose(1, 2).reshape(b, t, d))


class GatedMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim * 4, bias=False)
        self.up_proj = nn.Linear(dim, dim * 4, bias=False)
        self.down_proj = nn.Linear(dim * 4, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class FlowLayer(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.self_attn = RotaryAttention(dim, heads)
        self.mlp = GatedMLP(dim)
        self.input_layernorm = StepNorm(dim)
        self.post_attention_layernorm = StepNorm(dim)

    def forward(self, x: torch.Tensor, step: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x, step), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x, step))


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden * 4), nn.SiLU(), nn.Linear(hidden * 4, outputs))


class FlowEstimator(nn.Module):
    """Which way a noisy spectrogram should move, given the words and pitch of every frame and the step."""

    def __init__(self, mels: int, hidden: int, layers: int, heads: int):
        super().__init__()
        self.hidden, self.heads = hidden, heads
        self.layers = nn.ModuleList(FlowLayer(hidden, heads) for _ in range(layers))
        self.norm = StepNorm(hidden)
        self.diff_step_mlp = _mlp(hidden, hidden, hidden)
        self.cond_mlp = _mlp(hidden, hidden, hidden)
        self.mel_mlp = _mlp(mels, hidden, hidden)
        self.mel_out_mlp = _mlp(hidden, hidden, mels)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``x (B, T, mels)`` at step ``t (B,)`` with ``cond (B, T, hidden)`` -> the flow ``(B, T, mels)``."""
        step = self.diff_step_mlp(step_embedding(t, self.hidden).to(x.dtype))
        h = self.mel_mlp(x) + self.cond_mlp(cond)
        cos, sin = rotary(x.shape[1], self.hidden // self.heads, x.device)
        for layer in self.layers:
            h = layer(h, step, cos, sin)
        return self.mel_out_mlp(self.norm(h, step))


# -------------------------------------------------------------------------- spectrogram to sound --
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, scale: float):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * 4)
        self.pwconv2 = nn.Linear(dim * 4, dim)
        self.gamma = nn.Parameter(scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x).transpose(1, 2))
        y = self.pwconv2(F.gelu(self.pwconv1(y)))
        return x + (self.gamma * y).transpose(1, 2)


class VocosBackbone(nn.Module):
    def __init__(self, mels: int, dim: int, layers: int):
        super().__init__()
        self.embed = nn.Conv1d(mels, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList(ConvNeXtBlock(dim, 1.0 / layers) for _ in range(layers))
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class VocosHead(nn.Module):
    """Magnitude and phase for every frame, put back into sound by an inverse transform that cuts what a
    convolution with "same" padding would cut, so ``T`` frames give ``T * hop`` samples."""

    def __init__(self, dim: int, n_fft: int, hop: int):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        magnitude, phase = self.out(x).float().transpose(1, 2).chunk(2, dim=1)
        magnitude = torch.exp(magnitude).clip(max=1e2)
        spec = magnitude * (torch.cos(phase) + 1j * torch.sin(phase))
        frames = spec.shape[-1]
        pad = (self.n_fft - self.hop) // 2
        size = (frames - 1) * self.hop + self.n_fft
        window = self.window.float()
        pieces = torch.fft.irfft(spec, self.n_fft, dim=1, norm="backward") * window[None, :, None]
        fold = {"output_size": (1, size), "kernel_size": (1, self.n_fft), "stride": (1, self.hop)}
        wave = F.fold(pieces, **fold)[:, 0, 0, pad : size - pad]
        envelope = F.fold(window.square()[None, :, None].expand(1, -1, frames), **fold)[0, 0, 0, pad : size - pad]
        return wave / envelope


class Vocos(nn.Module):
    def __init__(self, mels: int, dim: int, layers: int, n_fft: int, hop: int):
        super().__init__()
        self.backbone = VocosBackbone(mels, dim, layers)
        self.head = VocosHead(dim, n_fft, hop)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """``mel (B, mels, T)`` -> ``(B, T * hop)``."""
        return self.head(self.backbone(mel))


# ----------------------------------------------------------------------------------- the teacher --
_RENAMES = (
    ("cfm_decoder.model.cond_emb.", "cond_emb."),
    ("cfm_decoder.model.diff_estimator.", "estimator."),
    ("mel.model.mel_basis", "mel_basis"),
    ("mel.model.hann_window", "mel_window"),
    ("vocoder.model.head.istft.window", "vocoder.head.window"),
    ("vocoder.model.", "vocoder."),
)


def _renamed(key: str) -> str:
    for old, new in _RENAMES:
        if key.startswith(old):
            return new + key[len(old) :]
    return key


class Teacher(nn.Module):
    """
    The converter. :meth:`convert` takes what to sing, a voice, and the pitch of both, and gives the first in
    the voice of the second, at 24 kHz and as long as what it was given.

    The pitch is one value for every 20 ms, frame ``i`` at ``i * 20`` ms, 0 where nothing is voiced; that is the
    grid the converter's own tools make, and :func:`helix_lm.music.distill.teacher_pitch` makes it with this
    package's tracker.
    """

    def __init__(self, config: TeacherConfig | None = None):
        super().__init__()
        self.config = c = config or TeacherConfig()
        self.content = WhisperContent(c.content_dim, c.content_layers, c.content_heads, c.content_mels)
        self.f0_encoder = nn.Embedding(c.f0_bins, c.content_dim)
        self.cond_emb = nn.Linear(c.content_dim, c.hidden)
        self.estimator = FlowEstimator(c.num_mels, c.hidden, c.layers, c.heads)
        self.vocoder = Vocos(c.num_mels, c.vocoder_dim, c.vocoder_layers, c.n_fft, c.hop)
        self.register_buffer("mel_basis", slaney_mel_basis(c.sample_rate, c.n_fft, c.num_mels, 0.0, c.fmax))
        self.register_buffer("mel_window", torch.hann_window(c.n_fft))

    @property
    def device(self) -> torch.device:
        return self.mel_basis.device

    @classmethod
    def tiny(cls, seed: int = 0) -> Teacher:
        """A small converter with made-up weights, for tests that only need the shapes and the plumbing."""
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            config = TeacherConfig(hidden=32, layers=2, heads=4, vocoder_dim=32, vocoder_layers=2, content_dim=32,
                                   content_layers=1, content_heads=4, steps=2)  # fmt: skip
            model = cls(config)
        finally:
            torch.random.set_rng_state(state)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model.eval()

    def state(self) -> dict:
        return {"config": asdict(self.config)}

    def load_converter(self, state: dict) -> None:
        """Load the released converter's weights (the ``state_dict`` of ``model-svc.pt``), every one of them."""
        state = {_renamed(key): value for key, value in state.items()}
        mine = {key for key in self.state_dict() if not key.startswith("content.")}
        missing, extra = sorted(mine - set(state)), sorted(set(state) - mine)
        if missing or extra:
            raise RuntimeError(f"the converter's file does not match: missing {missing[:4]}, not known {extra[:4]}")
        self.load_state_dict(state, strict=False)

    # ---------------------------------------------------------------------------- the inputs --
    def mel(self, wave: torch.Tensor) -> torch.Tensor:
        """``wave (B, N)`` -> ``(B, N // hop, mels)``, the spectrogram the converter draws, on its own scale."""
        c = self.config
        pad = (c.n_fft - c.hop) // 2
        padded = F.pad(wave.float()[:, None], (pad, pad), mode="reflect")[:, 0]
        spec = torch.stft(padded, c.n_fft, c.hop, c.n_fft, self.mel_window.float(), center=False, return_complex=True)
        magnitude = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = torch.log((self.mel_basis.float() @ magnitude).clamp(min=1e-5))
        return (mel.transpose(1, 2) - c.mel_mean) / math.sqrt(c.mel_var)

    def bins(self, f0: torch.Tensor, shift: torch.Tensor | None = None) -> torch.Tensor:
        """``f0 (B, T)`` in Hz -> the pitch steps the converter reads; ``shift (B,)`` moves the voiced frames by
        that many semitones. 0 is unvoiced."""
        c = self.config
        cents = 1200.0 * torch.log2(f0.float().clamp(min=c.f0_min) / c.f0_min)
        steps = torch.round(cents / 20.0 + 1).long().clamp(1, c.f0_bins - 1)
        if shift is not None:
            steps = (steps + shift.long().reshape(-1, 1) * 5).clamp(1, c.f0_bins - 1)
        return torch.where(f0 > 0, steps, torch.zeros_like(steps))

    @staticmethod
    def shift_for(prompt_f0: torch.Tensor, source_f0: torch.Tensor) -> torch.Tensor:
        """Whole semitones ``(B,)`` that bring each row's melody to where the voice in the prompt sits: the
        distance between the middle voiced pitch of the two. 0 for a row with no voiced frame on either side."""
        shifts = []
        for voice, song in zip(prompt_f0, source_f0, strict=True):
            if (voice > 0).any() and (song > 0).any():
                ratio = voice[voice > 0].float().median() / song[song > 0].float().median()
                shifts.append(torch.round(12.0 * torch.log2(ratio)))
            else:
                shifts.append(torch.zeros((), device=prompt_f0.device))
        return torch.stack(shifts).long()

    # ------------------------------------------------------------------------- the conversion --
    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        prompt_mel: torch.Tensor,
        steps: int,
        guidance: float,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw the spectrogram ``(B, T, mels)`` that follows ``prompt_mel (B, P, mels)``, for ``cond
        (B, P + T, hidden)``. Each row is drawn as it would be alone: the pull away from the unconditional
        draw is brought back to that row's own spread."""
        c = self.config
        b, p = prompt_mel.shape[:2]
        frames = cond.shape[1] - p
        if noise is None:
            where = generator.device if generator is not None else cond.device
            noise = torch.randn((b, frames, c.num_mels), generator=generator, device=where)
        x = noise.to(cond.device).float()
        nothing = torch.zeros_like(cond[:, :frames])
        width = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), (i + 0.5) * width, device=x.device)
            flow = self.estimator(torch.cat([prompt_mel, x], dim=1).to(cond.dtype), t, cond)[:, p:].float()
            if guidance > 0:
                free = self.estimator(x.to(cond.dtype), t, nothing).float()
                spread = flow.std(dim=(1, 2), keepdim=True)
                pushed = flow + guidance * (flow - free)
                level = pushed * spread / pushed.std(dim=(1, 2), keepdim=True)
                flow = c.rescale * level + (1.0 - c.rescale) * pushed
            x = x + flow * width
        return x

    @torch.no_grad()
    def convert(self, source: torch.Tensor, prompt: torch.Tensor, source_f0: torch.Tensor, prompt_f0: torch.Tensor,
                shift: torch.Tensor | int | None = None, steps: int | None = None, guidance: float | None = None,
                noise: torch.Tensor | None = None, generator: torch.Generator | None = None,
                half: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """
        ``source (B, N)`` sung in the voice of ``prompt (B, M)``, both at 24 kHz, at least a tenth of a second
        and shorter than 30 seconds, with their pitch ``source_f0 (B, ceil(N / hop))`` and ``prompt_f0
        (B, >= M // hop)``. ``shift`` is the semitones to move the melody by (one number, or one for each row,
        rounded to whole semitones); without it each row is moved to where its prompt's voice sits. On a GPU the
        networks run in half precision unless ``half`` is False. Returns the sound ``(B, N)`` and the semitones
        used ``(B,)``.
        """
        c = self.config
        limit = int(c.max_seconds * c.sample_rate)
        if source.shape[-1] >= limit or prompt.shape[-1] >= limit:
            raise ValueError(f"the converter takes clips shorter than {c.max_seconds:.0f} seconds")
        if min(source.shape[-1], prompt.shape[-1]) < c.sample_rate // 10:
            raise ValueError("the converter takes clips of a tenth of a second or more (the take and the voice)")
        if steps is not None and steps < 1:
            raise ValueError(f"the converter needs one step or more, not {steps}")
        source, prompt = source.float(), prompt.float()
        prompt_mel = self.mel(prompt)
        p, frames = prompt_mel.shape[1], source_f0.shape[1]
        prompt_f0 = fit_frames(prompt_f0.float(), p)
        if shift is None:
            shift = self.shift_for(prompt_f0, source_f0)
        shift = torch.as_tensor(shift, device=source.device).float().round().long().reshape(-1)
        shift = shift.expand(source.shape[0])
        bins = torch.cat([self.bins(prompt_f0), self.bins(source_f0, shift)], dim=1)
        half = source.is_cuda and half is not False
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            words = torch.cat([fit_frames(self.content(prompt, c.sample_rate), p),
                               fit_frames(self.content(source, c.sample_rate), frames)], dim=1)  # fmt: skip
            cond = self.cond_emb(words + self.f0_encoder(bins))
            mel = self.sample(cond, prompt_mel, c.steps if steps is None else steps,
                              c.guidance if guidance is None else guidance, noise, generator)  # fmt: skip
        wave = self.vocoder(mel.float().transpose(1, 2))
        return fit_frames(wave, source.shape[-1]), shift


# -------------------------------------------------------------------------------------- weights --
_DTYPES = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
           "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
           "BOOL": torch.bool}


def read_safetensors(path: str, prefix: str = "") -> dict:
    """The tensors of a ``.safetensors`` file whose names start with ``prefix``, with the prefix taken off. The
    format is a length, a JSON table of names, types, shapes and places, and then the numbers themselves."""
    out = {}
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        table = json.loads(handle.read(size))
        for name, entry in table.items():
            if name == "__metadata__" or not name.startswith(prefix):
                continue
            start, end = entry["data_offsets"]
            handle.seek(8 + size + start)
            dtype, raw = _DTYPES[entry["dtype"]], bytearray(handle.read(end - start))
            values = torch.frombuffer(raw, dtype=dtype) if raw else torch.empty(0, dtype=dtype)  # an empty tensor
            out[name[len(prefix) :]] = values.reshape(entry["shape"]).clone()
    return out


def load_teacher(device=None, repo: str = TEACHER_REPO, revision: str = TEACHER_REVISION,
                 whisper_repo: str = WHISPER_REPO, whisper_revision: str = WHISPER_REVISION) -> Teacher:  # fmt: skip
    """The published converter and the encoder it listens with, from the Hub (2.8 GB and 0.3 GB, cached),
    strict about every weight."""
    from huggingface_hub import hf_hub_download

    model = Teacher()
    path = hf_hub_download(repo, TEACHER_FILE, revision=revision)
    model.load_converter(torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"])
    words = read_safetensors(hf_hub_download(whisper_repo, "model.safetensors", revision=whisper_revision),
                             prefix="model.encoder.")  # fmt: skip
    model.content.load_state_dict(words, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval().to(device or "cpu")


__all__ = [
    "TEACHER_FILE",
    "TEACHER_REPO",
    "TEACHER_REVISION",
    "WHISPER_REPO",
    "WHISPER_REVISION",
    "Teacher",
    "TeacherConfig",
    "WhisperContent",
    "fit_frames",
    "load_teacher",
    "read_safetensors",
    "sinc_resample",
    "whisper_features",
]
