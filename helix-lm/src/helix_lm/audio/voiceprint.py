# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Whose voice is this: a published speaker model, as a judge.

The singing model has a speaker encoder of its own, trained in the same run and on the same frames. It is what
the model is conditioned on, and for that it is the right tool. As a judge of the run's output it is the wrong
one: it has heard a few dozen singers, it is trained together with the model it would be judging, and before
the training stage it knows nothing at all. The pairs a teacher makes (:mod:`helix_lm.music.distill`) have to
be checked for their voice before that stage starts.

So this is a judge from outside: ECAPA-TDNN (Desplanques et al., 2020) as SpeechBrain published it,
``speechbrain/spkrec-ecapa-voxceleb`` (Apache-2.0), trained on 7,205 speakers to tell voices apart. The
network and its features are written against the released file, so its weights load by name and nothing of
SpeechBrain is needed. Run on the same clips as SpeechBrain's own code, the embeddings agree to one part in
half a million (``docs/TRISTREAM.md`` section 18).

What it can and cannot do was measured before it was given any work, on 14 singers of VocalSet who each sang
and also read their words:

* speech against speech, two stretches of one spoken take: it finds the speaker every time (their own take
  at 0.61, the others at 0.13);
* singing against speech: from a sung take it puts the singer's own spoken take first in 20 % of 55 takes,
  where chance is 7 %. It gets the sex right in 82 %;
* singing against singing: two takes of one singer are at 0.42, takes of two singers at 0.33.

It was trained on speech, and a sung vowel is mostly the vowel and the technique to it. So it is used where
both sides are speech, or as one comparison among several (is this nearer to the voice asked for than to
the voice it came from), and never to say that a sung rendition is a given person. The long-run spectrum
(:func:`helix_lm.music.distill.timbre`) does as well on the singers and needs no weights, and is what the
teacher's pairs are judged by.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .teacher import sinc_resample

VOICEPRINT_REPO = "speechbrain/spkrec-ecapa-voxceleb"
VOICEPRINT_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
VOICEPRINT_RATE = 16000


def filterbank(mels: int = 80, n_fft: int = 400, sample_rate: int = 16000) -> torch.Tensor:
    """``(n_fft // 2 + 1, mels)`` triangles on the mel scale, as the model's own feature code makes them: each
    as wide on both sides as the distance to the centre below it, and none of them normalised."""
    to_mel = lambda hz: 2595 * math.log10(1 + hz / 700)  # noqa: E731
    mel = torch.linspace(to_mel(0.0), to_mel(sample_rate / 2), mels + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    band = (hz[1:] - hz[:-1])[:-1]
    centre = hz[1:-1]
    freqs = torch.linspace(0, sample_rate // 2, n_fft // 2 + 1)
    slope = (freqs[None] - centre[:, None]) / band[:, None]
    return torch.minimum(slope + 1.0, -slope + 1.0).clamp(min=0).T


def features(wave: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """``wave (B, N)`` at 16 kHz -> ``(B, T, mels)``: the power in each mel band of 25 ms Hamming windows every
    10 ms, in dB with a floor 80 dB under each clip's loudest value, each band's mean over the clip taken off."""
    window = torch.hamming_window(400, device=wave.device)
    spec = torch.stft(wave.float(), 400, 160, 400, window, center=True, pad_mode="constant", return_complex=True)
    power = spec.real.pow(2) + spec.imag.pow(2)
    banks = power.transpose(1, 2) @ bank.to(power)
    db = 10.0 * torch.log10(banks.clamp(min=1e-10))
    db = torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 80.0)
    return db - db.mean(1, keepdim=True)


class _Conv(nn.Module):
    """A convolution that keeps the length, its edges mirrored; named as in the released file."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 1, dilation: int = 1):
        super().__init__()
        self.pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, self.pad), mode="reflect") if self.pad else x)


class _Norm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _TDNN(nn.Module):
    def __init__(self, inputs: int, outputs: int, kernel: int = 1, dilation: int = 1):
        super().__init__()
        self.conv = _Conv(inputs, outputs, kernel, dilation)
        self.norm = _Norm(outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.relu(self.conv(x)))


class _Res2Net(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, scale: int = 8):
        super().__init__()
        self.scale = scale
        self.blocks = nn.ModuleList(_TDNN(channels // scale, channels // scale, kernel, dilation)
                                    for _ in range(scale - 1))  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, last = [], None
        for i, part in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                last = part
            elif i == 1:
                last = self.blocks[0](part)
            else:
                last = self.blocks[i - 1](part + last)
            out.append(last)
        return torch.cat(out, dim=1)


class _Squeeze(nn.Module):
    def __init__(self, channels: int, inner: int = 128):
        super().__init__()
        self.conv1 = _Conv(channels, inner)
        self.conv2 = _Conv(inner, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv2(F.relu(self.conv1(x.mean(dim=2, keepdim=True))))) * x


class _Block(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int):
        super().__init__()
        self.tdnn1 = _TDNN(channels, channels)
        self.res2net_block = _Res2Net(channels, kernel, dilation)
        self.tdnn2 = _TDNN(channels, channels)
        self.se_block = _Squeeze(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x)))) + x


class _Pool(nn.Module):
    """The mean and the spread of each channel over time, each frame weighted by how much it says."""

    def __init__(self, channels: int, inner: int = 128):
        super().__init__()
        self.tdnn = _TDNN(channels * 3, inner)
        self.conv = _Conv(inner, channels)

    @staticmethod
    def _stats(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (weight * x).sum(2)
        return mean, torch.sqrt((weight * (x - mean[..., None]).pow(2)).sum(2).clamp(1e-12))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = x.shape[-1]
        mean, std = self._stats(x, torch.full_like(x[:, :1], 1.0 / frames))
        seen = torch.cat([x, mean[..., None].expand(-1, -1, frames), std[..., None].expand(-1, -1, frames)], dim=1)
        weight = F.softmax(self.conv(torch.tanh(self.tdnn(seen))), dim=2)
        return torch.cat(self._stats(x, weight), dim=1)[..., None]


class Voiceprint(nn.Module):
    """``forward(wave (B, N), sample_rate)`` -> ``(B, size)``: a voice as a vector. Two sounds of one voice give
    vectors that point the same way; :meth:`likeness` is the cosine between them."""

    def __init__(self, mels: int = 80, channels: int = 1024, size: int = 192):
        super().__init__()
        self.blocks = nn.ModuleList([_TDNN(mels, channels, 5, 1)]
                                    + [_Block(channels, 3, dilation) for dilation in (2, 3, 4)])  # fmt: skip
        self.mfa = _TDNN(channels * 3, channels * 3)
        self.asp = _Pool(channels * 3)
        self.asp_bn = _Norm(channels * 6)
        self.fc = _Conv(channels * 6, size)
        self.register_buffer("bank", filterbank(mels), persistent=False)

    @classmethod
    def tiny(cls, seed: int = 0) -> Voiceprint:
        """A small model with made-up weights, for tests that need the shapes."""
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            model = cls(channels=32, size=16)
        finally:
            torch.random.set_rng_state(state)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model.eval()

    def forward(self, wave: torch.Tensor, sample_rate: int = 24000) -> torch.Tensor:
        if wave.shape[-1] < sample_rate // 10:  # its convolutions mirror their edges: a few frames are too few
            raise ValueError("the speaker model takes a tenth of a second of sound or more")
        wave = sinc_resample(wave.float(), sample_rate, VOICEPRINT_RATE)
        x = features(wave, self.bank).transpose(1, 2)
        kept = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i:
                kept.append(x)
        x = self.asp_bn(self.asp(self.mfa(torch.cat(kept, dim=1))))
        return self.fc(x)[..., 0]

    @torch.no_grad()
    def likeness(self, a: torch.Tensor, b: torch.Tensor, sample_rate: int = 24000) -> torch.Tensor:
        """How alike the voices of ``a (B, N)`` and ``b (B, M)`` are, ``(B,)`` from -1 to 1."""
        return F.cosine_similarity(self(a, sample_rate), self(b, sample_rate), dim=-1)


def load_voiceprint(device=None, repo: str = VOICEPRINT_REPO, revision: str = VOICEPRINT_REVISION) -> Voiceprint:
    """The published model from the Hub (83 MB, cached), strict about every weight."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "embedding_model.ckpt", revision=revision)
    model = Voiceprint()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval().to(device or "cpu")


__all__ = ["VOICEPRINT_REPO", "VOICEPRINT_REVISION", "Voiceprint", "features", "filterbank", "load_voiceprint"]
