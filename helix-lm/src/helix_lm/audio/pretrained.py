# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The pretrained backend: frames, content codes and sound from models that were trained elsewhere, at scale.

The codec in :mod:`codec` is trained inside a run, from nothing, with half of the run's GPU hours and whatever
audio the run prepared. How well a consonant, a breath or a belted note comes out is then decided by those few
hours. :class:`MelCodec` stands where that codec stood and needs no training:

* **frames** are a log-mel spectrogram (100 bands, 93.75 a second at 24 kHz), brought to about zero mean and
  unit variance. A flow model over mel frames is the usual choice of the zero-shot systems (Voicebox, F5-TTS,
  Seed-VC), and the frame is 10.7 ms where the codec's was 40 ms;
* **sound** comes from BigVGAN v2 (:mod:`vocoder`; NVIDIA, MIT), which turns mel frames into a waveform;
* **content codes** come from HuBERT base (:mod:`content`; Meta, Apache-2.0): its ninth layer's features, cut
  into units by a k-means fitted on the run's own audio, then laid on the mel frames' time line;
* a small :class:`~helix_lm.audio.content.FrameReader`, trained beside the singing model, reads the units and
  the pitch back from frames, for the checks on what a training step would produce.

It answers the same calls as :class:`~helix_lm.audio.codec.AudioCodec` (``listen``, ``decode_frames``,
``content``, ``read``, ``energy``, ``encode`` and a ``config`` with ``dim``, ``frame_rate``, ``codebook_size``),
so the training program, the converter, the fail-safe loop and the benchmark work with either. The file a run
saves holds everything (the vocoder's weights, the content model's nine layers, the units), so a model can be
used later without fetching anything.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from .content import ContentConfig, ContentEncoder, FrameReader, load_hubert, nearest_units
from .singing import PITCH_BINS
from .vocoder import BigVGAN, VocoderConfig, load_bigvgan, log_mel, slaney_mel_basis

#: what a tiny stand-in is built from (tests and dry runs: random weights, nothing downloaded)
TINY_VOCODER = {
    "initial_channels": 128,
    "block_kernels": (3,),
    "block_dilations": ((1, 3),),
}
TINY_CONTENT = {"conv_dim": 24, "hidden": 32, "heads": 4, "mlp": 64, "layers": 2, "pos_kernel": 16, "pos_groups": 4}


@dataclass
class MelCodecConfig:
    sample_rate: int = 24000
    codebook_size: int = 2048
    mel_mean: float = -4.6  # of the log-mel of sung and spoken audio; the units stage measures the run's own
    mel_std: float = 2.6
    reader_dim: int = 384
    num_codebooks: int = 1
    vocoder: dict = field(default_factory=dict)  # VocoderConfig fields that differ from the published model
    content: dict = field(default_factory=dict)  # ContentConfig fields that differ from HuBERT base

    @property
    def dim(self) -> int:
        return VocoderConfig(**self.vocoder).num_mels

    @property
    def hop(self) -> int:
        return VocoderConfig(**self.vocoder).hop

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop


def _resample(waves: torch.Tensor, length: int) -> torch.Tensor:
    """``waves (B, N)`` at ``length`` samples by cutting the spectrum: exact and band-limited."""
    n = waves.shape[-1]
    if length == n:
        return waves
    spectrum = torch.fft.rfft(waves.float(), dim=-1)
    bins = length // 2 + 1
    if bins > spectrum.shape[-1]:
        fill = spectrum.new_zeros(*spectrum.shape[:-1], bins - spectrum.shape[-1])
        spectrum = torch.cat([spectrum, fill], dim=-1)
    return torch.fft.irfft(spectrum[..., :bins], n=length, dim=-1) * (length / n)


def units_id(units: torch.Tensor) -> str:
    """A short fingerprint of fitted content units. A singing model learns what each unit number means, so it is
    tied to the units it was trained on: the run writes this beside the codec and the model, and refuses a model
    with a codec whose units are other ones (2.9.2; until then a refit, or a codec kept from another session,
    went on silently and taught the model other meanings for the same numbers)."""
    import hashlib

    data = units.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()[:16]


class MelCodec(nn.Module):
    """Mel frames in place of codec frames, a pretrained vocoder in place of the decoder, a pretrained speech
    model's units in place of the semantic codebook. Nothing here is trained except :attr:`reader`."""

    backend = "pretrained"

    def __init__(
        self,
        config: MelCodecConfig | None = None,
        vocoder: BigVGAN | None = None,
        content: ContentEncoder | None = None,
        units: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config = c = config or MelCodecConfig()
        self.vocoder_config = VocoderConfig(**c.vocoder)
        self.vocoder = vocoder if vocoder is not None else BigVGAN(self.vocoder_config)
        self.content_encoder = content if content is not None else ContentEncoder(ContentConfig(**c.content))
        width = self.content_encoder.config.hidden
        self.register_buffer("units", torch.zeros(c.codebook_size, width) if units is None else units.float())
        fmax = self.vocoder_config.fmax or c.sample_rate / 2
        basis = slaney_mel_basis(c.sample_rate, self.vocoder_config.n_fft, c.dim, self.vocoder_config.fmin, fmax)
        self.register_buffer("mel_basis", basis, persistent=False)
        self.reader = FrameReader(c.dim, c.codebook_size, PITCH_BINS + 1, dim=c.reader_dim)
        self.vocoder.requires_grad_(False).eval()
        self.content_encoder.requires_grad_(False).eval()

    # ------------------------------------------------------------------------------- building --
    @classmethod
    def pretrained(cls, device=None, codebook_size: int = 2048) -> MelCodec:
        """With the published weights (fetched from the Hub once, then read from its cache). The units are
        empty until :meth:`set_units` is given fitted ones."""
        codec = cls(MelCodecConfig(codebook_size=codebook_size), load_bigvgan("cpu"), load_hubert("cpu"))
        return codec.to(device) if device is not None else codec

    @classmethod
    def tiny(cls, codebook_size: int = 64, seed: int = 0) -> MelCodec:
        """A stand-in of the same shape with small random networks: every call works, nothing sounds right.
        For tests and dry runs, where the point is the plumbing and no download is wanted."""
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            config = MelCodecConfig(codebook_size=codebook_size, reader_dim=32, vocoder=dict(TINY_VOCODER),
                                    content=dict(TINY_CONTENT))  # fmt: skip
            codec = cls(config)
            codec.units.copy_(torch.randn_like(codec.units))
        finally:
            torch.random.set_rng_state(state)
        return codec

    def set_units(self, centres: torch.Tensor, mel_mean: float | None = None, mel_std: float | None = None) -> None:
        """The fitted units (and, when measured, the mean and spread of the run's own log-mel)."""
        if centres.shape[0] != self.config.codebook_size:
            self.config.codebook_size = int(centres.shape[0])
            self.reader = FrameReader(self.config.dim, self.config.codebook_size, PITCH_BINS + 1,
                                      dim=self.config.reader_dim).to(centres.device)  # fmt: skip
        self.units = centres.float().to(self.mel_basis.device)
        if mel_mean is not None:
            self.config.mel_mean = float(mel_mean)
        if mel_std is not None:
            self.config.mel_std = max(float(mel_std), 1e-3)

    def state(self) -> dict:
        """What a run saves as its codec file: whole, so nothing has to be fetched to use the model later."""
        return {
            "backend": self.backend,
            "config": asdict(self.config),
            "vocoder": self.vocoder.state_dict(),
            "content": self.content_encoder.state_dict(),
            "units": self.units.detach().cpu(),
            "units_id": units_id(self.units),
        }

    @classmethod
    def from_state(cls, state: dict) -> MelCodec:
        units = state["units"]
        if not bool(torch.isfinite(units).all()) or not bool(units.abs().sum() > 0):
            raise ValueError("the codec file holds no fitted content units (not a number, or all zero): fit them "
                             "again (the units stage) or take the run's codec.pt from the Hub")
        codec = cls(MelCodecConfig(**state["config"]), units=units)
        codec.vocoder.load_state_dict(state["vocoder"])
        codec.content_encoder.load_state_dict(state["content"])
        return codec

    def train(self, mode: bool = True):
        """Only the reader ever trains; the pretrained parts stay as they were published."""
        super().train(mode)
        self.vocoder.eval()
        self.content_encoder.eval()
        return self

    # ----------------------------------------------------------------------------- the calls --
    @staticmethod
    def _flat(wave: torch.Tensor) -> torch.Tensor:
        return wave.reshape(-1, wave.shape[-1]) if wave.dim() != 2 else wave

    @torch.no_grad()
    def listen(self, wave: torch.Tensor) -> torch.Tensor:
        """``(B, N)`` or ``(B, 1, N)`` waveform -> ``(B, N // hop, dim)`` frames (the normalized log-mel)."""
        with torch.autocast(wave.device.type, enabled=False):
            mel = log_mel(self._flat(wave).float(), self.vocoder_config, self.mel_basis)
            return ((mel - self.config.mel_mean) / self.config.mel_std).transpose(1, 2)

    def mel(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames back as the log-mel the vocoder reads: ``(B, T, dim)`` -> ``(B, dim, T)``."""
        return (frames.float() * self.config.mel_std + self.config.mel_mean).transpose(1, 2)

    @torch.no_grad()
    def decode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames ``(B, T, dim)`` (real ones or a flow model's) -> waveform ``(B, 1, T * hop)``."""
        with torch.autocast(frames.device.type, enabled=False):
            return self.vocoder(self.mel(frames).clamp(min=-11.52, max=4.0))

    @torch.no_grad()
    def features(self, wave: torch.Tensor, chunk: int = 32) -> torch.Tensor:
        """The content model's features of ``(B, N)`` waveforms at this codec's rate: ``(B, T', width)``, 50 a
        second."""
        wave = self._flat(wave).float()
        target = self.content_encoder.config.sample_rate
        return self.content_encoder.features(_resample(wave, round(wave.shape[-1] * target / self.config.sample_rate)),
                                             chunk=chunk)  # fmt: skip

    def frame_index(self, frames: int, feature_frames: int, device) -> torch.Tensor:
        """For each mel frame, the content frame whose centre is nearest in time."""
        cc = self.content_encoder.config
        centre = (torch.arange(frames, device=device) + 0.5) * self.config.hop / self.config.sample_rate
        first = cc.receptive / 2 / cc.sample_rate
        index = ((centre - first) * cc.sample_rate / cc.hop).round().long()
        return index.clamp(min=0, max=max(feature_frames - 1, 0))

    @torch.no_grad()
    def content(self, wave: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
        """The content codes ``(B, T)`` of ``wave`` on the time line of ``listen(wave)``. ``frames`` is not
        needed here (the units are read from the sound, not from the mel); the codec in :mod:`codec` uses it."""
        wave = self._flat(wave)
        count = wave.shape[-1] // self.config.hop if frames is None else frames.shape[1]
        codes = nearest_units(self.features(wave), self.units)
        return codes[:, self.frame_index(count, codes.shape[1], codes.device)]

    @torch.no_grad()
    def encode(self, wave: torch.Tensor, num_codebooks: int | None = None) -> torch.Tensor:
        """``(B, 1, T)`` codes: the content units, as the one codebook this backend has."""
        return self.content(wave)[:, None]

    @torch.no_grad()
    def content_of_frames(self, frames: torch.Tensor, chunk: int = 4) -> torch.Tensor:
        """The content codes ``(B, T)`` of frames a model produced: turned into sound by the vocoder, a few
        clips at a time, and heard by the content model, as any other sound would be."""
        codes = []
        for part in frames.split(chunk):
            codes.append(self.content(self.decode_frames(part)[:, 0], part))
        return torch.cat(codes)

    def read(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(content logits (B, T, units), pitch logits (B, T, bins + 1))`` read back from frames by the
        reader; differentiable in the frames."""
        return self.reader(frames)

    def energy(self, frames: torch.Tensor) -> torch.Tensor:
        """The loudness ``(B, T)`` of frames: the mean squared mel magnitude, times a thousand so that quiet
        singing stays above the floor the source stream cuts at (1e-6)."""
        log = frames.float() * self.config.mel_std + self.config.mel_mean
        return 1e3 * torch.exp(2.0 * log.clamp(max=6.0)).mean(-1)


def codec_from_state(state: dict, device=None):
    """The codec a saved file holds, whichever kind it is: the pretrained backend, or the codec of this
    package (files written before 2.7 carry no mark and are that one)."""
    if state.get("backend") == MelCodec.backend:
        codec = MelCodec.from_state(state)
    else:
        from .codec import AudioCodec, CodecConfig

        codec = AudioCodec(CodecConfig(**state["config"]))
        codec.load_state_dict(state["codec"])
    codec = codec.eval()
    return codec.to(device) if device is not None else codec


__all__ = ["MelCodec", "MelCodecConfig", "codec_from_state", "units_id"]
