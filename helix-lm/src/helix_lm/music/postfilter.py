# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
A post-filter for generated singing, in the STFT domain:

* formant emphasis: the cepstral envelope's detail (coefficients 2 to ``lifter``) scaled by ``beta`` > 1, the
  classic remedy for the muffled, over-smoothed envelopes generative models produce;
* tilt correction: the long-term spectrum tilted to the reference's slope (dB per octave), so a converted voice is
  as bright as the target singer.

The excitation (harmonics and noise) is untouched: only the envelope changes, so pitch metrics do not move.
"""

from __future__ import annotations

import math

import torch

from ..bench.metrics.tilt import spectral_tilt


def postfilter(wave: torch.Tensor, sample_rate: int, beta: float = 1.2, lifter: int = 30,
               target_tilt_db: float | None = None, n_fft: int = 1024, hop: int = 256) -> torch.Tensor:
    x = wave.flatten().float()
    window = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=window, return_complex=True)              # (bins, frames)
    mag = spec.abs().clamp(min=1e-7)
    log = mag.log().T                                                                  # (frames, bins)
    cep = torch.fft.irfft(log, n=n_fft)
    env_cep = torch.zeros_like(cep)
    env_cep[:, :lifter] = cep[:, :lifter]
    env_cep[:, n_fft - lifter + 1 :] = cep[:, n_fft - lifter + 1 :]
    boosted = env_cep.clone()
    boosted[:, 2:lifter] *= beta
    boosted[:, n_fft - lifter + 1 : n_fft - 1] *= beta
    gain_log = torch.fft.rfft(boosted - env_cep, n=n_fft).real                       # (frames, bins)
    if target_tilt_db is not None:
        now = spectral_tilt(x, sample_rate)
        if not math.isnan(now):
            freqs = torch.fft.rfftfreq(n_fft, 1.0 / sample_rate).clamp(min=100.0)
            octaves = torch.log2(freqs / 1000.0)
            gain_log = gain_log + ((target_tilt_db - now) * octaves * math.log(10) / 20)[None]
    gain_log = gain_log - gain_log.mean(-1, keepdim=True)                             # keep the level
    out = torch.istft(spec * gain_log.T.exp(), n_fft, hop, window=window, length=x.numel())
    return out * (x.abs().max() / out.abs().max().clamp(min=1e-9))


def _cosines(bands: int, keep: int) -> torch.Tensor:
    i = torch.arange(bands, dtype=torch.float32)
    return torch.stack([torch.cos(math.pi * j * (i + 0.5) / bands) for j in range(keep)], 1)  # (bands, keep)


def _waver_power(curves: torch.Tensor, frame_rate: float, lo_hz: float, hi_hz: float) -> tuple:
    """``curves (T, K)`` mirrored at their ends (so that their start and their end meet smoothly), their spectrum
    along the time, and how much of their power lies between ``lo_hz`` and ``hi_hz`` (per frame: comparable
    between two lengths), with the weight that says where that is (soft edges of 1 Hz)."""
    t = curves.shape[0]
    mirrored = torch.cat([curves, curves.flip(0)], dim=0)
    mirrored = mirrored - mirrored.mean(0, keepdim=True)
    spec = torch.fft.rfft(mirrored, dim=0)
    freqs = torch.fft.rfftfreq(2 * t, d=1.0 / frame_rate).to(curves.device)
    rise = ((freqs - (lo_hz - 1.0)) / 1.0).clamp(0.0, 1.0)
    fall = (((hi_hz + 1.0) - freqs) / 1.0).clamp(0.0, 1.0)
    weight = torch.sin(0.5 * math.pi * torch.minimum(rise, fall)) ** 2  # 1 from lo to hi, 0 a hertz outside
    power = (spec.abs().pow(2) * weight[:, None]).sum(0) / (2 * t) ** 2
    return spec, weight, power


def calm_warble(frames: torch.Tensor, reference: torch.Tensor, frame_rate: float, bands: int, keep: int = 12,
                lo_hz: float = 2.0, hi_hz: float = 13.0) -> torch.Tensor:  # fmt: skip
    """``frames (T, D)`` (a model's log-mel frames, as normalized as ``reference``'s) with the wavering of their
    envelope over the first ``bands`` bands brought down to that of ``reference (T', D)``, the take the frames
    were made from. The envelope (the bands' first ``keep`` cosine terms) of each frame is followed in time, and
    what moves at ``lo_hz`` to ``hi_hz`` (a vowel that wavers, "rowww rows") is scaled down, term by term, to the
    reference's, never up. What moves slower (the vowel itself, a crescendo), what moves faster (onsets), the
    harmonics on the envelope and the bands above are kept.

    The B300 run's best.pt wavered 1.2 to 1.4 times as much as the take it converted, whatever its sampler (2.9.4).
    A clip shorter than a second is returned as it is."""
    t = frames.shape[0]
    if t < int(frame_rate) or reference.shape[0] < int(frame_rate) or bands < keep:
        return frames
    basis = _cosines(bands, keep).to(frames.device)
    solve = torch.linalg.pinv(basis)  # (keep, bands)
    x = frames[:, :bands].float()
    terms = x @ solve.T  # (T, keep)
    rest = x - terms @ basis.T  # the harmonics on the envelope: kept as they are
    spec, weight, power = _waver_power(terms, frame_rate, lo_hz, hi_hz)
    _, _, ref_power = _waver_power(reference[:, :bands].float().to(frames.device) @ solve.T, frame_rate, lo_hz, hi_hz)
    scale = (ref_power / power.clamp(min=1e-12)).sqrt().clamp(max=1.0)  # (keep,): only ever down
    gain = 1.0 - weight[:, None] * (1.0 - scale[None])  # (F, keep): 1 outside the band, the scale inside it
    mean = torch.cat([terms, terms.flip(0)], dim=0).mean(0, keepdim=True)
    calmed = torch.fft.irfft(spec * gain, n=2 * t, dim=0)[:t] + mean
    out = frames.clone()
    out[:, :bands] = (calmed @ basis.T + rest).to(frames.dtype)
    return out


__all__ = ["calm_warble", "postfilter"]
