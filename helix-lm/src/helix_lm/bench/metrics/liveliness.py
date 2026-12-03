# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
How alive a voice's tone is, read against a real take: how much each part of the spectrum moves over a
performance (its global variance, as Toda, Black and Tokuda measured over-smoothed speech in 2007), and how much
the spectral envelope warbles at 2 to 13 Hz.

A conversion whose top band (4 kHz and up: the breaths, the s and the t, the air) moves less than the take it was
made from sounds flat, however clean it is: a colder flow sampler gives exactly that. One whose vowels' envelope
(below 4 kHz) warbles more than that take's sounds wavy. Both are ratios to the take the conversion was made from
(it keeps that performance: its breaths, its consonants, its vibrato), so 1 is a real singer's. Against another
singer's take the ratios would also count how differently the two sang.
"""

from __future__ import annotations

import math

import torch

from ...audio.singing import estimate_f0

TOP_HZ = 4000.0  # the top band starts here
SHORT_S, LONG_S = 0.075, 0.5  # the warble is what moves faster than half a second and slower than 75 ms


def log_mel(wave: torch.Tensor, sample_rate: int, n_fft: int = 1024, bands: int = 100) -> tuple:
    """``(T, bands)`` natural-log mel power of ``wave`` (a hop of a quarter window), the band centres in Hz, and
    the frame rate."""
    from ...audio.codec import mel_filterbank

    hop = n_fft // 4
    wave = wave.reshape(-1).float().cpu()  # a measure: a wave on the card is read here
    if wave.numel() < n_fft:
        wave = torch.nn.functional.pad(wave, (0, n_fft - wave.numel()))
    spec = torch.stft(wave, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs().pow(2)
    bank = mel_filterbank(sample_rate, n_fft, bands, wave.device)
    hz = torch.arange(bank.shape[1], dtype=torch.float32) * sample_rate / n_fft
    centres = (bank * hz).sum(1) / bank.sum(1).clamp(min=1e-9)
    return torch.log((bank @ spec).clamp(min=1e-8)).T, centres, sample_rate / hop


def _voiced(wave: torch.Tensor, sample_rate: int, frames: int, rate: float) -> torch.Tensor:
    f0 = estimate_f0(wave.reshape(1, -1).float().cpu(), sample_rate, rate)[0]
    voiced = torch.zeros(frames, dtype=torch.bool)
    n = min(frames, f0.numel())
    voiced[:n] = f0[:n] > 0
    return voiced


def tone_movement(wave: torch.Tensor, sample_rate: int) -> dict:
    """How much the log-mel moves over the voiced frames (its standard deviation in time), averaged over the bands
    below 1 kHz, from 1 to 4 kHz, and from 4 kHz up. NaN with fewer than ten voiced frames."""
    lm, centres, rate = log_mel(wave, sample_rate)
    voiced = _voiced(wave, sample_rate, lm.shape[0], rate)
    if int(voiced.sum()) < 10:
        return {"low": math.nan, "mid": math.nan, "top": math.nan}
    spread = lm[voiced].std(0)
    groups = {"low": centres < 1000.0, "mid": (centres >= 1000.0) & (centres < TOP_HZ), "top": centres >= TOP_HZ}
    return {name: float(spread[sel].mean()) if bool(sel.any()) else math.nan for name, sel in groups.items()}


def warble(wave: torch.Tensor, sample_rate: int, keep: int = 12) -> float:
    """How much the spectral envelope of the voice below 4 kHz (where the vowels are: the log-mel there smoothed
    across bands to its first ``keep`` cosine terms, so the harmonics moving with the melody are not counted) moves
    at 2 to 13 Hz over the voiced frames. The top band is left out: its breaths and consonants are
    :func:`tone_movement`'s, and a vowel that wavers is not a consonant that comes through."""
    lm, centres, rate = log_mel(wave, sample_rate)
    voiced = _voiced(wave, sample_rate, lm.shape[0], rate)
    if int(voiced.sum()) < 50:
        return math.nan
    lm = lm[:, centres < TOP_HZ]
    m = lm.shape[1]
    i = torch.arange(m, dtype=torch.float32)
    basis = torch.stack([torch.cos(math.pi * j * (i + 0.5) / m) for j in range(keep)], 1)  # (m, keep)
    envelope = lm[voiced] @ torch.linalg.pinv(basis).T @ basis.T  # the projection on the smooth shapes
    x = (envelope - envelope.mean(0)).T[None]  # (1, m, T)

    def mean_over(seconds: float) -> torch.Tensor:
        width = max(1, int(round(seconds * rate))) | 1
        return torch.nn.functional.avg_pool1d(x, width, 1, width // 2, count_include_pad=False)

    return float((mean_over(SHORT_S) - mean_over(LONG_S)).std())


def liveliness_metrics(pred: torch.Tensor, ref: torch.Tensor, sample_rate: int) -> dict:
    """``pred`` against ``ref`` (for a conversion, the take it was made from): the ratios of the top band's
    movement and of the warble, and how far the two are from the real take's (``|log|`` of each, summed: 0 is
    theirs)."""
    p, r = tone_movement(pred, sample_rate)["top"], tone_movement(ref, sample_rate)["top"]
    top = p / r if r > 0 and math.isfinite(p) and math.isfinite(r) else math.nan
    pw, rw = warble(pred, sample_rate), warble(ref, sample_rate)
    wobbly = pw / rw if rw > 0 and math.isfinite(pw) and math.isfinite(rw) else math.nan
    known = [abs(math.log(v)) for v in (top, wobbly) if math.isfinite(v) and v > 0]
    return {"top_movement_ratio": top, "warble_ratio": wobbly, "liveliness_error": sum(known) if known else math.nan}


__all__ = ["liveliness_metrics", "log_mel", "tone_movement", "warble"]
