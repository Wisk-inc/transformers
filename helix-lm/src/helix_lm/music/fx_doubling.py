# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Chorus, flanger and doubling: put them on a dry vocal, and teach the model to hear through them.

A chorus or a double is the voice plus copies of itself that arrive a little late and a little out of tune. Every
harmonic of the voice then meets its copy a few cents away and the two beat. Measured on 71 sung and 14 spoken
real takes at realistic settings (docs/TRISTREAM.md section 19), they put the pitch tracker more than 50 cents off
on 1.4 to 4.7 % of the frames, and add 4 to 15 cents of frame-to-frame jitter: a copy 10 to 60 ms late is still on
the old part of a vibrato or a run, and pulls the reading. Smoothing the track (a running median, a parabola fit)
brought it no closer to the clean take's. A double could not be told from a dry voice reliably either (a dry
voice's own harmonics beat by 1.6 to 3.2 dB, more than the 0.3 to 0.9 dB a realistic copy adds), and a modulated
copy cannot be subtracted. So the lever is training: :func:`doubling_batch` gives the heard input of a lesson the
effect while the target stays clean, and :func:`apply_doubling` renders one on a converted vocal when asked.

The copies are read from the dry sound at a delay that moves with time, by a four-point (Catmull-Rom)
interpolation of the shifted index. A delay that grows makes the copy flat and one that shrinks makes it sharp:
``detune = -d delay / dt``, so a delay swinging by ``a`` seconds at ``f`` Hz detunes by up to ``2 pi f a``. Each
curve is a function of absolute time, so a vocal rendered in pieces joins exactly.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

KINDS = ("chorus", "flanger", "double")
SLOTS = 6  # copies at most: four chorus voices, or a flanger's feedback taps, or a double and a triple
WAVES = 3  # the slow sinusoids a natural double's timing drift is made of


# ------------------------------------------------------------------------------------- the renderer --
def _read_at(wave: torch.Tensor, start: int, delay: torch.Tensor) -> torch.Tensor:
    """``wave (B, N)`` read ``delay (B, V, L)`` samples before the times ``start .. start + L``, by a four-point
    Catmull-Rom interpolation; zero outside the sound. Returns ``(B, V, L)``."""
    b, n = wave.shape
    v, length = delay.shape[1], delay.shape[2]
    place = torch.arange(start, start + length, device=wave.device, dtype=delay.dtype) - delay
    left = place.floor()
    frac = place - left
    left = left.long() + 2  # the sound is padded by two
    padded = F.pad(wave, (2, 3))[:, None].expand(b, v, n + 5)

    def tap(offset: int) -> torch.Tensor:
        return padded.gather(-1, (left + offset).clamp(0, n + 4))

    p0, p1, p2, p3 = tap(-1), tap(0), tap(1), tap(2)
    return p1 + 0.5 * frac * (p2 - p0 + frac * (2 * p0 - 5 * p1 + 4 * p2 - p3 + frac * (3 * (p1 - p2) + p3 - p0)))


def _render(wave: torch.Tensor, sample_rate: int, base: torch.Tensor, amp: torch.Tensor, freq: torch.Tensor,
            phase: torch.Tensor, times: torch.Tensor, gain: torch.Tensor,
            chunk: int = 1 << 18) -> torch.Tensor:  # fmt: skip
    """The copies of ``wave (B, N)``, summed: copy ``v`` is read at the delay
    ``times[v] * (base[v] + sum_i amp[v, i] * sin(2 pi freq[v, i] t + phase[v, i]))`` (seconds; ``base``,
    ``times``, ``gain`` are ``(B, V)``, the rest ``(B, V, WAVES)``) and weighted by ``gain[v]``. Done ``chunk``
    samples at a time; the curves are functions of absolute time, so the joins are exact."""
    b, n = wave.shape
    out = torch.zeros_like(wave)
    for at in range(0, n, chunk):
        t = torch.arange(at, min(n, at + chunk), device=wave.device, dtype=wave.dtype) / sample_rate
        swing = (amp[..., None] * torch.sin(2 * math.pi * freq[..., None] * t + phase[..., None])).sum(-2)
        delay = (times[..., None] * (base[..., None] + swing)).clamp(min=0.0) * sample_rate  # (B, V, L)
        copies = _read_at(wave, at, delay)
        out[:, at : at + t.numel()] = (gain[..., None] * copies).sum(1)
    return out


def _plan(kind: torch.Tensor, voices: torch.Tensor, delay_ms: torch.Tensor, detune_cents: torch.Tensor,
          rate_hz: torch.Tensor, mix_db: torch.Tensor, feedback: torch.Tensor,
          spread: torch.Tensor) -> dict:  # fmt: skip
    """The delay curves and gains of every copy for ``B`` rows of settings (all ``(B,)``; ``kind`` 0 chorus,
    1 flanger, 2 double; ``spread (B, SLOTS, 4)`` in 0..1 places the voices and phases). Returns the tensors
    :func:`_render` reads."""
    b = kind.shape[0]
    device = delay_ms.device
    slot = torch.arange(SLOTS, device=device).float()[None]  # (1, SLOTS)
    ratio = 2.0 ** (detune_cents / 1200.0) - 1.0  # the largest speed change
    base = delay_ms[:, None] / 1000.0 * torch.ones(b, SLOTS, device=device)
    amp = torch.zeros(b, SLOTS, WAVES, device=device)
    freq = torch.zeros(b, SLOTS, WAVES, device=device)
    phase = 2 * math.pi * spread[..., :WAVES]
    times = torch.ones(b, SLOTS, device=device)
    used = slot < voices[:, None]
    wet = 10 ** (mix_db / 20)

    # chorus: each voice a little apart in delay (0.6..1.4 of the setting), one sine of the rate, the swing that
    # gives the detune, never more than 80 % of the voice's own delay; the wet level shared by the voices
    chorus_base = base * (0.6 + 0.8 * spread[..., 3])
    chorus_rate = rate_hz[:, None] * (0.8 + 0.4 * spread[..., 2])
    chorus_amp = torch.minimum(ratio[:, None] / (2 * math.pi * chorus_rate.clamp(min=1e-3)), 0.8 * chorus_base)
    chorus_gain = wet[:, None] / voices[:, None].clamp(min=1).sqrt()
    # flanger: one swept delay (from 0.5 ms up to the setting), the feedback as taps at whole multiples of it
    sweep = (delay_ms[:, None] / 1000.0 - 0.0005).clamp(min=0.0) / 2
    flanger_gain = wet[:, None] * feedback[:, None] ** slot
    # double: the take again, late by the setting and drifting about it (by half to all of it) on three slow
    # sines whose speed gives the detune; a second copy (the triple) late by 1.6 times as much, on its own drift
    drift = (delay_ms[:, None] / 1000.0 * (0.5 + 0.5 * spread[..., 3])).clamp(min=0.0)  # how far the timing wanders
    double_freq = (
        ratio[:, None, None] / (2 * math.pi * drift[..., None].clamp(min=1e-4)) * (0.6 + 0.8 * spread[..., :WAVES])
    )
    double_base = base * (1.0 + 0.6 * slot)

    is_chorus, is_flanger, is_double = (kind == 0)[:, None], (kind == 1)[:, None], (kind == 2)[:, None]
    base = torch.where(is_chorus, chorus_base, torch.where(is_flanger, 0.0005 + sweep, double_base))
    amp[..., 0] = torch.where(is_chorus, chorus_amp, torch.where(is_flanger, sweep, drift))
    amp[..., 1:] = torch.where(is_double[..., None], drift[..., None].expand(b, SLOTS, WAVES - 1) / WAVES, 0.0)
    amp[..., 0] = torch.where(is_double, drift / WAVES, amp[..., 0])
    freq[..., 0] = torch.where(is_chorus, chorus_rate, rate_hz[:, None].expand(b, SLOTS))
    freq = torch.where(is_double[..., None], double_freq, freq)
    phase = torch.where(is_flanger[..., None], phase[:, :1].expand(b, SLOTS, WAVES), phase)  # one sweep for all taps
    times = torch.where(is_flanger, slot + 1.0, times)
    gain = torch.where(is_chorus, chorus_gain, torch.where(is_flanger, flanger_gain, wet[:, None]))
    gain = torch.where(is_double & (slot > 0), gain * 0.7, gain)  # the triple, a little quieter
    gain = gain * used
    return {"base": base, "amp": amp, "freq": freq, "phase": phase, "times": times, "gain": gain}


# -------------------------------------------------------------------------------------------- apply --
def _settings(params: dict, device) -> tuple[torch.Tensor, ...]:
    kind = KINDS.index(params.get("kind", "double"))
    defaults = {0: (2, 15.0, 10.0, 0.8, -6.0), 1: (1, 4.0, 8.0, 0.25, -3.0), 2: (1, 20.0, 10.0, 0.0, -6.0)}[kind]
    voices, delay, detune, rate, mix = defaults
    row = lambda value: torch.tensor([float(value)], device=device)  # noqa: E731
    return (row(kind), row(params.get("voices", voices)), row(params.get("delay_ms", delay)),
            row(params.get("detune_cents", detune)), row(params.get("rate_hz", rate)),
            row(params.get("mix_db", mix)), row(params.get("feedback", 0.0)))  # fmt: skip


def apply_doubling(vocal: torch.Tensor, sample_rate: int, params: dict | None, seed: int = 0) -> torch.Tensor:
    """
    ``vocal (N,)`` (a converted, dry lead) with the chorus, flanger or double of ``params`` (what
    :func:`detect_doubling` found: ``kind``, ``voices``, ``delay_ms``, ``detune_cents``, ``rate_hz``, ``mix_db``,
    ``feedback``) laid on it: the dry voice stays as it is and the copies are added under it. The delays are
    smooth curves of absolute time, so the result has no clicks and no steps, and a vocal rendered in pieces
    joins exactly. ``seed`` places the voices; None or an empty ``params`` gives the vocal back.
    """
    if not params or vocal.numel() == 0:
        return vocal
    kind, voices, delay, detune, rate, mix, feedback = _settings(params, vocal.device)
    g = torch.Generator().manual_seed(seed)
    spread = torch.rand(1, SLOTS, 4, generator=g).to(vocal.device)
    plan = _plan(kind, voices.clamp(1, SLOTS), delay, detune, rate, mix, feedback.clamp(-0.9, 0.9), spread)
    wave = vocal.float().reshape(1, -1)
    return (wave + _render(wave, sample_rate, **plan))[0].to(vocal.dtype)


# -------------------------------------------------------------------------------------------- batch --
def doubling_batch(waves: torch.Tensor, sample_rate: int, draw: torch.Tensor, prob: float = 1.0,
                   max_points: int = 1 << 24) -> torch.Tensor:  # fmt: skip
    """
    The training augmentation: ``waves (B, N)`` with a chorus, a flanger or a natural double, chosen and set by
    ``draw (B, 8 + 4 * SLOTS)`` uniform in [0, 1) (``draw[:, 0] < prob`` says which clips change), on the
    batch's device, every clip at once. Realistic settings for produced trap and dancehall leads:

    * double (half the clips): the take again 10 to 30 ms late, its timing drifting by half to all of that on
      slow sines, out of tune by 5 to 20 cents at the most, 3 to 9 dB under the lead; one clip in three also has
      a triple;
    * chorus (a third): 1 to 4 voices 5 to 40 ms late, swept at 0.1 to 3 Hz for 5 to 25 cents, 3 to 12 dB under;
    * flanger (the rest): one delay swept between 0.5 and 1 to 8 ms at 0.05 to 1 Hz, feedback -0.7 to 0.7 as
      taps, 0 to 6 dB under.

    The result keeps each clip's loudness (RMS) and stays under 0.95 full scale. No gradient flows through it.
    """
    with torch.no_grad():
        waves = waves.float()
        b, n = waves.shape
        if b == 0 or n == 0:
            return waves
        draw = draw.to(waves.device).float()
        chosen = draw[:, 0] < prob
        pick = draw[:, 1]
        kind = torch.where(pick < 0.5, 2, torch.where(pick < 0.83, 0, 1)).float()
        between = lambda col, lo, hi: lo + (hi - lo) * draw[:, col]  # noqa: E731
        chorus_voices = (1 + (4 * draw[:, 2]).floor()).clamp(max=4)
        double_voices = 1 + (draw[:, 2] < 0.33).float()
        voices = torch.where(kind == 0, chorus_voices, torch.where(kind == 1, float(SLOTS), double_voices))
        delay = torch.where(kind == 0, between(3, 5.0, 40.0), torch.where(kind == 1, between(3, 1.0, 8.0),
                                                                          between(3, 10.0, 30.0)))  # fmt: skip
        detune = torch.where(kind == 0, between(4, 5.0, 25.0), between(4, 5.0, 20.0))
        rate = torch.where(kind == 0, 0.1 * 30.0 ** draw[:, 5], 0.05 * 20.0 ** draw[:, 5])
        mix = torch.where(kind == 0, between(6, -12.0, -3.0), torch.where(kind == 1, between(6, -6.0, 0.0),
                                                                          between(6, -9.0, -3.0)))  # fmt: skip
        feedback = torch.where(kind == 1, between(7, -0.7, 0.7), torch.zeros_like(pick))
        spread = draw[:, 8 : 8 + 4 * SLOTS].reshape(b, SLOTS, 4)
        plan = _plan(kind, voices, delay, detune, rate, mix, feedback, spread)
        out = waves.clone()
        rows = max(1, max_points // (SLOTS * n))
        for at in range(0, b, rows):
            part = slice(at, at + rows)
            out[part] = waves[part] + _render(waves[part], sample_rate, **{k: v[part] for k, v in plan.items()})
        before = waves.pow(2).mean(-1, keepdim=True).sqrt()
        after = out.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)
        out = out * torch.where(before > 0, before / after, torch.ones_like(after))
        peak = out.abs().amax(-1, keepdim=True)
        out = torch.where(peak > 0.95, out / peak.clamp(min=1e-9) * 0.95, out)
        return torch.where(chosen[:, None], out, waves)





#: the columns of ``draw`` that :func:`doubling_batch` reads
DRAWS = 8 + 4 * SLOTS

__all__ = ["DRAWS", "KINDS", "apply_doubling", "doubling_batch"]
