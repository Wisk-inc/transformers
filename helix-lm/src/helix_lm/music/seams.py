# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Seamless joins: every place the conversion cuts, pastes, fades or switches audio.

Measured on a produced 40 s test song (docs/TRISTREAM.md section 19), the joins that made audible seams were the
long equal-gain crossfades between chunks rendered apart (a level dip of up to 8 dB, and comb notches where two
renders of one note disagree in phase), the glitch repair's copy of the last good audio (a jump at the start of
every repaired dropout, and one repair for every sample of a dropout), the 10 ms ducking of the band (2 dB lost in
10 ms at every vocal onset) and a band moved by the phase vocoder that stopped 20 ms before its end. The helpers
here follow four rules:

* **the crossfade law follows the correlation** of the two sides (:func:`fade_gains`): equal gain for copies of
  one signal, equal power for unrelated ones, in between for in between, so the level never dips or bulges;
* **align before fading** (:func:`best_lag`): a small shift, bounded so the global grid is kept, puts two renders
  of one note in phase;
* **cut where it is quiet** (:func:`quiet_point`): between notes, or in a consonant, where a seam has nothing to
  be heard against, with a short fade there in place of a long one across a held vowel;
* **bridge with the signal's own period** (:func:`bridge`): a hole or a click is filled from its two sides by
  continuing each side's waveform one period at a time, which is continuous by construction.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------- the crossfade --
def fade_gains(n: int, rho: float = 0.0, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fade_out, fade_in)`` of ``n`` samples whose sum keeps the level of two signals with correlation
    ``rho``: ``out**2 + in**2 + 2 * rho * out * in == 1`` all along. ``rho = 1`` (copies) is the equal-gain
    raised cosine, ``rho = 0`` (unrelated renders) is equal power. A negative correlation is taken as none."""
    rho = min(1.0, max(0.0, float(rho)))
    if n <= 0:
        empty = torch.zeros(0, device=device)
        return empty, empty
    s = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, math.pi, n, device=device))
    norm = (s.pow(2) + (1 - s).pow(2) + 2 * rho * s * (1 - s)).sqrt()
    return (1 - s) / norm, s / norm


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Normalized correlation of two equal-length signals (0 when either is silent)."""
    a, b = a.double(), b.double()
    den = math.sqrt(float(a.pow(2).sum()) * float(b.pow(2).sum()))
    return float((a * b).sum()) / den if den > 1e-12 else 0.0


def best_lag(a: torch.Tensor, b: torch.Tensor, max_lag: int) -> tuple[int, float]:
    """The shift of ``b`` (positive: later) within ``max_lag`` samples that best lines it up with ``a`` (both the
    same stretch of a track, rendered twice), and the normalized correlation at that shift."""
    n = min(a.numel(), b.numel())
    if n < 8 or max_lag <= 0:
        return 0, correlation(a[:n], b[:n])
    a, b = a[:n].double(), b[:n].double()
    size = 1 << (2 * n - 1).bit_length()
    cc = torch.fft.irfft(torch.fft.rfft(a, size) * torch.fft.rfft(b, size).conj(), size)
    lags = torch.arange(-max_lag, max_lag + 1, device=a.device)
    values = cc[lags % size]
    # the overlap shrinks with the shift: normalize by the energy of the parts that meet
    ea, eb = F.pad(a.pow(2).cumsum(0), (1, 0)), F.pad(b.pow(2).cumsum(0), (1, 0))
    norms = []
    for lag in lags.tolist():
        if lag >= 0:
            norms.append(float((ea[n] - ea[lag]) * eb[n - lag]))
        else:
            norms.append(float(ea[n + lag] * (eb[n] - eb[-lag])))
    norm = torch.tensor(norms, dtype=torch.float64, device=a.device).clamp(min=1e-18).sqrt()
    # of lags that line the two up equally well (a steady tone, a silence), the smallest: a shift nobody needs
    # only moves the render off the grid
    score = values / norm - 1e-9 * lags.abs().double()
    k = int(score.argmax())
    return -int(lags[k]), float(score[k])  # cc[k] pairs a[i + k] with b[i]: b is -k samples late


def quiet_point(a: torch.Tensor, b: torch.Tensor, window: int, lo: int = 0, hi: int | None = None) -> int:
    """The centre of the quietest ``window`` samples of ``a`` and ``b`` together, between ``lo`` and ``hi``:
    where a cut has the least to be heard against (a gap, a consonant, a note's tail)."""
    n = min(a.numel(), b.numel())
    hi = n if hi is None else min(hi, n)
    window = max(1, min(window, hi - lo))
    power = (a[:n].double().pow(2) + b[:n].double().pow(2))[lo:hi]
    sums = F.pad(power.cumsum(0), (1, 0))
    energy = sums[window:] - sums[:-window]
    return lo + int(energy.argmin()) + window // 2


def shift(wave: torch.Tensor, lag: int) -> torch.Tensor:
    """``wave`` moved ``lag`` samples later (earlier when negative), at its own length, edges filled with zeros."""
    if lag == 0:
        return wave
    if lag > 0:
        return F.pad(wave[..., : wave.shape[-1] - lag], (lag, 0))
    return F.pad(wave[..., -lag:], (0, -lag))


def splice(a: torch.Tensor, b: torch.Tensor, sample_rate: int, fade_ms: float = 40.0, max_shift_ms: float = 2.0,
           margin: float = 0.2) -> tuple[torch.Tensor, dict]:
    """Two renders of one stretch, ``a`` (the end of what came before) and ``b`` (the start of what comes next),
    the same length, joined into one: ``b`` shifted (at most ``max_shift_ms``) into line with ``a``; the cut
    placed at the quietest point away from the edges (``margin`` of the length on each side, where a render
    starting from nothing or running out is least reliable); a ``fade_ms`` crossfade there by the law of the
    two sides' correlation. Returns ``(joined, info)``; ``info["lag"]`` is the shift given to ``b``."""
    n = min(a.numel(), b.numel())
    late, peak = best_lag(a[:n], b[:n], int(max_shift_ms / 1000 * sample_rate))
    lag = -late
    b = shift(b[:n], lag)
    fade = max(2, min(int(fade_ms / 1000 * sample_rate), n // 2))
    lo, hi = int(margin * n), n - int(margin * n)
    if hi - lo < fade:
        lo, hi = 0, n
    centre = quiet_point(a[:n], b, fade, lo, hi)
    start = max(0, min(n - fade, centre - fade // 2))
    rho = correlation(a[start : start + fade], b[start : start + fade])
    g_out, g_in = fade_gains(fade, rho, a.device)
    out = torch.cat([a[:start], a[start : start + fade] * g_out + b[start : start + fade] * g_in, b[start + fade :]])
    return out, {"lag": lag, "peak": peak, "rho": rho, "cut": start + fade // 2}


# ----------------------------------------------------------------------------------------- the bridge --
def period_of(x: torch.Tensor, sample_rate: int, f_min: float = 70.0, f_max: float = 600.0) -> int:
    """The waveform's period in samples (the best autocorrelation lag for ``f_min``-``f_max`` Hz); for a noise
    or a stretch too short to tell, the shortest period allowed (a repeat that short is heard as nothing)."""
    lo, hi = int(sample_rate / f_max), int(sample_rate / f_min)
    if x.numel() < hi + hi // 2:
        return max(1, lo)
    x = x.double() - x.double().mean()
    size = 1 << (2 * x.numel() - 1).bit_length()
    spec = torch.fft.rfft(x, size)
    ac = torch.fft.irfft(spec * spec.conj(), size)[: hi + 1]
    counts = torch.arange(x.numel(), x.numel() - hi - 1, -1, dtype=torch.float64, device=x.device)
    ac = ac / counts / (ac[0] / x.numel() + 1e-18)
    k = int(ac[lo : hi + 1].argmax()) + lo
    return k if float(ac[k]) > 0.3 else max(1, lo)


def extend(context: torch.Tensor, length: int, period: int) -> torch.Tensor:
    """``length`` samples continuing ``context`` by repeating its last ``period`` samples (a periodic voice is
    continued in phase; the first sample follows the context's last as its own next sample would)."""
    last = context[-period:]
    if last.numel() == 0:
        return context.new_zeros(length)
    # a context shorter than the period gives fewer samples than the period: repeat what there is
    return last.repeat(-(-length // last.numel()))[:length]


def bridge(x: torch.Tensor, a: int, b: int, sample_rate: int, edge: int | None = None,
           context_ms: float = 45.0) -> torch.Tensor:  # fmt: skip
    """``x`` with ``[a, b)`` filled from its two sides: the left continued forward and the right continued
    backward by their own periods, crossfaded across the gap by the equal-gain law (two continuations of one
    sound are alike), and ``edge`` samples blended into the original at each end."""
    n = x.numel()
    edge = int(0.0025 * sample_rate) if edge is None else edge
    a0, b0 = max(0, a - edge), min(n, b + edge)
    span = b0 - a0
    if span <= 0:
        return x
    ctx = int(context_ms / 1000 * sample_rate)
    left = x[max(0, a0 - ctx) : a0]
    right = x[b0 : min(n, b0 + ctx)]
    parts = []
    if left.numel() >= 8:
        parts.append(("left", extend(left, span, period_of(left, sample_rate))))
    if right.numel() >= 8:
        back = right.flip(0)
        parts.append(("right", extend(back, span, period_of(back, sample_rate)).flip(0)))
    if not parts:
        return x
    if len(parts) == 2:  # two continuations of one sound: by the law of how alike they came out
        g_out, g_in = fade_gains(span, correlation(parts[0][1], parts[1][1]), x.device)
        fill = parts[0][1] * g_out + parts[1][1] * g_in
    else:
        side, fill = parts[0]
        if side == "left":  # nothing after: the sound is let go over the span, not cut
            fill = fill * fade_gains(span, 1.0, x.device)[0]
        else:
            fill = fill * fade_gains(span, 1.0, x.device)[1]
    w = torch.ones(span, device=x.device)
    e = min(edge, span // 2)
    if e > 0:
        ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0.0, math.pi, e, device=x.device))
        if a0 > 0:
            w[:e] = ramp
        if b0 < n:
            w[-e:] = ramp.flip(0)
    out = x.clone()
    out[a0:b0] = x[a0:b0] * (1 - w) + fill * w
    return out


def runs(positions: torch.Tensor, gap: int) -> list[tuple[int, int]]:
    """Sample positions grouped into ``(first, last + 1)`` runs; positions closer than ``gap`` share a run."""
    if positions.numel() == 0:
        return []
    p = positions.flatten().sort().values.tolist()
    out, a, last = [], p[0], p[0]
    for q in p[1:]:
        if q - last > gap:
            out.append((a, last + 1))
            a = q
        last = q
    out.append((a, last + 1))
    return out


# -------------------------------------------------------------------------------------- the switches --
def smooth_gate(gate: torch.Tensor, sample_rate: int, edge_ms: float = 20.0) -> torch.Tensor:
    """A 0..1 gate ``(N,)`` with every edge a raised cosine about ``edge_ms`` long (a moving Hann average; a
    gate that is already smooth stays nearly the same)."""
    k = max(3, int(edge_ms / 1000 * sample_rate)) | 1
    window = torch.hann_window(k + 2, periodic=False, device=gate.device)[1:-1]
    window = window / window.sum()
    padded = F.pad(gate.float()[None, None], (k // 2, k // 2), mode="replicate")
    return F.conv1d(padded, window[None, None])[0, 0].clamp(0, 1)


def taper_end(x: torch.Tensor, sample_rate: int, ms: float = 30.0, start: bool = False) -> torch.Tensor:
    """``x`` with its last (or first) ``ms`` faded by a raised cosine: for a stream cut at the end of a
    track while it still sounds (a reverb tail, a band moved by a phase vocoder)."""
    k = min(x.shape[-1], int(ms / 1000 * sample_rate))
    if k < 2:
        return x
    ramp = 0.5 + 0.5 * torch.cos(torch.linspace(0.0, math.pi, k, device=x.device))
    out = x.clone()
    if start:
        out[..., :k] = out[..., :k] * ramp.flip(0)
    else:
        out[..., -k:] = out[..., -k:] * ramp
    return out


__all__ = ["best_lag", "bridge", "correlation", "extend", "fade_gains", "period_of", "quiet_point", "runs", "shift",
           "smooth_gate", "splice", "taper_end"]
