# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Colour on a produced vocal: saturation and clipping, a telephone or lo-fi band limit, heavy compression.

Dancehall and trap leads come out of separation with the chain they were mixed with: a saturator or a clipper,
a band-pass for the "phone" lines, and one or two fast compressors that take 10 to 20 dB off the peaks. This
module has, for that family of effects:

* :func:`detect_color` measures what is on a vocal: how hard it was driven (the crest factor inside a frame, flat
  tops), where its band stops (high-pass and low-pass corners, the fundamental of the voice taken into account),
  and how squashed it is (crest factor over the take, the range of its short-term level, how far the floor
  between lines was lifted);
* :func:`color_batch` puts the colour on the heard input of a training batch, on the batch's own device: a soft
  clip, a hard clip, tape (asymmetric, a little dull, a little wow), bit and rate reduction, a telephone
  band-pass, and heavy compression that lifts breaths, mouth clicks and a bleed bed between the lines;
* :func:`apply_color` puts a measured colour back on a converted dry vocal, on the whole vocal at once;
* :func:`quiet_between_lines` is a look-ahead downward expander for the separated vocal before conversion, so
  what the compressor lifted between lines is not converted as sung material;
* :func:`restore_fundamental` gives the pitch tracker back a fundamental a telephone high-pass took away.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..audio.yin import yin_f0
from .regularize import music_bleed

#: the columns of ``draw`` that :func:`color_batch` reads
COLOR_DRAWS = 28
#: the kinds of saturation, in the order :func:`color_batch` and :func:`apply_color` number them
SATURATION_KINDS = ("none", "soft", "hard", "tape", "crush")

# the lines between dry and coloured, set on 85 dry VocalSet takes (71 sung, 14 spoken) against the same takes
# coloured at known settings
DWELL_DRY = 0.006           # the middle share of a loud 20 ms frame's samples within 3% of its peak, dry
DWELL_LINE = 0.035          # over this a take is saturated (the dry takes reach 0.033)
CLIP_SHARE = 5e-4           # the share of loud samples on the take's extremes above which it is clipped (dry: 0)
LOW_OVER_F0 = 1.8           # harmonics that start this far over the lowest sung pitch: a high-pass
HIGH_EDGE_DB = 30.0         # the band stops where the long-term spectrum is 30 dB under its top
HIGH_FLOOR_DB = -75.0       # the long-term spectrum at 11 kHz this far under its top: a low-pass (dry: -73 at least)
HIGH_FALL_DB = 34.0         # or this much fall from 4 to 11 kHz (dry: 33 at most)
LRA_LINE = 6.5              # dB: a short-term level range under this is compressed (dry: 7.3 at least)
FLOOR_LINE = -24.0          # dB under the loud level: unvoiced frames louder than this were lifted (dry: 3 of 85)
HIGH_CORNER = 1.0           # the low-pass corner is where the spectrum is 30 dB under its top (3.6, 3.2, 2.5 kHz
                            # measured, the middle of 13 takes, at 3.4, 3 and 2.5 kHz set)


# ------------------------------------------------------------------------------------------ helpers --
def _rows(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    single = x.dim() == 1
    return (x[None] if single else x).float(), single


def _size(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


def _band_gain(freqs: torch.Tensor, low: torch.Tensor, high: torch.Tensor, low_order: torch.Tensor,
               high_order: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """Butterworth magnitudes ``(B, F)``: a high-pass at ``low`` and a low-pass at ``high`` (Hz, ``(B,)``; 0 or
    less: none), ``order`` poles each (6 dB an octave a pole). In the log domain, so a steep filter far from its
    corner is a tiny number and never an overflow."""
    f = freqs.clamp(min=1.0)[None]
    lo, hi = low[:, None].clamp(min=1e-3), high[:, None].clamp(min=1e-3)
    hp = torch.exp(-0.5 * F.softplus(2 * low_order[:, None] * torch.log(lo / f)))
    lp = torch.exp(-0.5 * F.softplus(2 * high_order[:, None] * torch.log(f / hi)))
    hp = torch.where(low[:, None] > 0, hp, torch.ones_like(hp))
    lp = torch.where(high[:, None] > 0, lp, torch.ones_like(lp))
    return hp * lp


def _peak_band(freqs: torch.Tensor, centre: torch.Tensor, gain_db: torch.Tensor, width_oct: float = 0.6):
    """A bell ``(B, F)`` of ``gain_db`` at ``centre`` Hz, ``width_oct`` octaves wide (a Gaussian in octaves)."""
    width = torch.log2(freqs.clamp(min=1.0)[None] / centre[:, None].clamp(min=1.0)) / width_oct
    return 10 ** (gain_db[:, None] * torch.exp(-0.5 * width**2) / 20)


def _filter(x: torch.Tensor, sample_rate: int, gain) -> torch.Tensor:
    """``x (B, N)`` through a zero-phase filter: ``gain(freqs) -> (B, F)`` is its magnitude. The transform is
    padded by a quarter second, so what rings past one end does not come back at the other."""
    n = x.shape[-1]
    size = _size(n + int(0.25 * sample_rate))
    freqs = torch.fft.rfftfreq(size, 1.0 / sample_rate).to(x.device)
    return torch.fft.irfft(torch.fft.rfft(x, size) * gain(freqs), size)[..., :n]


def band_limit(x: torch.Tensor, sample_rate: int, low_hz: float = 0.0, high_hz: float = 0.0, low_order: float = 4.0,
               high_order: float = 4.0) -> torch.Tensor:  # fmt: skip
    """``x (N,)`` or ``(B, N)`` high-passed at ``low_hz`` and low-passed at ``high_hz`` (0: no filter on that side),
    ``order`` poles each side (4 is 24 dB an octave), without phase shift."""
    rows, single = _rows(x)
    b = rows.shape[0]
    full = lambda v: torch.full((b,), float(v), device=rows.device)  # noqa: E731
    out = _filter(rows, sample_rate, lambda f: _band_gain(f, full(low_hz), full(high_hz), full(low_order),
                                                          full(high_order)))  # fmt: skip
    return out[0] if single else out


def _frame_db(x: torch.Tensor, win: int, hop: int) -> torch.Tensor:
    """The level ``(B, T)`` in dB of ``win``-sample windows every ``hop`` samples, window ``i`` centred on
    sample ``i * hop``."""
    power = F.avg_pool1d(x.pow(2)[:, None], win, hop, padding=win // 2, count_include_pad=False)[:, 0]
    return 10 * torch.log10(power + 1e-12)


def _to_samples(curve: torch.Tensor, n: int) -> torch.Tensor:
    """A control curve ``(B, T)`` brought to ``n`` samples by straight lines between its points."""
    return F.interpolate(curve[:, None], size=n, mode="linear", align_corners=False)[:, 0]


def _box(x: torch.Tensor, width: int) -> torch.Tensor:
    """A centred moving mean of ``width`` frames along the last axis, the ends held."""
    if width <= 1:
        return x
    return F.avg_pool1d(F.pad(x[:, None], (width // 2, width - 1 - width // 2), mode="replicate"), width, 1)[:, 0]


def _grow(mask: torch.Tensor, before: int, after: int) -> torch.Tensor:
    """A boolean ``(B, T)`` widened by ``before`` frames earlier and ``after`` frames later."""
    if before <= 0 and after <= 0:
        return mask
    wide = F.max_pool1d(F.pad(mask.float()[:, None], (after, before)), before + after + 1, 1)[:, 0]
    return wide > 0.5


def _shrink(mask: torch.Tensor, before: int, after: int) -> torch.Tensor:
    return ~_grow(~mask, after, before)


# ------------------------------------------------------------------------------------------ dynamics --
def compressor_gain(level_db: torch.Tensor, threshold_db: torch.Tensor, ratio: torch.Tensor, attack: torch.Tensor,
                    release_db: torch.Tensor, knee_db: float = 6.0) -> torch.Tensor:  # fmt: skip
    """
    The gain reduction ``(B, T)`` in dB (positive) of a feed-forward compressor on a level curve ``level_db (B, T)``
    at a control rate, one setting a row: ``threshold_db``, ``ratio``, ``attack`` (frames over which a reduction
    builds up) and ``release_db`` (dB a frame by which it lets go, the release of a 1176 or a dbx 160, given as a
    rate). A soft knee ``knee_db`` wide.

    Without a loop over time, so a card does a batch at once: the release is a running maximum of the reduction
    falling at its rate (``max over j <= i of r_j - rate (i - j)``, one ``cummax``), the attack a causal moving
    mean over ``attack`` frames, which lets the first milliseconds of a transient through as a real one does.
    """
    level = level_db.double()
    over = level - threshold_db.double()[:, None]
    slope = (1.0 - 1.0 / ratio.double().clamp(min=1.0))[:, None]
    knee = max(float(knee_db), 1e-3)
    curve = torch.where(over >= knee / 2, slope * over, slope * (over + knee / 2).clamp(min=0).pow(2) / (2 * knee))
    t = level.shape[-1]
    index = torch.arange(t, device=level.device, dtype=level.dtype)[None]
    rate = release_db.double()[:, None]
    held = (curve + rate * index).cummax(-1).values - rate * index
    total = F.pad(held.cumsum(-1), (1, 0))
    width = attack.round().long().clamp(min=1)[:, None]
    end = torch.arange(1, t + 1, device=level.device)[None]
    start = (end - width).clamp(min=0)
    smooth = (total[:, 1:] - total.gather(-1, start)) / (end - start).to(total.dtype)
    return smooth.float()


def compress(x: torch.Tensor, sample_rate: int, ratio, depth_db, attack_ms=1.0, release_ms=80.0,
             knee_db: float = 6.0, control_ms: float = 1.0) -> torch.Tensor:  # fmt: skip
    """
    ``x (N,)`` or ``(B, N)`` through a fast compressor whose threshold sits ``depth_db`` under the take's loud
    level (the 95th percentile of its 1 ms levels), with make-up gain that brings the loud level back: the loud
    lines keep their level and everything quieter, breaths and bleed between the lines too, comes up by as much as
    the lines went down. ``ratio``, ``depth_db``, ``attack_ms`` and ``release_ms`` are numbers or one a row.
    ``release_ms`` is how long a 20 dB reduction takes to let go.
    """
    rows, single = _rows(x)
    b, n = rows.shape
    hop = max(1, int(round(sample_rate * control_ms / 1000)))
    level = _frame_db(rows, 2 * hop, hop)
    as_rows = lambda v: torch.as_tensor(v, dtype=torch.float32, device=rows.device).expand(b).clone()  # noqa: E731
    ratio, depth, attack, release = map(as_rows, (ratio, depth_db, attack_ms, release_ms))
    loud = level.quantile(0.95, dim=-1) if level.shape[-1] <= 1 << 24 else level.median(-1).values
    # a window that is mostly silence (a short line padded to the clip): its 95th percentile is the silence, and
    # the singing was turned down by 100 dB. The loud level is never under 30 dB below the loudest moment
    loud = torch.maximum(loud, level.amax(-1) - 30.0)
    rate = 20.0 / (release / control_ms)
    reduction = compressor_gain(level, loud - depth, ratio, attack / control_ms, rate, knee_db)
    at_loud = torch.where(level > loud[:, None] - 6.0, reduction, torch.full_like(reduction, float("nan")))
    makeup = at_loud.nanmedian(-1).values.nan_to_num(0.0)
    out = rows * 10 ** ((_to_samples(makeup[:, None] - reduction, n)) / 20)
    return out[0] if single else out


def brickwall(x: torch.Tensor, sample_rate: int, ceiling: float = 0.95, look_ms: float = 1.5) -> torch.Tensor:
    """A look-ahead limiter: no sample of ``x (B, N)`` past ``ceiling``, and the gain moves over ``look_ms``. The
    gain is set from the largest sample within a window either side, then smoothed over half of it, so it is
    already down when a peak arrives (no overshoot, no clipped edge)."""
    reach = max(1, int(sample_rate * look_ms / 1000))
    top = F.max_pool1d(x.abs()[:, None], 2 * reach + 1, 1, padding=reach)[:, 0]
    top = F.avg_pool1d(F.pad(top[:, None], (reach // 2, reach // 2), mode="replicate"), 2 * (reach // 2) + 1, 1)[:, 0]
    return x * (ceiling / top.clamp(min=ceiling))


# ---------------------------------------------------------------------------------------- saturation --
def saturate(x: torch.Tensor, kind: torch.Tensor, drive_db: torch.Tensor, bias: torch.Tensor | None = None,
             sample_rate: int = 24000) -> torch.Tensor:  # fmt: skip
    """
    ``x (B, N)`` driven into a curve, one kind a row (``SATURATION_KINDS``: 1 soft = tanh, 2 hard = a clip, 3 tape
    = an asymmetric tanh, which adds even harmonics). ``drive_db (B,)`` is how far the row's peak goes past the
    curve's knee: 6 dB clips everything over half the peak. The result keeps the row's peak. ``bias (B,)`` is the
    tape's asymmetry (0 to 0.3 of the knee).
    """
    peak = x.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    unit = x / peak
    g = (10 ** (drive_db / 20))[:, None]
    soft = torch.tanh(g * unit) / torch.tanh(g)
    hard = (g * unit).clamp(-1.0, 1.0)
    b = (torch.zeros_like(drive_db) if bias is None else bias)[:, None]
    tape = torch.tanh(g * (unit + b)) - torch.tanh(g * b)
    tape = tape - tape.mean(-1, keepdim=True)
    tape = tape / tape.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    k = kind[:, None]
    out = torch.where(k == 1, soft, torch.where(k == 2, hard, torch.where(k == 3, tape, unit)))
    return out * peak


def _wow(x: torch.Tensor, sample_rate: int, depth: torch.Tensor, rate_hz: torch.Tensor,
         phase: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """``x (B, N)`` read with a slowly swinging delay: the speed moves by ``depth`` (0.002 = 0.2%, 3.5 cents) at
    ``rate_hz``, as a tape machine's capstan does."""
    n = x.shape[-1]
    t = torch.arange(n, device=x.device, dtype=torch.float64)[None] / sample_rate
    swing = (depth / (2 * math.pi * rate_hz.clamp(min=0.05))).double()[:, None] * sample_rate
    where = (torch.arange(n, device=x.device, dtype=torch.float64)[None]
             - swing * (1 + torch.sin(2 * math.pi * rate_hz.double()[:, None] * t + phase.double()[:, None])))
    where = where.clamp(0, n - 1)
    lo = where.floor().long()
    frac = (where - lo).float()
    hi = (lo + 1).clamp(max=n - 1)
    return x.gather(-1, lo) * (1 - frac) + x.gather(-1, hi) * frac


def crush(x: torch.Tensor, bits: torch.Tensor, hold: torch.Tensor) -> torch.Tensor:
    """Bit and rate reduction of ``x (B, N)``: each row's peak quantised to ``bits`` bits (4 to 16) and every
    sample held for ``hold`` samples (1: none; 4 at 24 kHz is a 6 kHz sampler with no anti-alias filter)."""
    peak = x.abs().amax(-1, keepdim=True).clamp(min=1e-6)
    steps = (2 ** (bits - 1))[:, None]
    out = torch.round(x / peak * steps) / steps * peak
    n = x.shape[-1]
    index = torch.arange(n, device=x.device, dtype=torch.float32)[None]
    held = (torch.floor(index / hold[:, None].clamp(min=1.0)) * hold[:, None].clamp(min=1.0)).long().clamp(max=n - 1)
    return out.gather(-1, held)


# ------------------------------------------------------------------------------------- between lines --
def between_lines(voice: torch.Tensor, sample_rate: int, draw: torch.Tensor) -> torch.Tensor:
    """What a heavy compressor finds between the lines, made from nothing, to add to ``voice (B, N)`` before it:
    the bed a separator leaves (:func:`music_bleed`, here 30 to 46 dB under the voice), mouth clicks (one to
    four a second, short bright ticks 40 to 55 dB under the peak) and an inhalation before every line (a breath
    shaped over 350 ms, ending 60 ms before the onset, 30 to 42 dB under the line). ``draw (B, 8)`` in 0..1."""
    b, n = voice.shape
    device = voice.device
    hop = max(1, sample_rate // 100)
    level = _frame_db(voice, 3 * hop, hop)
    loud = level.amax(-1, keepdim=True)
    rms = voice.pow(2).mean(-1, keepdim=True).sqrt()
    peak = voice.abs().amax(-1, keepdim=True)
    bed = music_bleed(voice, sample_rate, draw[:, :4]) * 10 ** ((-24.0 + 0.0 * draw[:, 4:5]) / 20)
    bed = bed * 10 ** ((-8.0 * draw[:, 5:6]) / 20)  # music_bleed is 8 to 22 dB under the voice: 30 to 46 dB here
    # clicks: a decaying 3.5 kHz tick of about a millisecond, at random places
    rate = 1.0 + 3.0 * draw[:, 6:7]
    where = torch.rand(b, n, device=device) < rate / sample_rate
    sign = torch.where(torch.rand(b, n, device=device) < 0.5, -1.0, 1.0)
    impulses = where.float() * sign * peak * 10 ** ((-55.0 + 15.0 * torch.rand(b, n, device=device)) / 20)
    span = torch.arange(int(0.003 * sample_rate), device=device) / sample_rate
    tick = torch.exp(-span / 0.0006) * torch.sin(2 * math.pi * 3500.0 * span)
    clicks = F.conv1d(F.pad(impulses[:, None], (tick.numel() - 1, 0)), tick.flip(0)[None, None])[:, 0]
    # breaths before the onsets: a frame that sounds after 300 ms that did not
    sounding = level > loud - 30.0
    before = F.pad(sounding.float()[:, None], (30, 0))[:, 0].unfold(-1, 30, 1)[:, :-1].amax(-1) > 0.5
    onset = (sounding & ~before).float()
    ahead = torch.arange(46, device=device)
    swell = torch.sin(math.pi * (ahead - 6).clamp(min=0) / 34.0).clamp(min=0).pow(1.5)
    shape = torch.where((ahead >= 6) & (ahead <= 40), swell, torch.zeros(46, device=device))
    envelope = F.conv1d(F.pad(onset[:, None], (0, 45)), shape[None, None])[:, 0]
    noise = _filter(torch.randn(b, n, device=device), sample_rate,
                    lambda f: _band_gain(f, torch.full((b,), 500.0, device=device),
                                         torch.full((b,), 6000.0, device=device),
                                         torch.full((b,), 2.0, device=device), torch.full((b,), 2.0, device=device)))
    noise = noise / noise.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)
    line = 10 ** (loud / 20)
    breath = noise * _to_samples(envelope, n) * line * 10 ** ((-42.0 + 12.0 * draw[:, 7:8]) / 20)
    return bed * (rms > 0) + clicks + breath


# --------------------------------------------------------------------------------------- augmentation --
def color_batch(waves: torch.Tensor, sample_rate: int, draw: torch.Tensor, prob: float = 1.0) -> torch.Tensor:
    """
    The colour of a produced vocal on the heard input of a training batch: ``waves (B, N)`` -> the same shape, on
    their device, ``draw (B, COLOR_DRAWS)`` uniform in 0..1 choosing everything (so a seed repeats it). Each clip
    is coloured with probability ``prob``, by a random subset, in a mixing engineer's order, of:

    * heavy compression (half of the coloured clips): the lines' leftovers are added first
      (:func:`between_lines`: a bleed bed, clicks, breaths), then a fast compressor, ratio 4 to 20 (log-uniform),
      threshold 6 to 24 dB under the loud level, attack 0.1 to 5 ms, release 40 to 400 ms, make-up gain to the
      loud level, and a look-ahead limiter on a quarter of them: 5 to 23 dB off the peaks, as one or two fast
      compressors in series do on a trap or dancehall lead, and the leftovers come up by as much;
    * saturation (six in ten): a soft clip (tanh, 2 to 20 dB of drive), a hard clip (1 to 12 dB), tape (an
      asymmetric tanh, 2 to 14 dB, dulled at 6 to 14 kHz, wow of 0.05 to 0.25% at 0.4 to 2 Hz) or a bit crusher
      (4 to 12 bits, and a sample hold to 4 to 24 kHz on half of them);
    * a telephone band-pass (three in ten): high-pass at 200 to 500 Hz, low-pass at 2.5 to 4.5 kHz (log-uniform),
      24 to 48 dB an octave, with a 0 to 6 dB bump at 1 to 2.5 kHz for the small speaker.

    Every row is brought under 0.95 of full scale, as :func:`regularize.augment_batch` does. No gradient flows.
    """
    with torch.no_grad():
        waves = waves.float()
        b, n = waves.shape
        device = waves.device
        if b == 0 or prob <= 0:
            return waves
        d = draw.to(device).float()
        chosen = d[:, 0] < prob
        squash = chosen & (d[:, 1] < 0.5)
        drive = chosen & (d[:, 6] < 0.6)
        phone = chosen & (d[:, 13] < 0.3)
        out = waves.clone()
        if bool(squash.any()):
            rows = squash.nonzero().flatten()
            dd = d[rows]
            x = out[rows] + between_lines(out[rows], sample_rate, dd[:, 20:28])
            ratio = 4.0 * 5.0 ** dd[:, 2]
            depth = 6.0 + 18.0 * dd[:, 3]
            attack = 0.1 * 50.0 ** dd[:, 4]
            release = 40.0 * 10.0 ** dd[:, 5]
            x = compress(x, sample_rate, ratio, depth, attack, release)
            limited = dd[:, 19] < 0.25
            top = x.abs().amax(-1, keepdim=True).clamp(min=1e-6)
            x = torch.where(limited[:, None], brickwall(x / top * 1.6, sample_rate, 0.95) / 0.95 * top, x)
            out[rows] = x
        if bool(drive.any()):
            rows = drive.nonzero().flatten()
            dd = d[rows]
            pick = dd[:, 7]
            kind = torch.where(pick < 0.4, 1, torch.where(pick < 0.6, 2, torch.where(pick < 0.85, 3, 4)))
            amount = dd[:, 8]
            drive_db = torch.where(kind == 2, 1.0 + 11.0 * amount, torch.where(kind == 3, 2.0 + 12.0 * amount,
                                                                                2.0 + 18.0 * amount))  # fmt: skip
            x = saturate(out[rows], kind, drive_db, 0.3 * dd[:, 9] / (10 ** (drive_db / 20)), sample_rate)
            tape = kind == 3
            if bool(tape.any()):
                t_rows = tape.nonzero().flatten()
                td = dd[t_rows]
                k = t_rows.numel()
                dull = 6000.0 * (14.0 / 6.0) ** td[:, 10]
                rumble = torch.full((k,), 30.0, device=device)
                poles = torch.full((k,), 1.0, device=device), torch.full((k,), 1.5, device=device)
                y = _filter(x[t_rows], sample_rate, lambda f: _band_gain(f, rumble, dull, *poles))
                x[t_rows] = _wow(y, sample_rate, 0.0005 + 0.002 * td[:, 11], 0.4 + 1.6 * td[:, 12], 6.283 * td[:, 9])
            bits = kind == 4
            if bool(bits.any()):
                c_rows = bits.nonzero().flatten()
                cd = dd[c_rows]
                depth_bits = (4.0 + 8.0 * cd[:, 8]).round()
                hold = torch.where(cd[:, 10] < 0.5, torch.ones_like(cd[:, 10]),
                                   (sample_rate / (4000.0 + 20000.0 * cd[:, 11])).clamp(min=1.0))  # fmt: skip
                x[c_rows] = crush(out[rows][c_rows], depth_bits, hold)
            out[rows] = x
        if bool(phone.any()):
            rows = phone.nonzero().flatten()
            dd = d[rows]
            low = 200.0 * 2.5 ** dd[:, 14]
            high = 2500.0 * 1.8 ** dd[:, 15]
            order = 4.0 + 4.0 * dd[:, 16]
            bump = 6.0 * dd[:, 17]
            centre = 1000.0 * 2.5 ** dd[:, 18]
            out[rows] = _filter(out[rows], sample_rate,
                                lambda f: _band_gain(f, low, high, order, order) * _peak_band(f, centre, bump))
        peak = out.abs().amax(-1, keepdim=True)
        out = torch.where(peak > 0.95, out / peak.clamp(min=1e-9) * 0.95, out)
        return torch.where(chosen[:, None], out, waves)


# ------------------------------------------------------------------------------------------ measure --
def _ltas(x: torch.Tensor, sample_rate: int, frames: torch.Tensor | None = None, n_fft: int = 2048):
    """The long-term spectrum in dB of ``x (N,)`` on 1/6-octave bands from 50 Hz up, over the frames that are
    kept (``frames (T,)`` bool at ``n_fft // 2`` hops): ``(centres (K,), level (K,))``."""
    hop = n_fft // 2
    window = torch.hann_window(n_fft, device=x.device)
    power = torch.stft(x, n_fft, hop, window=window, return_complex=True).abs().pow(2)  # (F, T)
    if frames is not None:
        t = min(power.shape[1], frames.shape[0])
        keep = frames[:t]
        if int(keep.sum()) >= 4:
            power = power[:, :t][:, keep]
    mean = power.mean(-1)
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sample_rate).to(x.device)
    top = sample_rate / 2 * 0.95
    count = int(6 * math.log2(top / 50.0))
    centres = 50.0 * 2 ** (torch.arange(count, device=x.device) / 6.0)
    edges = centres[:, None] * 2 ** (torch.tensor([-1 / 12, 1 / 12], device=x.device))[None]
    inside = (freqs[None] >= edges[:, :1]) & (freqs[None] < edges[:, 1:])
    width = inside.sum(-1).clamp(min=1)
    band = (inside.float() * mean[None]).sum(-1) / width
    # a band too narrow to hold a bin takes the nearest bin
    nearest = (freqs[None] - centres[:, None]).abs().argmin(-1)
    band = torch.where(inside.sum(-1) > 0, band, mean[nearest])
    return centres, 10 * torch.log10(band + 1e-14)


def harmonic_floor(x: torch.Tensor, sample_rate: int, f0: torch.Tensor, rate: float = 100.0, n_fft: int = 4096,
                   drop_db: float = 20.0) -> float:  # fmt: skip
    """Where a vocal's harmonics start: on every voiced frame the first eight harmonics are read (``f0 (T,)`` at
    ``rate``) against the frame's strongest, and the lowest third-octave band whose middle harmonic is within
    ``drop_db`` of it is the answer, in Hz (0 when nothing is voiced). A voice's own fundamental is seldom 20 dB
    under its strongest harmonic, so on a dry vocal this is its lowest pitch; a high-pass over the fundamental
    moves it up to the filter's corner. Frames are weighed alike whatever their pitch, which a long-term spectrum
    does not do (a few low notes vanish in it)."""
    hop = n_fft // 4
    window = torch.hann_window(n_fft, device=x.device)
    mag = torch.stft(x, n_fft, hop, window=window, return_complex=True).abs()  # (F, S)
    s = mag.shape[1]
    at = ((torch.arange(s, device=x.device) * hop / sample_rate) * rate - 0.5).round().long().clamp(0, f0.numel() - 1)
    pitch = f0[at]
    level = 20 * torch.log10(mag.amax(0) + 1e-9)
    keep = (pitch > 0) & (level > level.max() - 30.0)
    if int(keep.sum()) < 5:
        return 0.0
    pitch, mag = pitch[keep], mag[:, keep]
    k = torch.arange(1, 9, device=x.device, dtype=pitch.dtype)
    freq = pitch[:, None] * k[None]                                       # (S', 8)
    bins = (freq / sample_rate * n_fft).round().long()
    ok = bins < mag.shape[0] - 1
    bins = bins.clamp(max=mag.shape[0] - 2)
    cols = mag.T                                                          # (S', F)
    near = torch.maximum(torch.maximum(cols.gather(-1, bins), cols.gather(-1, bins + 1)),
                         cols.gather(-1, (bins - 1).clamp(min=0)))  # fmt: skip
    db = 20 * torch.log10(near + 1e-9)
    db = torch.where(ok, db, torch.full_like(db, -200.0))
    rel = (db - db.amax(-1, keepdim=True)).flatten()
    freq = freq.flatten()
    use = ok.flatten()
    rel, freq = rel[use], freq[use]
    edges = 50.0 * 2 ** (torch.arange(0, 22, device=x.device) / 3.0)   # 50 Hz .. 6.4 kHz in thirds of an octave
    for lo, hi in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
        inside = (freq >= lo) & (freq < hi)
        if int(inside.sum()) >= 8 and float(rel[inside].median()) > -drop_db:
            return math.sqrt(lo * hi)
    return 0.0


@torch.no_grad()
def detect_color(vocal: torch.Tensor, sample_rate: int, f0: torch.Tensor | None = None) -> dict:
    """
    What colour a produced vocal ``(N,)`` carries, measured on its loud frames:

    * ``dwell``: the middle share of a loud 20 ms frame's samples within 3% of its own peak (a tanh or a clip
      flattens the glottal peaks, so the wave dwells at its top), ``drive_db`` the drive that says (from takes
      driven at known settings), ``clipped`` the share of loud samples on the take's extremes (a hard clip's flat
      tops); ``saturated`` when either is over its line. A band-pass after the drive reshapes the tops: then the
      drive is not seen;
    * ``band_low_hz``: where the voice's harmonics start (:func:`harmonic_floor`), ``f0_low`` the lowest sung
      pitch, ``high_pass`` when the first is well over the second (a voice's harmonics start at its fundamental;
      a high-pass over the fundamental of a woman's voice changes nothing a tracker needs and is not reported);
      ``band_high_hz``: where the 1/6-octave long-term spectrum falls 30 dB under its top, ``low_pass`` when it
      stops under 8 kHz with little left at 11 kHz or a steep fall from 4 kHz; ``low_hz``, ``high_hz`` the corners
      to re-apply (0: none), ``telephone`` when both;
    * ``crest_db`` (peak over the RMS of the loud frames), ``range_db`` (the spread of the 400 ms levels: a
      loudness range), ``floor_db`` (the middle level of the unvoiced frames under the loud level: what sits
      between the lines, None when nearly everything is voiced); ``compressed`` and ``floor_lifted`` when they say
      so.

    ``f0 (T,)`` at 100 frames a second is the pitch when it was tracked already.
    """
    x = vocal.float().flatten()
    x = x - x.mean()
    n = x.numel()
    out: dict = {"samples": n}
    if n < sample_rate // 4 or float(x.abs().max()) < 1e-6:
        return {**out, "saturated": False, "clipped": 0.0, "drive_db": 0.0, "high_pass": False, "low_pass": False,
                "telephone": False, "compressed": False, "floor_lifted": False}  # fmt: skip
    hop = sample_rate // 100
    level = _frame_db(x[None], 3 * hop, hop)[0]
    loud = float(level.quantile(0.95)) if level.numel() <= 1 << 24 else float(level.median())
    # saturation: how long a loud 20 ms frame dwells near its own peak (a tanh or a clip flattens the tops), and
    # how many loud samples sit on the take's extremes (a hard clip's flat tops)
    win = 2 * hop
    frames = x[: (n // win) * win].reshape(-1, win)
    frame_rms = frames.pow(2).mean(-1).sqrt().clamp(min=1e-9)
    frame_db = 20 * torch.log10(frame_rms)
    top = frame_db.quantile(0.95) if frame_db.numel() <= 1 << 24 else frame_db.median()
    keep = frame_db > top - 12.0
    loud_frames = frames[keep] if bool(keep.any()) else frames
    tops = loud_frames.abs().amax(-1, keepdim=True).clamp(min=1e-9)
    dwell = float((loud_frames.abs() >= 0.97 * tops).float().mean(-1).median())
    crest_in = float((20 * torch.log10(tops[:, 0] / loud_frames.pow(2).mean(-1).sqrt().clamp(min=1e-9))).median())
    peak = float(x.abs().max())
    clipped = float((loud_frames.abs() >= 0.998 * peak).float().mean())
    # the drive the dwell says, from the medians of the coloured takes: 0.006 dry, 0.023 at 12 dB, 0.19 at 20 dB
    level_of = math.log10(max(dwell, 1e-6))
    if level_of <= math.log10(0.023):
        drive = 12.0 * (level_of - math.log10(DWELL_DRY)) / (math.log10(0.023) - math.log10(DWELL_DRY))
    else:
        drive = 12.0 + 8.0 * (level_of - math.log10(0.023)) / (math.log10(0.19) - math.log10(0.023))
    drive = min(max(drive, 0.0), 24.0)
    out.update(frame_crest_db=crest_in, dwell=dwell, drive_db=drive, clipped=clipped,
               saturated=bool(dwell >= DWELL_LINE or clipped >= CLIP_SHARE))  # fmt: skip
    # the band: where the long-term spectrum of the loud frames stops, and where the voice's harmonics start
    if f0 is None:
        f0 = yin_f0(x[None], sample_rate, 100.0, centre=0.5)[0]
    voiced = f0[f0 > 0]
    f0_low = float(voiced.quantile(0.10)) if voiced.numel() >= 10 else 0.0
    stft_hop = 1024
    spec_frames = _frame_db(x[None], 2048, stft_hop)[0]
    centres, ltas = _ltas(x, sample_rate, spec_frames > float(spec_frames.max()) - 25.0)
    best = float(ltas.max())
    within = (ltas >= best - HIGH_EDGE_DB).nonzero().flatten()
    high_hz = float(centres[within[-1]]) if within.numel() else 0.0
    above = (centres > high_hz) & (centres <= high_hz * 2)
    slope = float(ltas[within[-1]] - ltas[above].min()) if bool(above.any()) and within.numel() else 0.0
    octaves = float(torch.log2(centres[above].max() / high_hz)) if bool(above.any()) and high_hz > 0 else 1.0
    high_slope = slope / max(octaves, 1e-3)
    low_hz = harmonic_floor(x, sample_rate, f0)
    high_pass = bool(f0_low > 0 and low_hz > LOW_OVER_F0 * f0_low and low_hz > 150.0)
    at = lambda f: float(ltas[(centres - f).abs().argmin()]) - best  # noqa: E731
    top_band = min(11000.0, 0.46 * sample_rate)
    high_floor, high_fall = at(top_band), at(4000.0) - at(top_band)
    low_pass = bool(high_hz < 8000.0 and (high_floor < HIGH_FLOOR_DB or high_fall > HIGH_FALL_DB))
    out.update(high_floor_db=high_floor, high_fall_db=high_fall)
    # the harmonics reach 20 dB under their strongest about a quarter over a steep filter's corner (36 dB an
    # octave, the slope a phone line or a telephone plug-in has); the orders are assumed
    out.update(f0_low=f0_low, low_hz=1.25 * low_hz if high_pass else 0.0,
               high_hz=HIGH_CORNER * high_hz if low_pass else 0.0,
               low_order=6.0, high_order=6.0,
               band_low_hz=low_hz, band_high_hz=high_hz, high_slope=high_slope, high_pass=high_pass,
               low_pass=low_pass, telephone=bool(high_pass and low_pass))  # fmt: skip
    # compression: crest factor of the take, loudness range, the floor between lines
    active = level > loud - 40.0
    m = min(n // hop, active.numel())
    blocks = x[: m * hop].reshape(m, hop)[active[:m]]
    rms_active = float(blocks.pow(2).mean().sqrt()) if blocks.numel() else float(x.pow(2).mean().sqrt())
    crest = 20 * math.log10(peak / max(rms_active, 1e-9))
    short = _frame_db(x[None], 40 * hop, 10 * hop)[0]
    short = short[short > loud - 30.0]
    spread = float(short.quantile(0.95) - short.quantile(0.10)) if short.numel() >= 4 else 0.0
    # the floor: the level of what is not sung (unvoiced frames), when there are enough of them to tell
    t = min(level.numel(), f0.numel())
    gaps = level[:t][f0[:t] <= 0]
    floor = float(gaps.quantile(0.5)) - loud if gaps.numel() >= max(20, t // 20) else None
    out.update(crest_db=crest, range_db=spread, floor_db=floor,
               compressed=bool(spread < LRA_LINE),
               floor_lifted=bool(floor is not None and floor > FLOOR_LINE))  # fmt: skip
    return out


# -------------------------------------------------------------------------------------------- re-apply --
@torch.no_grad()
def apply_color(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    """
    The measured colour put back on a converted dry ``vocal (N,)``, on the whole vocal at once (one filter, one
    gain curve, no chunks, so no seams): first the compression, set by trying ratios and depths on the vocal's
    own level curve until its short-term level range comes nearest to the measured ``range_db`` (when
    ``compressed``), then the drive (``drive_db``: a tanh, or a clip when ``clipped`` is over the line), then the
    band (``low_hz``/``high_hz`` with ``low_order``/``high_order`` poles, 4 when not given). The result keeps
    the vocal's RMS. ``params`` is what :func:`detect_color` returned, or any dict with those keys.
    """
    x = vocal.float().flatten()
    n = x.numel()
    if n == 0:
        return x
    rms = x.pow(2).mean().sqrt()
    out = x[None]
    if params.get("compressed") and params.get("range_db") is not None:
        hop = max(1, sample_rate // 1000)
        level = _frame_db(out, 2 * hop, hop)
        ratios = torch.tensor([2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0], device=x.device)
        depths = torch.tensor([6.0, 10.0, 14.0, 18.0, 24.0], device=x.device)
        grid_r, grid_d = [g.flatten() for g in torch.meshgrid(ratios, depths, indexing="ij")]
        k = grid_r.numel()
        loud = level.quantile(0.95, dim=-1) if level.shape[-1] <= 1 << 24 else level.median(-1).values
        attack = torch.full((k,), 1.0, device=x.device)
        release = torch.full((k,), 20.0 / 80.0, device=x.device)
        reduction = compressor_gain(level.expand(k, -1), loud.expand(k) - grid_d, grid_r, attack, release)
        squashed = level.expand(k, -1) - reduction
        # the 400 ms levels the way detect_color takes them, from the 1 ms ones
        power = F.avg_pool1d((10 ** (squashed / 10))[:, None], 400, 100)[:, 0]
        short = 10 * torch.log10(power + 1e-12)
        floor = short.amax(-1, keepdim=True) - 30.0
        masked = torch.where(short > floor, short, torch.full_like(short, float("nan")))
        spread = masked.nanquantile(0.95, dim=-1) - masked.nanquantile(0.10, dim=-1)
        pick = int((spread - float(params["range_db"])).abs().argmin())
        out = compress(out, sample_rate, float(grid_r[pick]), float(grid_d[pick]), 1.0, 80.0)
    drive = float(params.get("drive_db") or 0.0)
    if params.get("saturated") and drive > 0.5:
        kind = 2 if float(params.get("clipped") or 0.0) >= CLIP_SHARE else 1
        out = saturate(out, torch.tensor([kind], device=x.device), torch.tensor([drive], device=x.device))
    low = float(params.get("low_hz") or 0.0)
    high = float(params.get("high_hz") or 0.0)
    if low > 0 or high > 0:
        out = band_limit(out, sample_rate, low, high, float(params.get("low_order", 4.0)),
                         float(params.get("high_order", 4.0)))  # fmt: skip
    return (out * (rms / out.pow(2).mean().sqrt().clamp(min=1e-9)))[0]


# --------------------------------------------------------------------------------------------- gate --
def _voicing(x: torch.Tensor, sample_rate: int, rate: float, piece_seconds: float = 20.0):
    """The pitch tracker's confidence ``(T,)`` (how periodic each frame is, 0 to 1) at ``rate`` frames a second,
    tracked in pieces of ``piece_seconds`` (the tracker holds a window for every frame)."""
    hop = int(round(sample_rate / rate))
    total = x.numel() // hop + 1
    piece = max(hop, int(piece_seconds * sample_rate) // hop * hop)
    margin = int(0.1 * sample_rate) // hop * hop
    parts = []
    for start in range(0, x.numel(), piece):
        a = max(0, start - margin)
        chunk = x[a : start + piece + margin]
        _, confidence = yin_f0(chunk[None], sample_rate, rate, return_confidence=True, centre=0.5)
        skip = (start - a) // hop
        parts.append(confidence[0, skip : skip + piece // hop])
    out = torch.cat(parts)[:total]
    return F.pad(out, (0, total - out.numel()))


@torch.no_grad()
def quiet_between_lines(vocal: torch.Tensor, sample_rate: int, depth_db: float = 24.0, sung: float = 0.6,
                        above_floor_db: float = 8.0, reach_db: float = 30.0, onset_ms: float = 150.0,
                        tail_ms: float = 400.0, onset_hold_ms: float = 60.0, tail_hold_ms: float = 200.0,
                        rise_db: float = 1.5, look_ms: float = 30.0, release_ms: float = 120.0,
                        bridge_ms: float = 150.0, least_ms: float = 40.0, sure_db: float = 12.0,
                        most_cut: float = 0.2, return_gain: bool = False):  # fmt: skip
    """
    A downward expander for a separated vocal ``(N,)`` before it is converted: between the lines, where a heavy
    compressor lifted breaths, mouth clicks and the separator's bleed, the vocal is turned down by ``depth_db``;
    on the lines nothing changes, the onset's consonant and the tail's decay included.

    A line is where the voice is periodic (the tracker's confidence over ``sung``), ``above_floor_db`` over the
    floor (the running minimum of the 10 ms levels over four seconds, which a steady bleed bed sets) and within
    ``reach_db`` of the loud level (further when the periodic frames themselves spread further: a dry messa di
    voce starts 40 dB under its peak), for ``least_ms`` at least; a periodic frame within ``sure_db`` of the loud
    level is a line whatever the floor says. It is then grown back over its onset:
    ``onset_hold_ms`` whatever the level does (a plosive's burst, an /s/), then up to ``onset_ms`` more for as long as
    the level keeps falling going back (a consonant leads up to its vowel; a breath before it is behind a dip);
    and forward over its tail: ``tail_hold_ms`` whatever the level does (a final /t/ after its closure), then up
    to ``tail_ms`` more for as long as the level keeps falling (a decay; a drum hit or a click in the bleed rises),
    ``rise_db`` of wobble allowed, never under the floor. Gaps under ``bridge_ms`` are closed, so a line's short
    pauses do not chatter. The gain opens ``look_ms`` before a line (look-ahead) and closes after ``release_ms``,
    smoothed twice in dB: it is fully open on every frame of a line. When it would still turn down more than
    ``most_cut`` of the sung frames by 3 dB or more, it found no lines to keep and changes nothing. ``return_gain``
    also returns the gain in dB at 100 frames a second.
    """
    x = vocal.float().flatten()
    n = x.numel()
    rate = 100.0
    hop = sample_rate // 100
    if n < 4 * hop:
        return (x, torch.zeros(0)) if return_gain else x
    level = _frame_db(x[None], 2 * hop, hop)[0]
    t = level.numel()
    span = 2 * int(rate)
    floor = -F.max_pool1d(F.pad(-level[None, None], (span, span), mode="replicate"), 2 * span + 1, 1)[0, 0]
    floor = _box(floor[None], int(rate))[0][:t]
    loud = float(level.quantile(0.95)) if t <= 1 << 24 else float(level.median())
    confidence = _voicing(x, sample_rate, rate)[:t]
    confidence = F.pad(confidence, (0, t - confidence.numel()))
    periodic = (confidence > sung) & (level > floor + above_floor_db)
    if int(periodic.sum()) >= 10:  # how far under the loud level the sung frames themselves reach
        values = level[periodic]
        reach_db = max(reach_db, float(values.quantile(0.95) - values.quantile(0.02)) + 6.0)
    over = level > torch.maximum(floor + above_floor_db, torch.full_like(floor, loud - reach_db))
    # a periodic frame near the loud level is a line whatever the floor does: a vocal with no gap for four seconds
    # (a held note, a dense verse) raises its own floor to its level, and its lines would read as gaps
    core = (confidence > sung) & (over | (level > loud - sure_db))
    least = max(1, int(least_ms / 10))
    core = _grow(_shrink(core[None], least // 2, least - least // 2), least // 2, least - least // 2)[0]
    smooth_level = _box(level[None], 3)[0]
    above = smooth_level > floor + 3.0
    # back over the onset while the level keeps falling going back, forward over the tail while it keeps falling
    leads_up = above & (smooth_level <= F.pad(smooth_level[1:], (0, 1), value=float("inf")) + rise_db)
    decays = above & (smooth_level <= F.pad(smooth_level[:-1], (1, 0), value=float("inf")) + rise_db)
    region = core.clone()
    region = _grow(region[None], int(onset_hold_ms / 10), int(tail_hold_ms / 10))[0]
    for _ in range(int(onset_ms / 10)):
        region = region | (F.pad(region[1:], (0, 1)) & leads_up)
    for _ in range(int(tail_ms / 10)):
        region = region | (F.pad(region[:-1], (1, 0)) & decays)
    bridge = max(1, int(bridge_ms / 10))
    region = _shrink(_grow(region[None], bridge // 2, bridge - bridge // 2), bridge // 2, bridge - bridge // 2)[0]
    look, release = max(1, int(look_ms / 10)), max(2, int(release_ms / 10))
    # the opening ramp ends where the look-ahead began, the closing ramp starts after the release's hold
    opening = _box(_box(_grow(region[None], look, 0).float(), look), look)
    closing = _box(_box(_grow(region[None], 0, release // 2).float(), release // 2), release // 2)
    smooth = torch.maximum(torch.maximum(opening, closing)[0], region.float())  # full gain on every line frame
    gain_db = -depth_db * (1.0 - smooth.clamp(0, 1))
    sung_frames = (confidence > sung) & (level > loud - reach_db)
    if int(sung_frames.sum()) >= 10 and float((gain_db[sung_frames] < -3.0).float().mean()) > most_cut:
        # the gate would turn down a good part of what is sung: it found no lines to keep, and a gate that
        # cannot tell lines from gaps does nothing
        gain_db = torch.zeros_like(gain_db)
    out = x * 10 ** (_to_samples(gain_db[None], n)[0] / 20)
    return (out, gain_db) if return_gain else out


# ----------------------------------------------------------------------------------------- tracker --
def restore_fundamental(vocal: torch.Tensor, sample_rate: int, low_hz: float, amount: float = 0.5) -> torch.Tensor:
    """
    ``vocal (N,)`` or ``(B, N)`` with a fundamental to track again after a high-pass at ``low_hz`` took it away: a
    half-wave rectified copy holds every difference between neighbouring harmonics, that is the fundamental and
    its low multiples, so its part under ``low_hz`` is added back (``amount`` of the vocal's level there). Only
    for the pitch tracker: the rectified copy repeats with the voice's own period and adds no other pitch.
    """
    rows, single = _rows(vocal)
    if low_hz <= 0:
        return vocal
    rectified = rows.clamp(min=0.0)
    under = band_limit(rectified, sample_rate, 40.0, low_hz * 1.2, 2.0, 6.0)
    scale = rows.pow(2).mean(-1, keepdim=True).sqrt() / under.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)
    out = rows + amount * under * scale
    return out[0] if single else out


__all__ = [
    "COLOR_DRAWS",
    "SATURATION_KINDS",
    "apply_color",
    "band_limit",
    "between_lines",
    "brickwall",
    "color_batch",
    "compress",
    "compressor_gain",
    "crush",
    "detect_color",
    "quiet_between_lines",
    "restore_fundamental",
    "saturate",
]
