# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Hard tuning (the "auto-tune effect") on a produced vocal: find it, make it, and take its snaps out of a melody.

A pitch corrector moves every voiced moment to the nearest note of a scale. At a retune speed of 0 ms it gets
there at once and holds it: the pitch is a staircase, flat on each note (no vibrato, no drift) with a step at
each change of note. That is the sound of trap and dancehall leads, and it stays on the lead after separation.

* :func:`detect_tuning` reads a pitch track: is the voice held on a grid of notes, how far the grid sits from
  A = 440 Hz, how flat the notes are, how fast it steps between them, and which scale it uses;
* :func:`hard_tune` is a pitch corrector on the waveform (TD-PSOLA): each voiced stretch is moved to the nearest
  note of a scale at a retune speed, with the formants and the timing kept and the unvoiced sound untouched;
* :func:`hard_tune_batch` does it to a training batch on the batch's own device, with settings drawn per row;
* :func:`natural_f0` turns a hard-tuned staircase into the melody as a singer would sing it, so a conversion
  does not inherit the source's snaps;
* :func:`clean_snaps` takes the tracker's jitter off the notes of a hard-tuned track and keeps its steps sharp.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .analysis import scale_pitch_classes
from .fx_space import on_cpu
from .humanize import HumanStyle, _slow_noise, _smoothstep
from .inputs import mend_octaves

PSEUDO_HZ = 200.0  # the grain rate of the pitch shifter where there is no pitch
QUARTERS = 16  # fractional sample positions the shifter places grains at (1/16 of a sample)


# ------------------------------------------------------------------------------------------- helpers --
def _runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    """``(start, end)`` of every run of True in a 1-D mask."""
    edges = torch.diff(F.pad(mask.to(torch.int8), (1, 1)))
    starts = (edges == 1).nonzero().flatten().tolist()
    ends = (edges == -1).nonzero().flatten().tolist()
    return list(zip(starts, ends, strict=True))


def _cents(f0: torch.Tensor) -> torch.Tensor:
    """Cents from A = 440 Hz; 0 where unvoiced."""
    return torch.where(f0 > 0, 1200 * torch.log2(f0.clamp(min=1.0) / 440.0), torch.zeros_like(f0))


def _circular_offset(cents: torch.Tensor, weight: torch.Tensor | None = None) -> tuple[float, float]:
    """Where a set of pitches sits between the notes of a 100-cent grid: the circular mean of their place, in
    cents (-50..50), and how tightly they gather there (0..1)."""
    angle = cents.double() * (2 * math.pi / 100.0)
    w = torch.ones_like(angle) if weight is None else weight.double()
    z = torch.complex((w * angle.cos()).sum(), (w * angle.sin()).sum()) / w.sum().clamp(min=1e-9)
    return float(torch.angle(z)) * 100.0 / (2 * math.pi), float(z.abs())


def _plateaus(cents, voiced, frame_rate: float, offset: float, tol: float = 15.0, min_s: float = 0.06,
              min_frames: int = 3) -> list[tuple[int, int, int, float]]:  # fmt: skip
    """Voiced runs held on one note of the grid (within ``tol`` cents of it) for at least ``min_s`` seconds:
    ``(start, end, note, centre)``, the note in semitones from A4 and the centre the median pitch in cents."""
    rel = cents - offset
    note = torch.round(rel / 100.0)
    on = voiced & ((rel - 100.0 * note).abs() < tol)
    cut = torch.ones_like(on)
    cut[1:] = note[1:] != note[:-1]
    shortest = max(min_frames, int(round(min_s * frame_rate)))
    out = []
    for a, z in _runs(on):
        starts = [a] + [int(i) for i in (cut[a + 1 : z].nonzero().flatten() + a + 1).tolist()] + [z]
        for s, e in zip(starts[:-1], starts[1:], strict=True):
            if e - s >= shortest:
                out.append((s, e, int(note[s]), float(cents[s:e].median())))
    return out


def _snap_times(cents: torch.Tensor, voiced: torch.Tensor, plats: list, frame_rate: float) -> list[float]:
    """The 10-90 % time (ms) of every step between two consecutive ``plats`` on different notes in one voiced run
    (at most 0.25 s apart)."""
    snaps = []
    for (_, z1, n1, c1), (a2, _, n2, c2) in zip(plats[:-1], plats[1:], strict=True):
        if n1 == n2 or not bool(voiced[z1 - 1 : a2 + 1].all()) or (a2 - z1) / frame_rate > 0.25:
            continue
        span = cents[z1 - 1 : a2 + 1]
        part = ((span - c1) / (c2 - c1)).clamp(-1, 2)
        times = torch.arange(span.numel(), dtype=torch.float)

        def crossing(level, part=part, times=times):
            above = (part >= level).nonzero().flatten()
            i = int(above[0]) if above.numel() else part.numel() - 1
            if i == 0:
                return 0.0
            lo, hi = float(part[i - 1]), float(part[i])
            return float(times[i - 1]) + (level - lo) / max(hi - lo, 1e-6)

        snaps.append((crossing(0.9) - crossing(0.1)) * 1000.0 / frame_rate)
    return snaps


# ----------------------------------------------------------------------------------------- detection --
def tuning_evidence(f0_hz: torch.Tensor, frame_rate: float) -> dict:
    """What :func:`detect_tuning` decides on, always returned: the grid's offset from A = 440 Hz (cents), the
    share of voiced frames held on it, the notes' flatness (the median spread inside a note, cents), how well the
    note centres fit the grid (cents), the steps' 10-90 % time (ms, the first quartile of the steps), the notes
    and the transitions counted."""
    f0 = mend_octaves(f0_hz.detach().float().flatten().cpu()[None])[0]
    voiced = f0 > 0
    count = int(voiced.sum())
    out = {"voiced_frames": count, "offset_cents": 0.0, "in_notes": 0.0, "flatness_cents": float("inf"),
           "jitter_cents": float("inf"), "grid_cents": float("inf"), "snap_ms": float("inf"), "notes": 0,
           "transitions": 0, "plateaus": []}  # fmt: skip
    if count < max(10, int(0.75 * frame_rate)):
        return out
    cents = _cents(f0)
    offset, _ = _circular_offset(cents[voiced])
    plats = []
    for _ in range(3):  # the grid from all voiced frames, then from the held notes alone
        plats = _plateaus(cents, voiced, frame_rate, offset)
        if not plats:
            break
        centres = torch.tensor([p[3] for p in plats])
        lengths = torch.tensor([float(p[1] - p[0]) for p in plats])
        offset, _ = _circular_offset(centres, lengths)
    if not plats:
        return {**out, "offset_cents": offset}
    lengths = torch.tensor([float(p[1] - p[0]) for p in plats])
    centres = torch.tensor([p[3] for p in plats])
    notes = torch.tensor([float(p[2]) for p in plats])
    misfit = centres - offset - 100.0 * notes
    spread = torch.tensor([float(cents[a:z].std()) for a, z, _, _ in plats])
    jitter = torch.cat([(cents[a + 1 : z] - cents[a : z - 1]).abs() for a, z, _, _ in plats])
    # the steps: the time the pitch takes from 10 % to 90 % of the way between two notes held in one voiced run.
    # Timed between every pair of stairs (two frames or more on a note), not only between held notes: a corrector
    # at 0 ms takes a slide from C to D through C# for as long as the slide passes it, a stair of a few frames,
    # and each of its steps is as fast as the corrector; timed from C to D the stair would read as a slow snap
    stairs = _plateaus(cents, voiced, frame_rate, offset, min_s=0.0, min_frames=2)
    snaps = _snap_times(cents, voiced, stairs, frame_rate)
    transitions = len(_snap_times(cents, voiced, plats, frame_rate))
    weight = lengths / lengths.sum()
    return {
        **out,
        "offset_cents": offset,
        "in_notes": float(lengths.sum()) / count,
        "flatness_cents": float(spread.median()),
        "jitter_cents": float(jitter.median()) if jitter.numel() else float("inf"),
        "grid_cents": float((weight * misfit.pow(2)).sum().sqrt()),
        # the quicker steps: a reverb tail or a compressor smears some steps for the tracker, never all of them
        # (a 0 ms corrector under a 2 s plate: 18 ms here, 52 ms by the median)
        "snap_ms": float(torch.tensor(snaps).quantile(0.25)) if snaps else float("inf"),
        "notes": int(notes.unique().numel()),
        "transitions": transitions,
        "plateaus": plats,
    }


def _ramp(x: float, worst: float, best: float) -> float:
    """0 at ``worst``, 1 at ``best``, linear between (either direction)."""
    return float(min(1.0, max(0.0, (x - worst) / (best - worst))))


def detect_tuning(f0_hz: torch.Tensor, frame_rate: float) -> dict | None:
    """
    ``f0_hz (T,)`` (0 where unvoiced) -> the hard tuning on it, or None when the voice is not held on a grid.

    A hard-tuned voice sits on a grid of notes: most of its voiced frames are on held notes, each note is flat
    to a few cents (the tracker's own noise), every note's centre is on the grid to a few cents, and it moves
    between notes in a few tens of ms. A singer's held notes wander 5-20 cents and are 10-20 cents off the grid
    from note to note. One held note cannot tell a grid (any pitch is on some grid), so at least two steps
    between notes are needed. Returns ``reference_hz`` (A4 of the grid), ``offset_cents``, ``on_grid`` (share of
    voiced frames held on notes), ``flatness_cents``, ``grid_cents``, ``snap_ms``, ``scale`` (pitch classes,
    C = 0), ``key`` (``(tonic, "major" | "minor")`` or None) and ``confidence`` (0..1).
    """
    ev = tuning_evidence(f0_hz, frame_rate)
    if ev["transitions"] < 2 or ev["notes"] < 2:
        return None
    confidence = (
        _ramp(ev["in_notes"], 0.35, 0.6)
        * _ramp(ev["jitter_cents"], 6.0, 3.0)
        * _ramp(ev["grid_cents"], 9.0, 5.0)
        * _ramp(float(ev["transitions"]), 1.0, 3.0)
    )
    if confidence < 0.5:
        return None
    weights = torch.zeros(12)
    for a, z, note, _ in ev["plateaus"]:
        weights[(note + 69) % 12] += z - a
    weights = weights / weights.sum()
    scale = [pc for pc in range(12) if weights[pc] >= 0.02]
    key, best = None, (0.0, 0.0)
    if len(scale) >= 5:
        for tonic in range(12):
            for mode in ("major", "minor"):
                pcs = list(scale_pitch_classes(tonic, mode))
                fit = (float(weights[pcs].sum()), float(weights[tonic] + 0.5 * weights[(tonic + 7) % 12]))
                if fit > best:
                    key, best = (tonic, mode), fit
        if best[0] < 0.97:
            key = None
    return {
        "reference_hz": 440.0 * 2 ** (ev["offset_cents"] / 1200),
        "offset_cents": ev["offset_cents"],
        "on_grid": ev["in_notes"],
        "flatness_cents": ev["flatness_cents"],
        "jitter_cents": ev["jitter_cents"],
        "grid_cents": ev["grid_cents"],
        "snap_ms": ev["snap_ms"],
        "notes": ev["notes"],
        "transitions": ev["transitions"],
        "scale": scale,
        "key": key,
        "confidence": confidence,
    }


# ------------------------------------------------------------------------------------ the pitch curve --
def _at_rate(f0: torch.Tensor, frame_rate: float, n: int, rate: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``f0 (B, T)`` at ``frame_rate`` (frame ``i`` centred at ``(i + 0.5) / frame_rate``) -> ``(log2 Hz,
    voiced)`` at ``n`` points ``k / rate``: log-linear between voiced frames, voicing from the nearest frame."""
    t = f0.shape[-1]
    p = (torch.arange(n, device=f0.device, dtype=torch.float64) / rate * frame_rate - 0.5).clamp(0, t - 1)
    i0 = p.floor().long()
    i1 = (i0 + 1).clamp(max=t - 1)
    w = (p - i0).float()
    log = torch.log2(f0.float().clamp(min=1.0))
    voiced = f0 > 0
    l0, l1, v0, v1 = log[:, i0], log[:, i1], voiced[:, i0], voiced[:, i1]
    value = torch.where(v0 & v1, l0 + (l1 - l0) * w, torch.where(v0, l0, l1))
    return value, voiced[:, p.round().long()]


def _box(x: torch.Tensor, width: int) -> torch.Tensor:
    """Centred moving sum over ``width`` points of ``x (B, n)`` (zeros outside), by running sums."""
    half = width // 2
    total = F.pad(x.double(), (half + 1, half)).cumsum(-1)
    return (total[:, width:] - total[:, :-width])[:, : x.shape[-1]]


def _one_pole(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """A causal one-pole smoother with time constant ``tau (B,)`` (in points) on each row of ``x (B, n)``; a
    row with ``tau`` 0 is left as it is. One FFT convolution for the batch."""
    if float(tau.max()) < 0.05:
        return x
    n = x.shape[-1]
    k = int(6 * float(tau.max())) + 2
    steps = torch.arange(k, device=x.device, dtype=torch.float64)
    h = torch.exp(-steps[None] / tau.double().clamp(min=1e-3)[:, None])
    h = h / h.sum(-1, keepdim=True)
    size = 1 << (n + k - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x.double(), size) * torch.fft.rfft(h, size), size)[:, :n]
    return y.to(x.dtype)


def _segments(change: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For ``change (B, n)`` (True where a new segment starts), each point's segment start and end (inclusive)."""
    b, n = change.shape
    index = torch.arange(n, device=change.device).expand(b, n)
    change = change.clone()
    change[:, 0] = True
    start = torch.where(change, index, torch.zeros_like(index)).cummax(-1).values
    ends = torch.zeros_like(change)
    ends[:, :-1] = change[:, 1:]
    ends[:, -1] = True
    flipped = torch.where(ends, n - 1 - index, torch.zeros_like(index)).flip(-1).cummax(-1).values.flip(-1)
    return start, n - 1 - flipped


def _scale_mask(scale: list[int] | None, device=None) -> torch.Tensor:
    mask = torch.zeros(12, dtype=torch.bool, device=device)
    mask[list(range(12)) if not scale else [int(p) % 12 for p in scale]] = True
    return mask


def tune_rows(log2f: torch.Tensor, voiced: torch.Tensor, rate: float, scale_mask: torch.Tensor,
              speed_ms: torch.Tensor, reference_hz: torch.Tensor, amount: torch.Tensor,
              humanize: torch.Tensor, flex_cents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """
    The pitch corrector's control: for a pitch ``log2f (B, n)`` (log2 Hz, at ``rate`` points a second) the
    correction in cents that takes it to the scale, and the note (semitones from the row's A4) it goes to.

    The note is the nearest of ``scale_mask (B, 12)`` to the pitch smoothed over 20 ms (tracker jitter does not
    flip it; a vibrato across the half-way point does, as in a real corrector). The correction is the distance
    to that note, times ``amount``; Flex-Tune (``flex_cents`` > 0) lets it fade to nothing on the way from
    ``50 - flex`` to 50 cents away from the note, so a scoop or an ornament far from the note stays as sung. The
    retune speed is a causal one-pole on the correction whose time constant is a third of ``speed_ms`` (95 % of
    the way in ``speed_ms``): at 0 the pitch is the note exactly, vibrato and drift gone. Humanize (0..1) keeps
    the sustained part of a note (from 120 ms on) natural: there only the note's slow offset is corrected, a
    mean over up to +-0.3 * humanize s inside the note, so its vibrato and drift come through."""
    b, n = log2f.shape
    dev_ = log2f.device
    cents = 1200 * (log2f - torch.log2(reference_hz.float())[:, None])          # from the row's A4
    vf = voiced.float()
    width = max(1, int(0.02 * rate)) | 1
    smooth = (_box(cents * vf, width) / _box(vf, width).clamp(min=1e-9)).float()
    smooth = torch.where(voiced, smooth, cents)
    m = smooth / 100.0
    near = m.floor()[..., None] + torch.arange(-6, 8, device=dev_, dtype=m.dtype)  # (B, n, 14)
    pcs = (near + 69).remainder(12).long()
    allowed = scale_mask.to(dev_)[torch.arange(b, device=dev_)[:, None, None], pcs]
    dist = (near - m[..., None]).abs() + (~allowed).float() * 1e3
    note = near.gather(-1, dist.argmin(-1, keepdim=True))[..., 0]
    want = 100.0 * note - cents
    away = (100.0 * (m - note)).abs()
    flex = flex_cents.float().clamp(0, 50)[:, None]
    fade = torch.where(flex > 0, ((50.0 - away) / flex.clamp(min=1e-3)).clamp(0, 1), torch.ones_like(away))
    want = want * fade * amount.float()[:, None] * vf
    tau = speed_ms.float() / 3.0 / 1000.0 * rate
    fast = _one_pole(want, tau.to(dev_))
    if bool((humanize > 0).any()):
        change = torch.zeros_like(voiced)
        change[:, 1:] = (note[:, 1:] != note[:, :-1]) | (voiced[:, 1:] != voiced[:, :-1])
        start, end = _segments(change)
        index = torch.arange(n, device=dev_).expand(b, n)
        reach = (0.3 * humanize.float().clamp(0, 1) * rate).long().clamp(min=1)[:, None]
        lo, hi = torch.maximum(index - reach, start), torch.minimum(index + reach, end)
        total = F.pad(want.double().cumsum(-1), (1, 0))
        slow = ((total.gather(-1, hi + 1) - total.gather(-1, lo)) / (hi + 1 - lo).double()).float()
        age = (index - start).float() / rate
        held = ((age - 0.12) / 0.1).clamp(0, 1) * (humanize > 0).float()[:, None]
        fast = (1 - held) * fast + held * slow
    return fast * vf, note


@on_cpu
def tune_target(f0_hz: torch.Tensor, frame_rate: float, scale: list[int] | None = None, speed_ms: float = 0.0,
                reference_hz: float = 440.0, amount: float = 1.0, humanize: float = 0.0, flex_cents: float = 0.0,
                rate: float | None = None) -> torch.Tensor:  # fmt: skip
    """The pitch :func:`hard_tune` puts on a voice whose pitch is ``f0_hz (T,)``, at ``rate`` (the frame rate by
    default, frame centres): the intended staircase, in Hz, 0 where unvoiced."""
    rate = rate or frame_rate
    f0 = mend_octaves(f0_hz.detach().float().flatten()[None])
    n = int(round(f0.shape[-1] / frame_rate * rate))
    log2f, voiced = _at_rate(f0, frame_rate, n, rate)
    # sample the points at the frame centres when the rate is the frame rate
    if rate == frame_rate:
        log2f, voiced = torch.log2(f0.clamp(min=1.0)), f0 > 0
    one = torch.ones(1)
    shift, _ = tune_rows(log2f, voiced, rate, _scale_mask(scale)[None], one * speed_ms, one * reference_hz,
                         one * amount, one * humanize, one * flex_cents)  # fmt: skip
    hz = torch.pow(2.0, log2f + shift / 1200.0)
    return torch.where(voiced, hz, torch.zeros_like(hz))[0]


# ------------------------------------------------------------------------------------ the pitch shifter --
def _fractions(wave: torch.Tensor, pad: int, q: int = QUARTERS) -> torch.Tensor:
    """``wave (B, N)`` read ``k / q`` of a sample later for ``k = 0..q-1``, band-limited (FFT): ``(B, q, N + 2
    pad)``, index ``pad`` is sample 0."""
    padded = F.pad(wave.float(), (pad, pad))
    size = 1 << (padded.shape[-1] + 8).bit_length()
    spec = torch.fft.rfft(padded, size)
    freqs = torch.arange(spec.shape[-1], device=wave.device, dtype=torch.float32) / size
    shifts = torch.arange(q, device=wave.device, dtype=torch.float32) / q
    turn = torch.polar(torch.ones(q, freqs.numel(), device=wave.device), 2 * math.pi * shifts[:, None] * freqs)
    return torch.fft.irfft(spec[:, None] * turn[None], size)[..., : padded.shape[-1]]


def _marks(phase: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Where a running phase (cycles, ``(B, N)``, rising) crosses 1, 2, ... ``count``: fractional sample
    positions ``(B, count)`` and which of them exist."""
    b, n = phase.shape
    targets = torch.arange(1, count + 1, device=phase.device, dtype=phase.dtype).expand(b, count).contiguous()
    idx = torch.searchsorted(phase.contiguous(), targets).clamp(1, n - 1)
    p0, p1 = phase.gather(-1, idx - 1), phase.gather(-1, idx)
    where = (idx - 1).to(phase.dtype) + ((targets - p0) / (p1 - p0).clamp(min=1e-12)).clamp(0, 1)
    return where, targets <= phase[:, -1:]


def psola(wave: torch.Tensor, sample_rate: int, log2f: torch.Tensor, voiced: torch.Tensor,
          ratio: torch.Tensor, fade_ms: float = 10.0, max_points: int = 1 << 22) -> torch.Tensor:  # fmt: skip
    """
    TD-PSOLA on ``wave (B, N)`` with the pitch ``log2f (B, N)`` (log2 Hz per sample), ``voiced (B, N)`` and the
    pitch ratio to apply per sample ``ratio (B, N)``. Analysis marks are one input period apart (the input's
    running phase), synthesis marks one output period apart; each synthesis mark takes the grain of the analysis
    mark nearest in time (two periods long, Hann), so the timing stays and grains repeat or drop as the pitch
    asks. A grain is a whole glottal cycle with its resonances, so the formants stay (no chipmunk). Grains sit
    at a sixteenth of a sample (a band-limited fractional read), and the output is the grains' sum over the
    windows' sum, so no ripple at the pitch. Where nothing is voiced the shifter runs at 200 Hz with a ratio
    of 1, and the output fades back to the input itself over ``fade_ms`` there: unvoiced sound is untouched.
    The grains go through ``max_points`` samples at a time, so a long take needs no more memory than a short one.
    """
    b, n = wave.shape
    dev = wave.device
    f_in = torch.where(voiced, torch.pow(2.0, log2f.double()), torch.full_like(log2f, PSEUDO_HZ, dtype=torch.float64))
    f_out = torch.where(voiced, f_in * ratio.double(), f_in)
    ph_in, ph_out = (f_in / sample_rate).cumsum(-1), (f_out / sample_rate).cumsum(-1)
    k_in, k_out = int(ph_in[:, -1].max()), int(ph_out[:, -1].max())
    if k_in < 2 or k_out < 2:
        return wave
    a_pos, a_ok = _marks(ph_in, k_in)
    s_pos, s_ok = _marks(ph_out, k_out)
    # the input phase at each synthesis mark, and the analysis mark nearest to it
    i0 = s_pos.floor().long().clamp(0, n - 2)
    fr = s_pos - i0
    at = ph_in.gather(-1, i0) * (1 - fr) + ph_in.gather(-1, i0 + 1) * fr
    last = a_ok.sum(-1, keepdim=True).clamp(min=1)
    k = (at.round().long().clamp(min=1) - 1).clamp(max=k_in - 1)
    k = torch.minimum(k, last - 1)
    a = a_pos.gather(-1, k)
    near_s = s_pos.round().long().clamp(0, n - 1)
    period_in = sample_rate / f_in.gather(-1, a.round().long().clamp(0, n - 1))
    period_out = sample_rate / f_out.gather(-1, near_s)
    half = torch.maximum(period_in, period_out)                                  # the grain's half-length
    reach = int(math.ceil(float(half[s_ok].max()))) + 1 if bool(s_ok.any()) else 2
    pad = reach + 2 * int(math.ceil(sample_rate / 50.0))
    shifted = _fractions(wave, pad)                                              # (B, q, N + 2 pad)
    offset = a - s_pos                                                           # read this much later
    whole = offset.floor()
    part = ((offset - whole) * QUARTERS).round().long()
    whole = whole.long() + (part == QUARTERS).long()
    part = part.remainder(QUARTERS)
    u = torch.arange(-reach, reach + 1, device=dev)
    out = torch.zeros(b, n, device=dev)
    norm = torch.zeros(b, n, device=dev)
    table = shifted.reshape(b, -1)  # once: a reshape of a sliced view copied the whole table on every pass
    step = max(1, max_points // max(1, b * u.numel()))                          # marks per pass: bounded memory
    for j in range(0, s_pos.shape[-1], step):
        part_j = slice(j, j + step)
        m = near_s[:, part_j, None] + u                                          # output samples (B, J, G)
        dist = (u.float() + (near_s[:, part_j] - s_pos[:, part_j]).float()[..., None]) / half[:, part_j, None].float()
        inside = (m >= 0) & (m < n) & s_ok[:, part_j, None] & (dist.abs() < 1)
        weight = torch.where(inside, 0.5 + 0.5 * torch.cos(math.pi * dist.clamp(-1, 1)), torch.zeros_like(dist))
        source = (m + whole[:, part_j, None] + pad).clamp(0, n + 2 * pad - 1)
        flat = (part[:, part_j, None] * (n + 2 * pad) + source).reshape(b, -1)
        values = table.gather(-1, flat).reshape(m.shape)
        target = m.clamp(0, n - 1).reshape(b, -1)
        out.scatter_add_(-1, target, (values * weight).reshape(b, -1))
        norm.scatter_add_(-1, target, weight.reshape(b, -1))
    shifted_wave = torch.where(norm > 0.05, out / norm.clamp(min=0.05), wave.float())
    # back to the input where nothing is voiced: the shifter's own copy there is the input a little late
    grow = int(0.005 * sample_rate) | 1
    near = F.max_pool1d(voiced.float()[:, None], grow, 1, grow // 2)[:, 0]
    width = max(1, int(fade_ms / 1000 * sample_rate)) | 1
    mix = (_box(near, width) / width).float().clamp(0, 1)
    return mix * shifted_wave + (1 - mix) * wave.float()


CONTROL_RATE = 1000.0  # points a second the corrector decides at (1 ms)


def _filled(f0: torch.Tensor) -> torch.Tensor:
    """log2 of ``f0 (B, T)`` with every unvoiced frame given the nearest voiced frame's value (forward, then
    backward), so that interpolating it never mixes in a zero."""
    b, t = f0.shape
    log = torch.log2(f0.float().clamp(min=1.0))
    voiced = f0 > 0
    index = torch.arange(t, device=f0.device).expand(b, t)
    last = torch.where(voiced, index, torch.full_like(index, -1)).cummax(-1).values
    nxt = torch.where(voiced, t - 1 - index, torch.full_like(index, -1)).flip(-1).cummax(-1).values.flip(-1)
    nxt = t - 1 - nxt
    pick = torch.where(last >= 0, last, nxt.clamp(max=t - 1))
    return log.gather(-1, pick.clamp(0, t - 1))


def _smooth_at(curve: torch.Tensor, frame_rate: float, n: int, rate: float) -> torch.Tensor:
    """A curve ``(B, T)`` with point ``i`` at ``(i + 0.5) / frame_rate`` -> ``(B, n)`` at ``k / rate`` by linear
    interpolation (held at the ends)."""
    t = curve.shape[-1]
    p = (torch.arange(n, device=curve.device, dtype=torch.float32) / rate * frame_rate - 0.5).clamp(0, t - 1)
    i0 = p.floor().long().clamp(max=t - 1)
    i1 = (i0 + 1).clamp(max=t - 1)
    w = p - i0
    return curve[:, i0] * (1 - w) + curve[:, i1] * w


def _shift_rows(waves: torch.Tensor, sample_rate: int, f0: torch.Tensor, frame_rate: float,
                scale_mask: torch.Tensor, speed_ms: torch.Tensor, reference_hz: torch.Tensor,
                amount: torch.Tensor, humanize: torch.Tensor, flex_cents: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The corrector on rows: decide at 1 ms (:func:`tune_rows`), shift each sample (:func:`psola`)."""
    f0 = mend_octaves(f0.float())
    n = waves.shape[-1]
    count = int(math.ceil(n / sample_rate * CONTROL_RATE)) + 1
    log2c, voiced_c = _at_rate(f0, frame_rate, count, CONTROL_RATE)
    shift, _ = tune_rows(log2c, voiced_c, CONTROL_RATE, scale_mask, speed_ms, reference_hz, amount, humanize,
                         flex_cents)  # fmt: skip
    # to the samples: the pitch log-linear between frames, the shift linear between control points
    log2f = _smooth_at(_filled(f0), frame_rate, n, float(sample_rate))
    position = (torch.arange(n, device=waves.device, dtype=torch.float32) / sample_rate * frame_rate - 0.5)
    voiced = (f0 > 0)[:, position.round().long().clamp(0, f0.shape[-1] - 1)]
    p = torch.arange(n, device=waves.device, dtype=torch.float32) / sample_rate * CONTROL_RATE
    i0 = p.floor().long().clamp(max=count - 1)
    i1 = (i0 + 1).clamp(max=count - 1)
    w = p - i0
    cents = shift[:, i0] * (1 - w) + shift[:, i1] * w
    # on a card a pass may hold four times the grains: the passes are launches, and the card waits on them
    return psola(waves, sample_rate, log2f, voiced, torch.pow(2.0, cents / 1200.0),
                 max_points=(1 << 24) if waves.is_cuda else (1 << 22))  # fmt: skip


@torch.no_grad()
def hard_tune(wave: torch.Tensor, sample_rate: int, f0_hz: torch.Tensor, frame_rate: float,
              scale: list[int] | None = None, speed_ms: float = 0.0, reference_hz: float = 440.0,
              amount: float = 1.0, humanize: float = 0.0, flex_cents: float = 0.0) -> torch.Tensor:  # fmt: skip
    """
    A pitch corrector on ``wave (N,)``: every voiced moment of the pitch ``f0_hz (T,)`` (at ``frame_rate``,
    frame ``i`` centred at ``(i + 0.5) / frame_rate``; 0 where unvoiced) moves to the nearest note of ``scale``
    (pitch classes, C = 0; None for all twelve) on a grid with A4 at ``reference_hz``, reaching it at
    ``speed_ms`` (0: at once, the hard sound; 10-50: a natural correction), by ``amount`` of the way.
    ``humanize`` (0..1) and ``flex_cents`` (0..50) are the two controls a commercial corrector has for a more
    natural result (:func:`tune_rows`). The shifter is TD-PSOLA (:func:`psola`): formants and timing kept,
    unvoiced sound untouched."""
    one = torch.ones(1, device=wave.device)
    out = _shift_rows(wave.float().flatten()[None], sample_rate, f0_hz.float().flatten()[None].to(wave.device),
                      frame_rate, _scale_mask(scale, wave.device)[None], one * speed_ms, one * reference_hz,
                      one * amount, one * humanize, one * flex_cents)  # fmt: skip
    return out[0]


def _best_tonic(f0: torch.Tensor, minor: torch.Tensor) -> torch.Tensor:
    """For each row of ``f0 (B, T)``, the tonic whose major (or, where ``minor``, minor) scale holds most of
    the row's voiced frames: a producer tunes to the song's key."""
    cents = 1200 * torch.log2(f0.float().clamp(min=1.0) / 440.0)
    pc = (torch.round(cents / 100.0) + 69).remainder(12).long()
    hist = torch.zeros(f0.shape[0], 12, device=f0.device).scatter_add_(-1, pc, (f0 > 0).float())
    best = []
    for mode_minor in (False, True):
        scales = torch.zeros(12, 12, device=f0.device)
        for tonic in range(12):
            scales[tonic, list(scale_pitch_classes(tonic, "minor" if mode_minor else "major"))] = 1.0
        best.append((hist @ scales.T).argmax(-1))
    return torch.where(minor, best[1], best[0])


@torch.no_grad()
def hard_tune_batch(waves: torch.Tensor, sample_rate: int, f0: torch.Tensor, frame_rate: float,
                    draw: torch.Tensor, max_points: int = 1 << 25) -> torch.Tensor:  # fmt: skip
    """
    :func:`hard_tune` for a training batch ``waves (B, N)`` with pitch ``f0 (B, T)``, on the batch's device;
    ``draw (B, k)`` uniform in [0, 1) decides each row (columns missing are taken as 0):

    0. retune speed: 0 ms for a third of rows (the hard sound), else 0-60 ms, more of them fast;
    1. scale: chromatic under 0.4, the song's best-fitting major key under 0.7, its minor key above;
    2. amount: 1 for 60 % of rows, else 0.6-1;
    3. humanize: 0 for half the rows, else up to 0.6;
    4. Flex-Tune: 0 for 60 % of rows, else up to 30 cents;
    5. the grid's A4: 440 Hz for 70 % of rows, else up to 30 cents either way.

    Rows go through the shifter together, as many at a time as fit ``max_points`` grain samples."""
    b = waves.shape[0]
    if b == 0:
        return waves
    dev = waves.device
    d = torch.zeros(b, 6, device=dev)
    d[:, : min(6, draw.shape[1])] = draw[:, :6].to(dev).float()
    speed = torch.where(d[:, 0] < 1 / 3, torch.zeros_like(d[:, 0]), 60.0 * ((d[:, 0] - 1 / 3) * 1.5).pow(1.5))
    chromatic = d[:, 1] < 0.4
    tonic = _best_tonic(f0.to(dev), d[:, 1] >= 0.7)
    masks = torch.zeros(b, 12, dtype=torch.bool, device=dev)
    major = torch.tensor([0, 2, 4, 5, 7, 9, 11], device=dev)
    minor = torch.tensor([0, 2, 3, 5, 7, 8, 10], device=dev)
    steps = torch.where((d[:, 1] >= 0.7)[:, None], minor[None], major[None])
    masks.scatter_(-1, (tonic[:, None] + steps).remainder(12), True)
    masks[chromatic] = True
    amount = torch.where(d[:, 2] < 0.6, torch.ones_like(d[:, 2]), 0.6 + (d[:, 2] - 0.6))
    humanize = torch.where(d[:, 3] < 0.5, torch.zeros_like(d[:, 3]), 1.2 * (d[:, 3] - 0.5))
    flex = torch.where(d[:, 4] < 0.6, torch.zeros_like(d[:, 4]), 75.0 * (d[:, 4] - 0.6))
    detune = torch.where(d[:, 5] < 0.7, torch.zeros_like(d[:, 5]), 200.0 * (d[:, 5] - 0.85))
    reference = 440.0 * torch.pow(2.0, detune / 1200.0)
    # rows per pass: a grain is about two periods of the lowest pitch, one a period of the highest
    per_row = waves.shape[-1] / sample_rate * 1100.0 * 2 * sample_rate / 50.0
    rows = max(1, int(max_points // max(per_row, 1.0)))
    out = []
    for i in range(0, b, rows):
        part = slice(i, i + rows)
        out.append(_shift_rows(waves[part].float(), sample_rate, f0[part].to(dev), frame_rate, masks[part],
                               speed[part], reference[part], amount[part], humanize[part], flex[part]))  # fmt: skip
    return torch.cat(out)


# ------------------------------------------------------------------------------- the melody, sung --
def _join(out: torch.Tensor, cents: torch.Tensor, edge: int, value: float, inward: int, length: int, span: int):
    """Blend the source ``cents`` into a held ``value`` over ``span`` frames next to ``edge`` (``inward`` +1: the
    stretch starts at ``edge``; -1: it ends there), so a kept stretch meets a note without a step."""
    for j in range(min(span, length)):
        k = edge + j if inward > 0 else edge - 1 - j
        w = float(_smoothstep(torch.tensor((j + 0.5) / span)))
        out[k] = value + (float(cents[k]) - value) * w


def _stairs(plats: list, voiced: torch.Tensor, ms: float, longest_ms: float = 45.0) -> list[bool]:
    """Which held notes of ``plats`` are a corrector's stairs: a run of notes each shorter than ``longest_ms``,
    stepping one way from the note before the run to the note after it, both of those held at least twice as
    long as the longest stair, all in one voiced run and at most 150 ms from the one to the other. A fast run
    of short notes is not stairs: its notes are as short as their neighbours."""
    out = [False] * len(plats)
    short = [(z - a) * ms < longest_ms for a, z, _, _ in plats]
    i = 1
    while i < len(plats) - 1:
        if not short[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(plats) - 1 and short[j + 1]:
            j += 1
        before, after, group = plats[i - 1], plats[j + 1], plats[i : j + 1]
        centres = [before[3]] + [p[3] for p in group] + [after[3]]
        rising = all(b > a for a, b in zip(centres[:-1], centres[1:], strict=True))
        falling = all(b < a for a, b in zip(centres[:-1], centres[1:], strict=True))
        longest = max(p[1] - p[0] for p in group)
        held = min(before[1] - before[0], after[1] - after[0]) >= 2 * longest
        joined = (after[0] - before[1]) * ms <= 150.0 and bool(voiced[before[1] - 1 : after[0] + 1].all())
        if (rising or falling) and held and joined:
            out[i : j + 1] = [True] * len(group)
        i = j + 1
    return out


def natural_f0(f0_hz: torch.Tensor, frame_rate: float, tuning: dict | None, style: HumanStyle | None = None,
               seed: int = 0) -> torch.Tensor:  # fmt: skip
    """
    The melody of a hard-tuned staircase ``f0_hz (T,)`` as a singer would sing it, so that a conversion does not
    inherit the source's snaps. ``tuning`` is :func:`detect_tuning`'s result (None: returned as it is).

    The notes are the held stretches on the tuning's grid. Every step between two of them in one voiced run
    becomes a glide centred on the step's time: an S-curve (humanize's smoothstep) over
    ``style.portamento_ms * sqrt(interval / 200 cents)``, 40 to 150 ms, never taking more than a fifth of either
    note, with a slight overshoot (half the style's) that settles in about 60 ms. A phrase's first note is
    approached with a small scoop from below (0.3 of the style's) inside its first quarter. A note longer than
    150 ms gets a gentle drift (a third of the style's wander), and one longer than 0.4 s a late vibrato (half
    the style's depth) from 40 % of the note on, faded in. Every addition is zero where a glide begins or ends,
    the voicing is the source's, and the notes' centres and times stay: a held note's median is within a few
    cents of its plateau. A stretch that is not a held note (a glide the source already had, an ornament longer
    than 100 ms) stays as it is, joined to its notes smoothly; a shorter one (the tracker's frames at a voicing
    edge) takes its note's pitch."""
    if tuning is None:
        return f0_hz
    f0 = f0_hz.detach().float().flatten().cpu()
    style = style or HumanStyle()
    g = torch.Generator().manual_seed(seed)
    voiced = f0 > 0
    cents = _cents(f0)
    plats = _plateaus(cents, voiced, frame_rate, float(tuning.get("offset_cents", 0.0)), tol=20.0, min_s=0.04,
                      min_frames=2)  # fmt: skip
    ms = 1000.0 / frame_rate
    # a stair is not a note: a corrector at 0 ms holds each note a slide passes for as long as the slide is near
    # it (a few tens of ms), and that stair, between the two notes the slide joins, is part of the slide
    plats = [p for p, stair in zip(plats, _stairs(plats, voiced, ms), strict=True) if not stair]
    if not plats:
        return f0_hz
    join = max(1, int(round(30.0 / ms)))
    t = torch.arange(f0.numel(), dtype=torch.float) + 0.5                          # frame centres, in frames
    out = cents.clone()
    extra = torch.zeros_like(cents)
    own = [[float(a), float(z)] for a, z, _, _ in plats]                          # each note's own stretch
    first = [False] * len(plats)
    overshoots = []
    for ra, rz in _runs(voiced):
        inside = [i for i, p in enumerate(plats) if ra <= p[0] < rz]
        if not inside:
            continue
        for i in inside:
            a, z, _, c = plats[i]
            out[a:z] = c
        a0, c0 = plats[inside[0]][0], plats[inside[0]][3]
        if (a0 - ra) * ms <= 100.0:
            out[ra:a0] = c0
            own[inside[0]][0] = float(ra)
            first[inside[0]] = True
        else:
            _join(out, cents, a0, c0, -1, a0 - ra, join)
        z9, c9 = plats[inside[-1]][1], plats[inside[-1]][3]
        if (rz - z9) * ms <= 100.0:
            out[z9:rz] = c9
            own[inside[-1]][1] = float(rz)
        else:
            _join(out, cents, z9, c9, 1, rz - z9, join)
        for i, j in zip(inside[:-1], inside[1:], strict=True):
            (a1, z1, _, c1), (a2, z2, _, c2) = plats[i], plats[j]
            gap = a2 - z1
            if gap * ms > 100.0:  # a stretch of its own between two notes: kept, joined smoothly
                _join(out, cents, z1, c1, 1, gap, join)
                _join(out, cents, a2, c2, -1, gap, join)
                continue
            interval = c2 - c1
            glide = min(150.0, max(40.0, style.portamento_ms * math.sqrt(abs(interval) / 200.0))) / ms
            half = max(gap / 2.0, min(glide / 2.0, gap / 2.0 + 0.2 * min(z1 - a1, z2 - a2)))
            snap = (z1 + a2) / 2.0
            lo, hi = snap - half, snap + half
            span = (t >= lo) & (t <= hi)
            out[span] = c1 + interval * _smoothstep((t[span] - lo) / max(2 * half, 1e-6))
            own[i][1] = min(own[i][1], lo)
            own[j][0] = max(own[j][0], hi)
            over = math.copysign(0.5 * style.overshoot_cents, interval) * min(1.0, abs(interval) / 300.0)
            overshoots.append((j, snap, half, hi, over))
    # a slight overshoot past the new note: it rises through the glide's second half, settles in ~60 ms, and is
    # gone (tapered over 20 ms) before the note's own glide out
    for j, snap, half, hi, over in overshoots:
        end = own[j][1]
        after = (t >= snap) & (t < end)
        rise = _smoothstep((t[after] - snap) / max(half, 1e-6))
        settle = torch.exp(-(t[after] - hi).clamp(min=0) * ms / 60.0)
        taper = ((end - t[after]) / max(1.0, 20.0 / ms)).clamp(0, 1)
        extra[after] += over * rise * settle * taper
    # a phrase's first note: a small scoop from below inside its first quarter (at most 60 ms)
    for i, (_, z, _, _) in enumerate(plats):
        if not first[i]:
            continue
        s = int(own[i][0])
        span = max(1, min(int(round(60.0 / ms)), (z - s) // 4))
        ramp = _smoothstep(torch.arange(span, dtype=torch.float) / span)
        extra[s : s + span] -= 0.3 * style.scoop_cents * (1 - ramp)
        own[i][0] = max(own[i][0], float(s + span))
    # gentle drift and a late vibrato on each note's own stretch, zero at its edges
    for i, (a, z, _, _) in enumerate(plats):
        s, e = int(math.ceil(own[i][0] - 0.5)), int(math.floor(own[i][1] - 0.5)) + 1
        length = e - s
        if length * ms < 150.0:
            continue
        taper_n = max(1, int(round(40.0 / ms)))
        pos = torch.arange(length, dtype=torch.float)
        taper = (_smoothstep(pos / taper_n) * _smoothstep((length - 1 - pos) / taper_n)).clamp(0, 1)
        wander = _slow_noise(length, frame_rate, 2.0, g)
        extra[s:e] += style.wander_cents / 3.0 * (wander - wander.mean()) * taper
        seconds = (z - a) * ms / 1000.0
        if seconds > 0.4:
            onset = max(style.vibrato_onset_ms, 400.0 * seconds) / ms - (s - a)
            ramp = ((pos - onset) / (250.0 / ms)).clamp(0, 1)
            rate = style.vibrato_rate_hz + style.vibrato_rate_drift_hz * _slow_noise(length, frame_rate, 0.7, g)
            phase = 2 * math.pi * torch.cumsum(rate, 0) / frame_rate
            depth = 0.5 * style.vibrato_depth_cents * (1 + 0.2 * pos / length)
            extra[s:e] += depth * ramp * taper * torch.sin(phase)
    sung = out + extra
    return torch.where(voiced, 440.0 * torch.pow(2.0, sung / 1200.0), torch.zeros_like(f0)).to(f0_hz.device)


# ---------------------------------------------------------------------------------- the tracker fix --
def clean_snaps(f0_hz: torch.Tensor, frame_rate: float, tuning: dict | None) -> torch.Tensor:
    """
    A tracked hard-tuned pitch ``f0_hz (T,)`` with its tracker noise taken off: each held note of the tuning's
    grid that is flat (spread under 4 cents, or three times the tuning's flatness) becomes its median, one that
    moves (a humanized note with its vibrato) a 5-frame running median; the frames between two notes that the
    tracker's window smeared over the step (up to 25 ms) go to whichever note they are nearer, so the step stays
    one frame sharp; octave slips are mended first. ``tuning`` None: returned as it is."""
    if tuning is None:
        return f0_hz
    f0 = mend_octaves(f0_hz.detach().float().flatten().cpu()[None])[0]
    voiced = f0 > 0
    cents = _cents(f0)
    plats = _plateaus(cents, voiced, frame_rate, float(tuning.get("offset_cents", 0.0)), tol=25.0, min_s=0.03,
                      min_frames=2)  # fmt: skip
    out = cents.clone()
    flat = max(4.0, 3.0 * float(tuning.get("flatness_cents", 1.0)))
    for a, z, _, c in plats:
        seg = cents[a:z]
        if float(seg.std()) <= flat or z - a < 5:
            out[a:z] = c
        else:
            padded = F.pad(seg[None, None], (2, 2), mode="replicate")[0, 0]
            out[a:z] = padded.unfold(0, 5, 1).median(-1).values
    for (_, z1, n1, c1), (a2, _, n2, c2) in zip(plats[:-1], plats[1:], strict=True):
        if n1 == n2 or a2 - z1 > max(1, round(0.025 * frame_rate)) or not bool(voiced[z1:a2].all()):
            continue
        for k in range(z1, a2):
            out[k] = c1 if abs(float(cents[k]) - c1) < abs(float(cents[k]) - c2) else c2
    return torch.where(voiced, 440.0 * torch.pow(2.0, out / 1200.0), torch.zeros_like(f0)).to(f0_hz.device)


__all__ = ["clean_snaps", "detect_tuning", "hard_tune", "hard_tune_batch", "natural_f0", "psola", "tune_rows",
           "tune_target", "tuning_evidence"]  # fmt: skip
