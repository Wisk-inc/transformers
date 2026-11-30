# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
YIN pitch tracking (de Cheveigne and Kawahara, 2002), vectorised in torch, in three steps.

The package's plain autocorrelation tracker (:func:`helix_lm.audio.singing.estimate_f0_autocorr`) takes the
highest correlation peak and reports an octave too high when a formant makes one harmonic loud. YIN's
cumulative-mean-normalised difference has a dip at the period and at its multiples, and the period is the first
dip that is deep. The prepare stage makes TriStream's pitch targets with this tracker from 2.4 on.

Until 2.8 that was all of it, and three things went wrong on hard singing:

* The frame was centred, and not the stretch of it that is compared. For a period of ``tau`` samples the
  tracker compares 20 ms with the 20 ms that start ``tau`` later, so what it measures sits ``(20 ms + tau) / 2``
  after the frame's start: about 9 ms before the frame's middle for a soprano. A vibrato of 200 cents at 7.5 Hz
  read 50 to 60 cents wrong for that reason alone, and the notes of a fast run were a frame late.
* 20 ms is two notes of a fast run, and several cycles of a high note where two would do.
* Nothing above 1100 Hz could be reported, and each frame chose its dip alone: a breathy note or a second voice
  under the lead could flip a frame to half or double the pitch.

So the tracker now works in three steps. The first is YIN as before, with frames timed for a middle pitch, and
it keeps the few deepest dips of every frame instead of one. The second picks one dip for each frame along the
whole clip at once (:func:`best_path`): a dip costs what it lacks in depth, a little more the longer its period
is than the frame's shortest, and moving costs by the distance in octaves, so the track holds its octave through
a few doubtful frames and still follows a leap. The third measures the period again around the chosen one, on a
window of about three periods centred on the frame's own time (:func:`refine`). Above the old ceiling a dip has
to be nearly perfect to count, which keeps a belted note with a strong second harmonic from reading an octave up.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

F0_MIN, F0_MAX = 50.0, 1100.0
F0_TOP = 2100.0            # the highest pitch reported at all (C7); above F0_MAX a dip must be deeper than STRICT
THRESHOLD = 0.12           # without the path: the first dip of the normalised difference under this is the period
VOICED = 0.35              # a frame whose best dip stays above this is unvoiced
STRICT = 0.06              # how deep a dip above F0_MAX has to be
PREFER = 0.1               # what a dip at twice the period has to be deeper by, to be taken for the period
CANDIDATES = 5             # dips kept for each frame
FREE, JUMP, JUMP_MOST = 0.25, 0.8, 0.6  # a move of up to FREE octaves between two frames costs nothing; past it
                           # JUMP for each octave, and never more than JUMP_MOST
SWITCH = 0.03              # the cost of going between voiced and unvoiced
SHALLOW = 0.6              # the shallowest dip that can be chosen when the frame has a deep one elsewhere
MISSING, ABSENT = 0.4, 0.01  # what a candidate costs when nothing sounds at its own frequency (under ABSENT of the
                           # frame's loudest partial, 40 dB): the common period of two voices is such a candidate.
                           # A trained voice can have its fundamental 30 dB under its second harmonic (a man's
                           # "o" on D4 in VocalSet), so the line is well under that
BEHIND, ALIKE, NOISY = 6.0, 0.02, 0.15  # a dip shallower than the deepest of the frame by more than ALIKE (and
                           # NOISY of that deepest dip: in a breathy frame the dips differ by chance) costs BEHIND
                           # times the rest: a shorter period that leaves part of the sound unexplained is a harmonic
PERIODS = 3.0              # the second measurement compares this many periods
BIG = 1e3


def _frames(wave: torch.Tensor, span: int, hop: int, count: int, before: int) -> torch.Tensor:
    """``(B, count, span)`` windows of ``wave (B, N)``; window ``i`` starts ``before`` samples before
    ``i * hop`` (after it when ``before`` is negative), zeros outside the sound."""
    if before >= 0:
        padded = F.pad(wave, (before, span + hop))
    else:
        padded = F.pad(wave[..., min(-before, wave.shape[-1]) :], (0, span + hop - before))
    return padded.unfold(-1, span, hop)[:, :count]


def _difference(frames: torch.Tensor, window, max_lag: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``d(tau) = sum_j (x_j - x_{j+tau})^2`` over ``window`` samples, for ``tau`` in ``0..max_lag``, by FFT; with
    it the energy of the first window and of each shifted one. ``window`` is a number, or one length for every
    frame ``(B, T)``."""
    n = frames.shape[-1]
    size = 1 << (2 * n - 1).bit_length()
    lags = torch.arange(max_lag + 1, device=frames.device)
    if torch.is_tensor(window):
        head = frames * (torch.arange(n, device=frames.device) < window[..., None])
        ends = lags + window[..., None]
        first = window[..., None]
    else:
        head = frames[..., :window]
        ends = (lags + window).expand(*frames.shape[:-1], -1)
        first = torch.full((*frames.shape[:-1], 1), window, device=frames.device)
    spec = torch.fft.rfft(frames, n=size)
    cross = torch.fft.irfft(spec * torch.fft.rfft(head, n=size).conj(), n=size)[..., : max_lag + 1]
    sq = F.pad(frames.pow(2).cumsum(-1), (1, 0))
    energy_head = sq.gather(-1, first)                                           # sum_{j<window} x_j^2
    energy_shift = sq.gather(-1, ends) - sq[..., : max_lag + 1]                  # sum_j x_{j+tau}^2
    return (energy_head + energy_shift - 2 * cross).clamp(min=0), energy_head, energy_shift


def _dips(curve: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For a curve ``(..., L)``: where it has a local minimum, how low the parabola through each point and its
    neighbours goes, and how far from the point (in samples, -1..1) that lowest place is."""
    left = F.pad(curve[..., :-1], (1, 0), value=float("inf"))
    right = F.pad(curve[..., 1:], (0, 1), value=float("inf"))
    is_dip = (curve <= left) & (curve <= right)
    bend = left - 2 * curve + right
    usable = is_dip & torch.isfinite(bend) & (bend > 1e-9)
    safe = torch.where(usable, bend, torch.ones_like(bend))
    slope = torch.where(usable, left - right, torch.zeros_like(curve))
    offset = (0.5 * slope / safe).clamp(-1, 1)
    depth = curve - slope.pow(2) / (8 * safe)
    return is_dip, depth, offset


def _scan(steps: torch.Tensor) -> torch.Tensor:
    """Running min-plus products of ``steps (B, N, S, S)`` along ``N``, in ``log2 N`` rounds."""
    out, reach = steps, 1
    while reach < steps.shape[1]:
        joined = (out[:, :-reach, :, :, None] + out[:, reach:, None, :, :]).amin(-2)
        out = torch.cat([out[:, :reach], joined], dim=1)
        reach *= 2
    return out


def best_path(cost: torch.Tensor, octave: torch.Tensor, jump: float = JUMP, most: float = JUMP_MOST,
              switch: float = SWITCH, free: float = FREE) -> torch.Tensor:  # fmt: skip
    """
    One state for every frame, the cheapest way through the clip: ``cost (B, T, K + 1)`` is what each of ``K``
    pitch candidates costs in each frame, and last what calling the frame unvoiced costs; ``octave (B, T, K)`` is
    the candidates' pitch on a log2 scale. Moving between two candidates is free up to ``free`` octaves (a
    vibrato, the step of a run), costs ``jump`` for each octave past that and never more than ``most``; going
    between voiced and unvoiced costs ``switch``. Returns the state ``(B, T)``.

    This is the Viterbi path, found without a loop over the frames: the cost of reaching every state from the
    left and from the right are two running products, and the path goes where their sum is lowest.
    """
    b, t, s = cost.shape
    if t == 1:
        return cost.argmin(-1)
    move = (((octave[:, :-1, :, None] - octave[:, 1:, None, :]).abs() - free).clamp(min=0) * jump).clamp(max=most)
    between = cost.new_full((b, t - 1, s, s), switch)
    between[:, :, :-1, :-1] = move
    between[:, :, -1, -1] = 0.0
    steps = between + cost[:, 1:, None, :]                                        # a move and the frame it reaches
    reach = torch.cat([cost[:, :1], (cost[:, :1, :, None] + _scan(steps)).amin(-2)], dim=1)
    # each state's best way in from the frame before, followed back from the cheapest last state by pointer
    # doubling: a frame-by-frame argmin of reach + onward mixes paths that cost the same
    back = (reach[:, :-1, :, None] + between).argmin(-2)                          # frame i + 1's state -> frame i's
    same = torch.arange(s, device=cost.device).expand(b, 1, s)
    maps, span = torch.cat([back, same], dim=1), 1
    while span < t:
        maps = maps.gather(-1, torch.cat([maps[:, span:], same.expand(b, span, s)], dim=1))
        span *= 2
    return maps.gather(-1, reach[:, -1].argmin(-1)[:, None, None].expand(b, t, 1))[..., 0]


def _presence(wave: torch.Tensor, lag: torch.Tensor, hop: int, centre: float, sample_rate: int) -> torch.Tensor:
    """How loud each candidate's own frequency is in its frame, against the frame's loudest partial under
    5 kHz: ``lag (B, T, K)`` in samples -> ``(B, T, K)``. A voice sounds at its fundamental; the common period
    of two voices a third or a fifth apart has a "fundamental" where neither of them sounds."""
    size = 2048
    count = lag.shape[1]
    frames = _frames(wave, size, hop, count, size // 2 - int(round(centre * hop)))
    spectrum = torch.fft.rfft(frames * torch.hann_window(size, device=wave.device), n=size).abs()
    loudest = spectrum[..., : int(5000.0 / sample_rate * size)].amax(-1, keepdim=True)
    place = (size / lag.clamp(min=2.0)).floor().long().clamp(1, size // 2 - 1)
    own = torch.maximum(spectrum.gather(-1, place), spectrum.gather(-1, place + 1))
    return own / loudest.clamp(min=1e-9)


def refine(wave: torch.Tensor, lag: torch.Tensor, hop: int, centre: float, max_lag: int, periods: float = PERIODS,
           least: int = 96, reach: float = 2 ** (3 / 12)) -> torch.Tensor:  # fmt: skip
    """
    The period again, where it matters: ``lag (B, T)`` is the period of each frame in samples (0 where there is
    none), and the result is the period measured on about ``periods`` of them around the frame's own time
    ``(i + centre) * hop``, looked for within three semitones of ``lag``. A frame with no clear dip there keeps
    the period it came with.
    """
    b, t = lag.shape
    known = lag > 0
    guess = torch.where(known, lag, torch.full_like(lag, max_lag / 2.0))
    window = (periods * guess).round().long().clamp(least, max_lag)
    span = 2 * max_lag + 1
    middle = (torch.arange(t, device=wave.device) + centre) * hop
    start = (middle[None] - (window + guess) / 2.0).round().long() + span        # in a sound padded by span
    padded = F.pad(wave, (span, 2 * span + hop))
    index = start[..., None] + torch.arange(span, device=wave.device)
    frames = padded.gather(-1, index.clamp(0, padded.shape[-1] - 1).reshape(b, -1)).reshape(b, t, span)
    low = (guess / reach).floor().clamp(min=2)[..., None]
    high = (guess * reach).ceil().clamp(max=max_lag)[..., None]
    used = torch.arange(span, device=wave.device) < window[..., None] + high.long() + 1
    frames = (frames - (frames * used).sum(-1, keepdim=True) / used.sum(-1, keepdim=True)) * used
    d, head, shifted = _difference(frames, window, max_lag)
    curve = d / (head + shifted + 1e-9)
    lags = torch.arange(max_lag + 1, device=wave.device)
    curve = torch.where((lags >= low) & (lags <= high), curve, torch.full_like(curve, float("inf")))
    best = curve.argmin(-1, keepdim=True)
    is_dip, _, offset = _dips(curve)
    clear = is_dip.gather(-1, best)[..., 0] & (best[..., 0] > low[..., 0]) & (best[..., 0] < high[..., 0])
    again = best[..., 0].float() + offset.gather(-1, best)[..., 0]
    return torch.where(known & clear, again, lag)


def yin_f0(wave: torch.Tensor, sample_rate: int, frame_rate: float, f_min: float = F0_MIN, f_max: float = F0_MAX,
           threshold: float = THRESHOLD, voiced: float = VOICED, return_confidence: bool = False,
           centre: float = 0.0, top: float = F0_TOP, path: bool = True, again: bool = True, calm: bool = True):
    """``(B, T)`` waveform -> ``(B, frames)`` F0 in Hz, 0 where unvoiced; frame ``i`` is centred at
    ``(i + centre) / frame_rate`` seconds (``centre=0.5``: the middle of codec frame ``i``). With
    ``return_confidence`` also how periodic each frame is, ``1 - d'`` at its deepest dip.

    ``top`` is the highest pitch reported; between ``f_max`` and ``top`` a dip has to be nearly perfect.
    ``path=False`` lets every frame choose alone by YIN's own rule (the first dip under ``threshold``),
    ``again=False`` leaves out the second measurement and ``calm=False`` the smoothing of doubtful frames
    (:func:`steady`); they are there to compare against."""
    squeeze = wave.dim() == 1
    wave = wave[None] if squeeze else wave
    if wave.dim() == 3 and wave.shape[1] == 1:  # (B, 1, N): one channel
        wave = wave[:, 0]
    wave = wave.float()
    hop = int(round(sample_rate / frame_rate))
    if wave.shape[0] == 0:  # no rows: nothing to track
        empty = wave.new_zeros(0, wave.shape[-1] // hop + 1)
        return (empty, empty.clone()) if return_confidence else empty
    max_lag = int(sample_rate / f_min)
    classic = max(2, int(sample_rate / f_max))
    min_lag = max(2, int(sample_rate / max(top, f_max)))
    window = max_lag
    span = window + max_lag + 1
    n_frames = wave.shape[-1] // hop + 1
    middle = int(round(sample_rate / 240.0))                                     # the first pass is timed for 240 Hz
    frames = _frames(wave, span, hop, n_frames, (window + middle) // 2 - int(round(centre * hop)))
    frames = frames - frames.mean(-1, keepdim=True)
    d, energy, _ = _difference(frames, window, max_lag)                          # (B, T, max_lag + 1)
    cum = d[..., 1:].cumsum(-1)
    lags = torch.arange(1, max_lag + 1, device=wave.device, dtype=d.dtype)
    cmnd = torch.ones_like(d)
    cmnd[..., 1:] = d[..., 1:] * lags / cum.clamp(min=1e-12)
    search = cmnd[..., min_lag : max_lag]                                        # lags min_lag .. max_lag-1
    is_dip, depth, offset = _dips(search)
    at = torch.arange(min_lag, max_lag, device=wave.device)
    loud = energy[..., 0] / window > 1e-6

    if path:
        limit = torch.where(at < classic, torch.full_like(depth[0, 0], STRICT), torch.full_like(depth[0, 0], SHALLOW))
        usable = is_dip & (depth < limit) & loud[..., None]
        longer = torch.log2(at.float() / min_lag)
        rank = torch.where(usable, depth + PREFER * longer, torch.full_like(depth, float("inf")))
        ranked, place = rank.topk(min(CANDIDATES, rank.shape[-1]), dim=-1, largest=False)
        there = torch.isfinite(ranked)
        octave = longer[place]
        nothing = torch.full_like(octave, float("inf"))
        dip = depth.gather(-1, place).clamp(min=0)
        deepest = torch.where(there, dip, nothing).amin(-1, keepdim=True)
        shortest = torch.where(there, octave, nothing).amin(-1, keepdim=True)
        missing = _presence(wave, place.float() + min_lag, hop, centre, sample_rate) < ABSENT
        # Two periods can both look right: T, and T/2 or T/3 when one harmonic carries most of the sound (a belt
        # on its second harmonic, a low voice with a formant on its third). A period that is a mere multiple of
        # the true one fits no better than it; a period that is too short leaves the other harmonics
        # unexplained, and its dip is that much shallower. So a short period is preferred only while its dip is
        # as deep as the deepest of the candidates that sound, and pays for every bit it is behind
        sounding = there & ~missing
        level = torch.where(sounding, dip, nothing).amin(-1, keepdim=True)
        level = torch.where(torch.isfinite(level), level, deepest)
        behind = (dip - level * (1.0 + NOISY) - ALIKE).clamp(min=0)
        local = dip + BEHIND * behind + (PREFER * (octave - shortest)).clamp(max=0.15) + MISSING * missing
        local = torch.where(there, local, nothing)
        local = local - local.amin(-1, keepdim=True) + deepest                   # the best one costs the frame's depth
        local = torch.where(there, local, torch.full_like(local, BIG))
        cost = torch.cat([local, torch.full_like(local[..., :1], voiced)], dim=-1)
        state = best_path(cost, -octave)
        is_voiced = state < place.shape[-1]
        state = state.clamp(max=place.shape[-1] - 1)[..., None]
        chosen = place.gather(-1, state)[..., 0]
        own = dip.gather(-1, state)[..., 0]                                      # how sure the chosen period is
        value = torch.where(there.any(-1), deepest[..., 0], torch.ones_like(own))
    else:
        under = is_dip & (search < threshold) & (at >= classic)
        allowed = torch.where(at >= classic, search, torch.full_like(search, float("inf")))
        chosen = torch.where(under.any(-1), under.float().argmax(-1), allowed.argmin(-1))
        value = own = search.gather(-1, chosen[..., None])[..., 0]
        is_voiced = (value < voiced) & loud
    period = chosen.float() + min_lag + offset.gather(-1, chosen[..., None])[..., 0]
    period = torch.where(is_voiced, period, torch.zeros_like(period))
    if again:
        period = refine(wave, period, hop, centre, max_lag)
    f0 = torch.where(is_voiced, sample_rate / period.clamp(min=1.0), torch.zeros_like(period))
    if calm:
        f0 = steady(f0, 1 - own)
    if squeeze:
        f0, value = f0[0], value[0]
    return (f0, (1 - value).clamp(0, 1)) if return_confidence else f0


def steady(f0: torch.Tensor, confidence: torch.Tensor, below: float = 0.8, width: int = 5) -> torch.Tensor:
    """A pitch track ``(B, T)`` with its doubtful frames calmed: a voiced frame whose ``confidence`` is under
    ``below`` takes the middle value of the voiced frames around it (``width`` wide). That is where a second
    voice under the lead, or a lot of breath, makes the measured period wander; a sure frame is left alone,
    so vibrato and runs keep their shape."""
    if f0.shape[-1] < width:
        return f0
    half = width // 2
    nothing = float("nan")
    log = torch.where(f0 > 0, torch.log2(f0.clamp(min=1.0)), torch.full_like(f0, nothing))
    around = F.pad(log[:, None], (half, half), value=nothing)[:, 0].unfold(-1, width, 1)
    middle = around.nanmedian(-1).values
    doubtful = (f0 > 0) & (confidence < below) & torch.isfinite(middle)
    return torch.where(doubtful, torch.pow(2.0, middle), f0)


__all__ = ["F0_MAX", "F0_MIN", "F0_TOP", "THRESHOLD", "VOICED", "best_path", "refine", "steady", "yin_f0"]
