# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Space on a produced vocal: echo and delay (slapback, tempo delays, ping-pong summed to mono, throws on phrase
ends) and long reverb (halls and plates, 1.5 to 4.5 s), for :mod:`helix_lm.music.vocal_fx`.

* :func:`detect_echo` reads the delay from the power cepstrum of the whole clip: a repeat ``w`` times the dry
  sound ``D`` later puts a ripple ``2 w cos(2 pi f D)`` on the log spectrum, a sharp peak of height ``w`` at
  quefrency ``D``. A feedback delay puts the next peak at ``2 D`` with height ``w (g - w / 2)``. The peak is
  sample-sharp, so a held note (whose rahmonics smear with any drift of pitch) does not pass for one. Per band
  the peak gives the tone of the repeats (their high and low cut). Whether the delay is thrown (sent only on
  the last word of a phrase) comes from a send measured along the clip: what is found again ``D`` later.
* :func:`remove_echo` undoes a constant delay exactly (its inverse filter in the frequency domain) and a thrown
  one with the measured send (the echo of the estimated dry sound is taken off, a few passes).
* :func:`apply_echo` puts a delay on a dry vocal; a throw is sent on the vocal's own phrase ends through a
  smooth gate, so nothing clicks where a throw starts or ends.
* :func:`detect_reverb`, :func:`remove_reverb` (late-reverb suppression with a per-band exponential decay
  model) and :func:`apply_reverb` (a per-band tail at a measured direct-to-reverberant ratio).
* :func:`space_batch` is the training augmentation of the heard input, vectorized like ``augment_batch``.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F


def on_cpu(function):
    """A function of a vocal that works on the CPU (its filters and windows are made there, it reads numbers out
    one at a time): a tensor given on the card is read on the CPU, and a tensor it gives back goes back to the
    card. Called with a card tensor it raised a device error until 2.9.2."""

    @functools.wraps(function)
    def wrapped(first, *args, **kwargs):
        if not torch.is_tensor(first) or first.device.type == "cpu":
            return function(first, *args, **kwargs)
        home = first.device
        out = function(first.detach().cpu(), *args, **kwargs)
        return out.to(home) if torch.is_tensor(out) else out

    return wrapped

# note values in beats, as delays are set on a tempo (T: triplet, D: dotted)
NOTES = {"1/16": 0.25, "1/8T": 1 / 3, "1/8": 0.5, "1/4T": 2 / 3, "1/8D": 0.75, "1/4": 1.0, "1/2T": 4 / 3,
         "1/4D": 1.5, "1/2": 2.0}  # fmt: skip
ROOM_BANDS = ((60.0, 250.0), (250.0, 1000.0), (1000.0, 4000.0), (4000.0, 11000.0))
TONE_BANDS = ((150.0, 300.0), (300.0, 600.0), (600.0, 1200.0), (1200.0, 2400.0), (2400.0, 4800.0), (4800.0, 9600.0))


# ------------------------------------------------------------------------------------------- helpers --
def _size(n: int) -> int:
    return 1 << (max(n, 2) - 1).bit_length()


def tone(freqs: torch.Tensor, high_cut: torch.Tensor | float | None, low_cut: torch.Tensor | float | None):
    """The magnitude of a second-order high cut times a second-order low cut, zero phase: the tone of the
    repeats. ``freqs (M,)``; the cuts are numbers, ``None`` (no cut) or ``(B, 1)`` tensors for a batch."""
    out = torch.ones_like(freqs)
    if high_cut is not None:
        out = out / (1.0 + (freqs / high_cut) ** 4).sqrt()
    if low_cut is not None:
        out = out / (1.0 + (low_cut / freqs.clamp(min=1.0)) ** 4).sqrt()
    return out


def _echo_response(freqs: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    """The frequency response of the wet path alone: ``w F z / (1 - g F z)`` with ``z`` the delay, or for a
    ping-pong with a second time ``D2`` summed to mono, ``w F z1 (1 + g F z2) / (1 - g^2 F^2 z1 z2)``."""
    w, g = float(params["level"]), float(params.get("feedback", 0.0))
    shape = tone(freqs, params.get("high_cut"), params.get("low_cut"))
    omega = 2 * math.pi * freqs / sample_rate
    d1 = float(params["delay_ms"]) / 1000 * sample_rate
    z1 = torch.polar(torch.ones_like(freqs), -omega * d1)
    if params.get("delay2_ms"):
        z2 = torch.polar(torch.ones_like(freqs), -omega * float(params["delay2_ms"]) / 1000 * sample_rate)
        return w * shape * z1 * (1 + g * shape * z2) / (1 - g * g * shape * shape * z1 * z2)
    return w * shape * z1 / (1 - g * shape * z1)


def _tail_samples(params: dict, sample_rate: int, most: float = 30.0) -> int:
    """How long the repeats last until they are 80 dB down (at most ``most`` seconds)."""
    g = max(1e-3, abs(float(params.get("feedback", 0.0))))
    level = max(1e-3, abs(float(params["level"])))
    repeats = 1 + max(0.0, math.log(1e-4 / level) / math.log(min(g, 0.95)))
    span = float(params["delay_ms"]) + float(params.get("delay2_ms") or 0.0)
    return int(min(most, repeats * span / 1000 + 0.05) * sample_rate)


def frame_levels(waves: torch.Tensor, sample_rate: int, hop_ms: float = 10.0) -> torch.Tensor:
    """``(B, N)`` -> ``(B, T)`` level in dB of 30 ms windows every ``hop_ms``."""
    hop = max(1, int(sample_rate * hop_ms / 1000))
    width = max(hop, int(0.03 * sample_rate))
    power = F.avg_pool1d(F.pad(waves.pow(2)[:, None], (width // 2, width // 2)), width, hop)[:, 0]
    return 10 * torch.log10(power + 1e-10)


def phrase_activity(waves: torch.Tensor, sample_rate: int, hop_ms: float = 10.0, floor_db: float = -30.0,
                    gap: float = 0.15, blip: float = 0.08) -> torch.Tensor:  # fmt: skip
    """``(B, N)`` -> ``(B, T)`` bool: where a phrase sounds (within ``floor_db`` of the clip's loudest 30 ms),
    with gaps shorter than ``gap`` seconds filled and blips shorter than ``blip`` dropped."""
    db = frame_levels(waves, sample_rate, hop_ms)
    active = (db > db.amax(-1, keepdim=True) + floor_db).float()[:, None]
    k = max(1, int(gap * 1000 / hop_ms)) | 1

    def pool(x, size):
        return F.max_pool1d(x, size, 1, size // 2)

    closed = -pool(-pool(active, k), k)
    k = max(1, int(blip * 1000 / hop_ms)) | 1
    return pool(-pool(-closed, k), k)[:, 0] > 0.5


def phrase_ends(waves: torch.Tensor, sample_rate: int, hop_ms: float = 10.0, **kw) -> torch.Tensor:
    """``(B, N)`` -> ``(B, T)`` bool: the last sounding frame of each phrase that is followed by a gap (the end
    of the clip counts when the voice stops 150 ms before it)."""
    active = phrase_activity(waves, sample_rate, hop_ms, **kw)
    after = F.pad(active[:, 1:], (0, 1), value=False)
    ends = active & ~after
    quiet = max(1, int(150 / hop_ms))
    ends[:, -quiet:] = False  # the clip ends mid-sound: no phrase end there
    return ends


def throw_send(waves: torch.Tensor, sample_rate: int, length: float | torch.Tensor = 0.35, ramp_ms: float = 15.0,
               hop_ms: float = 10.0) -> torch.Tensor:  # fmt: skip
    """``(B, N)`` -> ``(B, N)`` send gain in 0..1: on for the last ``length`` seconds (a number or ``(B,)``) of
    each phrase that ends in the clip, with raised-cosine ramps of ``ramp_ms``: a gate that never clicks."""
    b, n = waves.shape
    ends = phrase_ends(waves, sample_rate, hop_ms).float()  # (B, T)
    t = ends.shape[-1]
    length = torch.as_tensor(length, dtype=torch.float, device=waves.device).reshape(-1).expand(b)
    reach = (length * 1000 / hop_ms).round().long().clamp(min=1)
    most = int(reach.max())
    # frame i is sent when a phrase end lies in i .. i + reach: a look-ahead max over the end marks
    padded = F.pad(ends, (0, most))
    window = padded.unfold(-1, most + 1, 1)[:, :t]  # (B, T, most + 1)
    within = torch.arange(most + 1, device=waves.device)[None, None] <= reach[:, None, None]
    gate = (window * within).amax(-1)
    # smooth to ramps and bring to samples
    hop = max(1, int(sample_rate * hop_ms / 1000))
    k = max(1, int(ramp_ms / hop_ms)) * 2 + 1
    gate = F.avg_pool1d(F.pad(gate[:, None], (k // 2, k // 2), mode="replicate"), k, 1)[:, 0]
    gate = F.interpolate(gate[:, None], size=t * hop, mode="linear", align_corners=False)[:, 0]
    gate = F.pad(gate, (0, max(0, n - gate.shape[-1])))[:, :n]
    return 0.5 - 0.5 * torch.cos(math.pi * gate.clamp(0, 1))


# ------------------------------------------------------------------------------------------- echo --
def _band_cepstrum(spectrum_log: torch.Tensor, freqs: torch.Tensor, lo: float, hi: float, size: int) -> torch.Tensor:
    """The complex cepstrum of the log power between ``lo`` and ``hi`` Hz under a Hann taper, scaled so a
    ripple ``2 a cos(2 pi f D)`` reads ``a`` at quefrency ``D`` (samples)."""
    band = (freqs >= lo) & (freqs <= hi)
    idx = band.nonzero().flatten()
    if idx.numel() < 16:
        return torch.zeros(size, dtype=torch.complex64)
    taper = torch.zeros_like(freqs)
    taper[idx] = torch.hann_window(idx.numel(), periodic=False, dtype=freqs.dtype)
    values = spectrum_log - (spectrum_log * taper).sum() / taper.sum()
    full = torch.zeros(size, dtype=torch.complex64)
    full[: freqs.numel()] = (values * taper).to(torch.complex64)
    return torch.fft.ifft(full) * size / taper.sum()


def _log_power(vocal: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    n = vocal.shape[-1]
    size = _size(2 * n)
    spec = torch.fft.rfft((vocal - vocal.mean()).float(), size)
    power = spec.real**2 + spec.imag**2
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate)
    band = (freqs >= 150) & (freqs <= min(9600.0, sample_rate / 2 * 0.9))
    floor = power[band].mean() * 1e-5 + 1e-20
    return (power + floor).log(), freqs, size


def _sharp(values: torch.Tensor, reach: int = 24, guard: int = 3) -> torch.Tensor:
    """``values`` minus the median of its neighbourhood (``guard`` to ``reach`` samples away): what is sharp."""
    pad = F.pad(values[None, None], (reach, reach), mode="replicate")[0, 0]
    windows = pad.unfold(0, 2 * reach + 1, 1)
    keep = torch.ones(2 * reach + 1, dtype=torch.bool)
    keep[reach - guard : reach + guard + 1] = False
    return values - windows[:, keep].median(-1).values


def _peak_near(curve: torch.Tensor, at: float, reach: int = 3) -> tuple[float, float]:
    """The largest |value| within ``reach`` samples of ``at``: ``(signed value, position)``."""
    lo, hi = max(0, round(at) - reach), min(curve.numel(), round(at) + reach + 1)
    if hi <= lo:
        return 0.0, at
    part = curve[lo:hi]
    i = int(part.abs().argmax())
    return float(part[i]), float(lo + i)


def _vibrato_quefrencies(vocal: torch.Tensor, sample_rate: int, f0: torch.Tensor | None = None
                         ) -> list[tuple[float, float]]:  # fmt: skip
    """Quefrency ranges (samples) a vibrato or a trill fills: frequency modulation at ``r`` Hz puts sidebands
    ``r`` apart around every harmonic, a ripple on the log spectrum that reads as an echo ``1 / r`` (and twice,
    three times that) long. On 71 VocalSet takes they were most of the false echoes (97 to 340 ms). The rate is
    the autocorrelation peak of the pitch curve's wobble between 3 and 10 Hz; once and twice its period are
    barred. ``f0`` is the pitch at 100 frames a second when it was tracked already."""
    f0 = _pitch(vocal, sample_rate) if f0 is None else f0
    voiced = f0 > 0
    if int(voiced.sum()) < 50:
        return []
    cents = 1200 * torch.log2(f0.clamp(min=1.0) / 440.0)
    # the line under the vibrato: a running median over 310 ms of the voiced frames. A running mean turns every
    # step from one note to the next into a ramp, and in a line that moves, the ramps' leftovers swamp the wobble
    # (the rate was then not found, and the vibrato read as an echo)
    held = torch.where(voiced, cents, torch.full_like(cents, float("nan")))
    smooth = F.pad(held[None, None], (15, 15), mode="replicate")[0, 0].unfold(0, 31, 1).nanmedian(-1).values
    wobble = torch.where(voiced & torch.isfinite(smooth), cents - smooth, torch.zeros_like(cents))
    wobble = torch.where(wobble.abs() < 250, wobble, torch.zeros_like(wobble))
    size = _size(2 * wobble.numel())
    spec = torch.fft.rfft(wobble, size)
    corr = torch.fft.irfft(spec.real**2 + spec.imag**2, size)[:40]
    if float(corr[0]) <= 0:
        return []
    corr = corr / corr[0]
    lag = int(corr[10:34].argmax()) + 10  # 100 to 330 ms
    if float(corr[lag]) < 0.25:
        return []
    a, b, c = (float(corr[lag + k]) for k in (-1, 0, 1))
    between = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-9 else 0.0  # the peak between frames
    period = (lag + max(-0.5, min(0.5, between))) / 100.0 * sample_rate
    reach = 0.04 * period + 0.008 * sample_rate  # the rate drifts within a take; a sideband ripple is that wide
    # once and twice the period: where the false echoes of the sung takes were (97 to 340 ms). Three times it
    # would bar 430 to 600 ms, where a quarter-note delay of most tempos sits, and no false echo was there
    return [(k * (period - reach), k * (period + reach)) for k in (1, 2)]


def _pitch(vocal: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """The pitch at 100 frames a second (0 where unvoiced)."""
    from ..audio.singing import estimate_f0

    return estimate_f0(vocal[None], sample_rate, frame_rate=100.0)[0]


def rahmonic_share(f0: torch.Tensor, lag: float, sample_rate: int, tol: float = 2.5) -> float:
    """The share of the voiced frames of ``f0`` whose period goes into ``lag`` (samples) a whole number of times, to
    ``tol`` samples. A note held at one pitch has a sharp cepstral peak at every multiple of its period, and a
    hard-tuned voice holds every note at exactly one pitch: where the multiples of two of its notes meet (12
    periods of D4 are 16 of G4, 40.9 ms) the peak reads as an echo. A real delay lines up with as many frames as
    chance gives, about ``2 tol`` over the period (5 % for a voice at 250 Hz): :func:`rahmonic_chance`."""
    voiced = f0 > 0
    if int(voiced.sum()) < 10:
        return 0.0
    period = sample_rate / f0[voiced].double()
    whole = (lag / period).round().clamp(min=1.0)
    return float(((whole * period - lag).abs() <= tol).float().mean())


def rahmonic_chance(f0: torch.Tensor, sample_rate: int, tol: float = 2.5) -> float:
    """The share :func:`rahmonic_share` gives a lag that has nothing to do with the pitch."""
    voiced = f0 > 0
    if int(voiced.sum()) < 10:
        return 0.0
    return float((2 * tol / (sample_rate / f0[voiced].double())).clamp(max=1.0).mean())


def _echo_peak(vocal: torch.Tensor, sample_rate: int, lo: int, hi: int,
               banned: list[tuple[float, float]] | None = None, f0: torch.Tensor | None = None) -> dict:  # fmt: skip
    """The sharpest cepstral peak between ``lo`` and ``hi`` samples: its score (robust standard deviations over
    the neighbourhood's median), the delay to a fraction of a sample and the cepstra to read the rest from. With
    the pitch ``f0`` (100 frames a second), a peak that the voiced frames explain as a multiple of their period
    far more often than chance (:func:`rahmonic_share` over 12 % and two and a half times
    :func:`rahmonic_chance`) is a held note's own peak, and is passed over for the next one."""
    logp, freqs, size = _log_power(vocal, sample_rate)
    ceps = _band_cepstrum(logp, freqs, 150.0, min(9600.0, sample_rate / 2 * 0.9), size)
    mag = ceps.abs()[: hi + 64]
    sharp = _sharp(mag)
    region = sharp[lo:hi]
    spread = 1.4826 * (region - region.median()).abs().median() + 1e-6
    score = (sharp - region.median()) / spread
    for a, b in banned or []:
        score[max(0, int(a)) : max(0, int(b) + 1)] = 0.0
    best = int(score[lo:hi].argmax()) + lo
    most = max(0.12, 2.5 * rahmonic_chance(f0, sample_rate)) if f0 is not None else 1.0
    for _ in range(20 if f0 is not None else 0):  # held notes' own peaks, the sharpest first
        if rahmonic_share(f0, float(best), sample_rate) <= most:
            break
        score[max(lo, best - 3) : best + 4] = 0.0
        best = int(score[lo:hi].argmax()) + lo
    # a repeat at D also shows at 2D, 3D: when a third or a half of the peak holds a peak, that is the delay
    for div in (3, 2):
        if best / div >= lo:
            value, at = _peak_near(score, best / div, 2)
            if value > max(9.0, 0.35 * float(score[best])):
                best = int(at)
                break
    first, at = _peak_near(ceps.real, best, 2)
    a, b, c = (float(mag[min(int(at) + k, mag.numel() - 1)]) for k in (-1, 0, 1))
    offset = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-12 else 0.0
    return {"score": float(score[best]), "first": first, "at": at, "delay": (at + max(-0.5, min(0.5, offset))),
            "logp": logp, "freqs": freqs, "size": size, "real": ceps.real}  # fmt: skip


def phrase_end_weight(vocal: torch.Tensor, sample_rate: int, before: float = 1.2, after: float = 1.8) -> torch.Tensor:
    """``(N,)`` -> ``(N,)`` in 0..1: windows from ``before`` seconds ahead of each phrase end to ``after`` past it
    (where a throw and its first repeats live), with 50 ms ramps."""
    ends = phrase_ends(vocal[None], sample_rate, 10.0, floor_db=-25.0)[0].float()
    a, b = int(before * 100), int(after * 100)
    mask = F.max_pool1d(F.pad(ends[None, None], (b, a)), a + b + 1, 1)[0, 0][: ends.numel()]
    mask = F.avg_pool1d(F.pad(mask[None, None], (2, 2), mode="replicate"), 5, 1)[0, 0]
    hop = int(0.01 * sample_rate)
    mask = F.interpolate(mask[None, None], size=mask.numel() * hop, mode="linear")[0, 0]
    return F.pad(mask, (0, max(0, vocal.shape[-1] - mask.numel())))[: vocal.shape[-1]]


@on_cpu
def detect_echo(vocal: torch.Tensor, sample_rate: int, tempo_bpm: float | None = None, min_ms: float = 40.0,
                max_ms: float = 1800.0, threshold: float = 25.0, min_level: float = 0.05,
                debug: bool = False, held: bool = False) -> dict | None:  # fmt: skip
    """
    The delay on a produced vocal ``(N,)``, or ``None`` when there is none. Returns ``delay_ms``, ``level``
    (the first repeat against the dry sound, linear), ``feedback``, ``high_cut`` / ``low_cut`` (Hz, ``None`` when
    the repeats are not cut there), ``thrown`` (sent only on phrase ends) with ``send_fraction`` (the share of the
    sung time that is sent) and ``throw_seconds``, ``kind`` (slapback, delay or throw), the note value on
    ``tempo_bpm`` when one is given (``note``, ``sync_error_ms``), and ``score`` (the peak in robust standard
    deviations of the cepstrum around it). The whole clip is read, and then only the stretches around phrase
    ends (where throws live, not diluted by the rest); the clearer of the two counts. ``debug`` returns the
    best candidate even when it does not pass. ``held``: the voice is hard-tuned, every note held at one pitch,
    and a repeat has to be 0.1 of the dry sound at least (the notes' own peaks reach 0.07 on a test line).
    """
    vocal = vocal.float()
    if held:  # a hard-tuned voice: its held notes' own peaks reach 0.07, a produced delay is louder than that
        min_level = max(min_level, 0.1)
    if vocal.shape[-1] < int(3 * min_ms / 1000 * sample_rate) or float(vocal.abs().max()) <= 0:
        return None
    lo = int(min_ms / 1000 * sample_rate)
    hi = min(int(max_ms / 1000 * sample_rate), vocal.shape[-1] // 2)
    if hi <= lo + 64:
        return None
    f0 = _pitch(vocal, sample_rate)
    banned = _vibrato_quefrencies(vocal, sample_rate, f0)
    whole = _echo_peak(vocal, sample_rate, lo, hi, banned, f0)
    weight = phrase_end_weight(vocal, sample_rate)
    peak, where = whole, "whole"
    if 0.05 < float(weight.mean()) < 0.9:
        ends = _echo_peak(vocal * weight, sample_rate, lo, hi, banned, f0)
        if ends["score"] > 1.25 * whole["score"]:
            peak, where = ends, "phrase_ends"
    if (peak["score"] < threshold or peak["first"] < min_level) and not debug:
        return None
    at, delay = peak["at"], peak["delay"] / sample_rate
    logp, freqs, size = peak["logp"], peak["freqs"], peak["size"]
    # the tone: the peak per band against the loudest band; the feedback from the loudest band at D and 2D
    per_band, second = [], []
    for low, high in TONE_BANDS:
        if high > sample_rate / 2 * 0.95:
            per_band.append(float("nan"))
            second.append(0.0)
            continue
        band = _band_cepstrum(logp, freqs, low, high, size).real
        per_band.append(max(0.0, _peak_near(band, at, 3)[0]))
        second.append(_peak_near(band, 2 * peak["delay"], 4)[0])
    known = [i for i, v in enumerate(per_band) if not math.isnan(v)]
    loudest = max(known, key=lambda i: per_band[i]) if known else None
    passband = per_band[loudest] if loudest is not None else peak["first"]
    ratio = second[loudest] / max(passband, 1e-6) if loudest is not None else 0.0
    out = {"delay_ms": 1000 * delay, "level": max(peak["first"], passband), "feedback": 0.0,
           "high_cut": _cut(per_band, passband, upper=True), "low_cut": _cut(per_band, passband, upper=False),
           "score": peak["score"], "cepstral_level": peak["first"], "found_in": where}  # fmt: skip
    # thrown or constant: where along the clip the dry sound is found again D later
    send = measure_send(vocal, sample_rate, out)
    active = phrase_activity(vocal[None], sample_rate)[0]
    hop = int(0.01 * sample_rate)
    frames = min(active.numel(), send.numel() // hop)
    sent = send[: frames * hop].reshape(frames, hop).mean(-1) > 0.5
    sung = active[:frames]
    fraction = float((sent & sung).sum()) / max(1, int(sung.sum()))
    out["send_fraction"] = fraction
    out["thrown"] = fraction < 0.45 or (where == "phrase_ends" and fraction < 0.6)
    if out["thrown"]:
        runs = _runs(sent)
        out["throw_seconds"] = sum(b - a for a, b in runs) / max(1, len(runs)) * 0.01 if runs else 0.35
        out["level"] = _gap_level(vocal, sample_rate, out, send)
    out["feedback"] = max(0.0, min(0.95, ratio + out["level"] / 2))
    out["kind"] = "throw" if out["thrown"] else ("slapback" if delay <= 0.16 and out["feedback"] < 0.2 else "delay")
    if tempo_bpm:
        beat = 60.0 / tempo_bpm
        name, value = min(NOTES.items(), key=lambda kv: abs(kv[1] * beat - delay))
        out["note"], out["sync_error_ms"] = name, 1000 * (delay - value * beat)
    return out


def _cut(per_band: list[float], passband: float, upper: bool) -> float | None:
    """Where the per-band level falls under 0.6 of the passband, going up (high cut) or down (low cut)."""
    order = list(range(len(per_band)))
    peak = max((i for i in order if not math.isnan(per_band[i])), key=lambda i: per_band[i], default=None)
    if peak is None or passband <= 0:
        return None
    steps = order[peak + 1 :] if upper else order[:peak][::-1]
    prev_ratio, prev = 1.0, peak
    for i in steps:
        value = per_band[i]
        if math.isnan(value):
            break
        ratio = value / passband
        if ratio < 0.6:
            # interpolate on the log of the band centres between the last band over and the first under
            low, high = (math.log(math.sqrt(TONE_BANDS[j][0] * TONE_BANDS[j][1])) for j in (prev, i))
            frac = (prev_ratio - 0.6) / max(prev_ratio - ratio, 1e-6)
            return math.exp(low + frac * (high - low))
        prev_ratio, prev = ratio, i
    return None


def _runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    edges = torch.diff(F.pad(mask.long(), (1, 1)))
    starts, stops = (edges == 1).nonzero().flatten().tolist(), (edges == -1).nonzero().flatten().tolist()
    return list(zip(starts, stops, strict=False))


def measure_send(vocal: torch.Tensor, sample_rate: int, params: dict, passes: int = 3,
                 window_ms: float = 80.0) -> torch.Tensor:  # fmt: skip
    """``(N,)`` -> ``(N,)``: how much of each moment is sent into the delay, measured. For a window at ``t`` the
    part of the sound at ``t + D`` that the echo model does not yet explain is regressed on the dry estimate at
    ``t`` (filtered as the repeats are): about 1 where the moment is sent, about 0 where it is not. Two or three
    passes put the repeats of repeats (the feedback) where they belong."""
    n = vocal.shape[-1]
    d = round(float(params["delay_ms"]) / 1000 * sample_rate)
    w, g = float(params["level"]), float(params.get("feedback", 0.0))
    size = _size(n + _tail_samples(params, sample_rate, 8.0))
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate)
    shape = tone(freqs, params.get("high_cut"), params.get("low_cut"))
    response = _echo_response(freqs, sample_rate, params)
    win = max(8, int(window_ms / 1000 * sample_rate))
    send = torch.zeros(n)
    echo = torch.zeros(n)
    total = float(vocal.pow(2).mean()) + 1e-12
    for _ in range(passes):
        dry = vocal - echo
        shaped = torch.fft.irfft(torch.fft.rfft(dry, size) * shape, size)[:n] * w  # what a full send repeats
        fed = torch.fft.irfft(torch.fft.rfft(echo, size) * shape, size)[:n] * g  # the feedback of the echo
        later = F.pad(vocal[d:], (0, d))  # the sound D after each moment
        rest = later - fed
        num, den = _moving_sum(rest * shaped, win), _moving_sum(shaped * shaped, win)
        est = (num / (den + 1e-3 * total * w * w * win)).clamp(0.0, 1.2)
        # a send is a held gesture: a median over 0.1 s takes out single windows that correlate by chance
        k = max(1, int(0.1 * sample_rate) // 400) | 1
        coarse = F.avg_pool1d(est[None, None], 400, 400, ceil_mode=True)[0, 0]
        coarse = F.pad(coarse[None, None], (k // 2, k // 2), mode="replicate")[0, 0].unfold(0, k, 1).median(-1).values
        send = F.interpolate(coarse[None, None], size=coarse.numel() * 400, mode="linear")[0, 0][:n]
        send = F.pad(send, (0, n - send.numel())).clamp(0, 1)
        echo = torch.fft.irfft(torch.fft.rfft(send * (vocal - echo), size) * response, size)[:n]
    return send


def _moving_sum(x: torch.Tensor, width: int) -> torch.Tensor:
    """The sum of ``x (N,)`` over ``width`` samples centred on each point (running sums in float64)."""
    total = F.pad(x.double().cumsum(0), (1, 0))
    n = x.numel()
    hi = (torch.arange(n) + width // 2 + 1).clamp(max=n)
    lo = (torch.arange(n) - (width - width // 2) + 1).clamp(min=0)
    return (total[hi] - total[lo]).float()


def _gap_level(vocal: torch.Tensor, sample_rate: int, params: dict, send: torch.Tensor) -> float:
    """The level of a thrown delay: the first repeat against the sent word, where the repeat lands."""
    d = round(float(params["delay_ms"]) / 1000 * sample_rate)
    size = _size(vocal.shape[-1] + d)
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate)
    shape = tone(freqs, params.get("high_cut"), params.get("low_cut"))
    source = torch.fft.irfft(torch.fft.rfft(vocal * send, size) * shape, size)[: vocal.shape[-1]]
    later = F.pad(vocal[d:], (0, d))
    weight = send
    num = float((later * source * weight).sum())
    den = float((source * source * weight).sum()) + 1e-9
    return max(0.0, min(1.5, num / den))


def apply_echo(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    """A delay on a dry vocal ``(N,)`` (or ``(B, N)``), the same length back. ``params`` as :func:`detect_echo`
    gives them (``delay_ms``, ``level``, ``feedback``, ``high_cut``, ``low_cut``, ``thrown``, ``throw_seconds``;
    ``delay2_ms`` for a ping-pong with a second time). A throw is sent on the vocal's own phrase ends through a
    gate with raised-cosine ramps, and the repeats pass the same tone filter each time round."""
    x = vocal.float()
    flat = x.reshape(-1, x.shape[-1])
    n = flat.shape[-1]
    size = _size(n + _tail_samples(params, sample_rate))
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate).to(x.device)
    response = _echo_response(freqs, sample_rate, params)
    source = flat
    if params.get("thrown"):
        source = flat * throw_send(flat, sample_rate, float(params.get("throw_seconds", 0.35)))
    wet = torch.fft.irfft(torch.fft.rfft(source, size) * response, size)[:, :n]
    return (flat + wet).reshape(x.shape)


@on_cpu
def remove_echo(vocal: torch.Tensor, sample_rate: int, params: dict, passes: int = 3) -> torch.Tensor:
    """The vocal ``(N,)`` without its repeats. A constant delay is undone by its inverse filter,
    ``(1 - g F z) / (1 + (w - g) F z)``, which is causal and stable while ``|w - g| < 1``. A thrown delay is taken
    off where it was sent: the send is measured (:func:`measure_send`) and the echo of the dry estimate is
    subtracted, ``passes`` times, so repeats that land on the next thrown word are not sent again."""
    x = vocal.float()
    n = x.shape[-1]
    w, g = float(params["level"]), float(params.get("feedback", 0.0))
    if abs(w - g) >= 0.98:
        return x
    size = _size(n + _tail_samples(params, sample_rate))
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate)
    response = _echo_response(freqs, sample_rate, params)
    spectrum = torch.fft.rfft(x, size)
    if not params.get("thrown"):
        return torch.fft.irfft(spectrum / (1 + response), size)[:n]
    send = measure_send(x, sample_rate, params)
    dry = x
    for _ in range(passes):
        dry = x - torch.fft.irfft(torch.fft.rfft(send * dry, size) * response, size)[:n]
    return dry


# ----------------------------------------------------------------------------------------- reverb --
def _band_decay(wave: torch.Tensor, sample_rate: int, lo: float, hi: float, hop_ms: float = 10.0) -> list[float]:
    """Decay rates (dB a second) of the free decays in one band: after each level peak that is followed by
    a fall of 20 dB without a new onset, the slope of a line fitted from 5 to 25 dB under the peak."""
    n_fft, hop = 1024, int(sample_rate * hop_ms / 1000)
    spec = torch.stft(wave, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs().pow(2)
    freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
    band = spec[(freqs >= lo) & (freqs < hi)].mean(0)
    db = 10 * torch.log10(band + 1e-12)
    db = F.avg_pool1d(F.pad(db[None, None], (2, 2), mode="replicate"), 5, 1)[0, 0]
    peak_db = float(db.max())
    slopes = []
    i, n = 0, db.numel()
    while i < n - 5:
        if db[i] < peak_db - 40 or db[i] < db[max(0, i - 3) : i + 4].max():
            i += 1
            continue
        top, j, lowest = float(db[i]), i + 1, float(db[i])
        while j < n and float(db[j]) < lowest + 2.0 and lowest > top - 30 and j - i < int(8000 / hop_ms):
            lowest = min(lowest, float(db[j]))
            j += 1
        if lowest <= top - 25:
            seg = db[i:j]
            keep = (seg <= top - 5) & (seg >= top - 25)
            if int(keep.sum()) >= 4:
                t = torch.arange(seg.numel(), dtype=torch.float)[keep] * hop_ms / 1000
                y = seg[keep]
                tm, ym = t.mean(), y.mean()
                slope = float(((t - tm) * (y - ym)).sum() / ((t - tm).pow(2).sum() + 1e-9))
                if slope < -1.0:
                    slopes.append(-slope)
        i = max(j, i + 1)
    return slopes


@on_cpu
def detect_reverb(vocal: torch.Tensor, sample_rate: int) -> dict | None:
    """The room on a produced vocal: ``decays`` (T60 in seconds per band of ``ROOM_BANDS``), ``t60`` (the
    1-4 kHz band), ``pre_delay`` (seconds) and ``drr_db`` (direct to reverberant ratio), or ``None`` when no
    free decay is found. The T60 of a band is 60 dB over the slowest steady fall a voice cannot make faster
    than the room lets it: the median of the falls, which the voice's own fades only slow down."""
    vocal = vocal.float()
    decays = []
    for lo, hi in ROOM_BANDS:
        hi = min(hi, sample_rate / 2 - 100)
        slopes = _band_decay(vocal, sample_rate, lo, hi)
        decays.append(60.0 / float(torch.tensor(slopes).quantile(0.5)) if len(slopes) >= 2 else float("nan"))
    known = [d for d in decays if not math.isnan(d)]
    if not known:
        return None
    middle = decays[2] if not math.isnan(decays[2]) else sorted(known)[len(known) // 2]
    decays = [middle if math.isnan(d) else d for d in decays]
    drr, pre = _direct_ratio(vocal, sample_rate, middle)
    return {"decays": [min(8.0, d) for d in decays], "t60": min(8.0, middle), "pre_delay": pre, "drr_db": drr}


def _direct_ratio(vocal: torch.Tensor, sample_rate: int, t60: float) -> tuple[float, float]:
    """The direct-to-reverberant ratio from the drop at phrase ends: when the voice stops the level falls at
    once from direct plus reverb to the reverb, which then decays at the room's rate. The tail fitted 60 to
    300 ms after the stop and taken back to the stop gives the reverb's level there. The pre-delay is read as
    how long the level holds after the stop before the tail's slope takes over (0 to 80 ms)."""
    db = frame_levels(vocal[None], sample_rate, 5.0)[0]
    ends = phrase_ends(vocal[None], sample_rate, 5.0, floor_db=-20.0)[0].nonzero().flatten().tolist()
    rate = 60.0 / max(t60, 0.1)  # dB a second
    drops, holds = [], []
    for e in ends:
        # the stop: the last frame within 3 dB of the 100 ms before it, looking back from where the level fell
        before = db[max(0, e - 40) : max(1, e - 4)]
        if before.numel() < 8 or e + 60 >= db.numel():
            continue
        level = float(before.quantile(0.5))
        after = db[e : e + 80]
        fall = (after < level - 6).nonzero().flatten()
        if fall.numel() == 0:
            continue
        stop = e + int(fall[0])
        tail = db[stop + 12 : stop + 60]
        t = torch.arange(12, 12 + tail.numel(), dtype=torch.float) * 0.005
        back = float((tail + rate * t).median())  # the tail's line at the stop
        drops.append(level - back)
        line = back - rate * torch.arange(0, 16, dtype=torch.float) * 0.005
        hold = (db[stop : stop + 16] > line + 3).float()
        holds.append(float(hold.sum()) * 0.005)
    if not drops:
        return float("nan"), 0.02
    drop = max(0.1, float(torch.tensor(drops).median()))
    return 10 * math.log10(max(10 ** (drop / 10) - 1, 1e-3)), float(torch.tensor(holds).median()) if holds else 0.02


def reverb_ir(sample_rate: int, decays: list[float] | tuple[float, ...], pre_delay: float = 0.02,
              drr_db: float = 3.0, kind: str = "plate", seed: int = 0) -> torch.Tensor:  # fmt: skip
    """An impulse response: a direct tap, then after ``pre_delay`` a noise tail with its own exponential decay
    per band of ``ROOM_BANDS`` (a hall adds a few early reflections; a plate is dense from the start), scaled so
    the direct sound is ``drr_db`` over the tail's energy."""
    g = torch.Generator().manual_seed(seed)
    longest = max(0.1, max(decays))
    length = int(longest * sample_rate)
    size = _size(length)
    t = torch.arange(length) / sample_rate
    freqs = torch.fft.rfftfreq(size, 1 / sample_rate)
    tail = torch.zeros(length)
    edges = [lo for lo, _ in ROOM_BANDS] + [sample_rate / 2]
    for k, decay in enumerate(decays):
        lo, hi = (0.0 if k == 0 else edges[k]), edges[k + 1]
        noise = torch.randn(length, generator=g) * torch.exp(-6.908 * t / max(decay, 0.05))
        mask = ((freqs >= lo) & (freqs < hi)).float()
        tail = tail + torch.fft.irfft(torch.fft.rfft(noise, size) * mask, size)[:length]
    if kind == "hall":
        for i, delay in enumerate((0.011, 0.019, 0.027, 0.041, 0.053)):
            pos = int(delay * sample_rate)
            if pos < length:
                tail[pos] += 0.5 * (-1) ** i * float(tail.abs().max())
    pre = int(pre_delay * sample_rate)
    ir = torch.zeros(pre + length + 1)
    ir[pre + 1 :] = tail / tail.pow(2).sum().sqrt().clamp(min=1e-9) * 10 ** (-drr_db / 20)
    ir[0] = 1.0
    return ir


@on_cpu
def apply_reverb(vocal: torch.Tensor, sample_rate: int, params: dict, seed: int = 0) -> torch.Tensor:
    """A long reverb on a dry vocal at a measured direct-to-reverberant ratio (``drr_db``), per-band decays
    (``decays``, or one ``t60``) and ``pre_delay``: :func:`reverb_ir` convolved, the same length back."""
    decays = params.get("decays") or [params["t60"]] * len(ROOM_BANDS)
    drr = params.get("drr_db")
    ir = reverb_ir(sample_rate, decays, float(params.get("pre_delay", 0.02)), 3.0 if drr is None or math.isnan(drr)
                   else float(drr), params.get("kind", "plate"), seed)  # fmt: skip
    n = vocal.shape[-1]
    size = _size(n + ir.numel())
    return torch.fft.irfft(torch.fft.rfft(vocal.float(), size) * torch.fft.rfft(ir, size), size)[..., :n]


@on_cpu
def remove_reverb(vocal: torch.Tensor, sample_rate: int, params: dict, strength: float = 1.0,
                  floor_db: float = -18.0, n_fft: int = 1024, hop: int = 256) -> torch.Tensor:  # fmt: skip
    """
    Late reverb taken off a vocal ``(N,)`` with ``params`` from :func:`detect_reverb`. The late reverb's power is
    predicted frame by frame from the dry estimate (a per-band exponential decay: each frame's dry power feeds a
    tail that loses ``60 / t60`` dB a second, at the level ``drr_db`` sets, from 50 ms on), and each
    time-frequency cell keeps the Wiener share of what is not reverb, never under ``floor_db``. The direct sound
    and the first 50 ms stay as they are, so consonants keep their attack.
    """
    x = vocal.float()
    n = x.shape[-1]
    window = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=window, return_complex=True)
    power = spec.abs().pow(2)  # (bins, frames)
    freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
    decays = params.get("decays") or [params["t60"]] * len(ROOM_BANDS)
    centres = torch.tensor([math.sqrt(lo * min(hi, sample_rate / 2)) for lo, hi in ROOM_BANDS])
    logf = freqs.clamp(min=centres[0]).log()
    t60 = torch.tensor([max(0.1, float(d)) for d in decays])
    per_bin = torch.tensor([float(v) for v in _interp(logf, centres.log(), t60)])
    step = hop / sample_rate
    keep = torch.exp(-2 * 6.908 / 2 * step / per_bin)  # energy kept per frame: 10^(-6 step / t60)
    late = max(1, round(0.05 / step))
    drr = params.get("drr_db")
    drr = 3.0 if drr is None or math.isnan(drr) else float(drr)
    # the share of a frame's dry power that turns into reverb power in each later frame (energy balance: the
    # reverb holds 10^(-drr / 10) of the dry energy, spread over the decay)
    feed = 10 ** (-drr / 10) * (1 - keep) * keep.pow(late) * strength
    frames = power.shape[-1]
    reverb = torch.zeros_like(power[:, 0])
    dry_hist = torch.zeros(power.shape[0], late)
    gains = torch.empty_like(power)
    floor = 10 ** (floor_db / 20)
    for t in range(frames):
        reverb = reverb * keep + feed * dry_hist[:, t % late]
        gain = (1 - reverb / power[:, t].clamp(min=1e-12)).clamp(min=floor**2).sqrt()
        gains[:, t] = gain
        dry_hist[:, t % late] = power[:, t] * gain * gain
    gains = F.avg_pool1d(F.pad(gains[None], (1, 1), mode="replicate"), 3, 1)[0]
    gains = F.avg_pool1d(F.pad(gains.T[None], (1, 1), mode="replicate"), 3, 1)[0].T
    return torch.istft(spec * gains, n_fft, hop, window=window, length=n)


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``fp`` at ``x`` (held flat beyond the ends)."""
    x = x.clamp(float(xp[0]), float(xp[-1]))
    idx = torch.searchsorted(xp, x).clamp(1, xp.numel() - 1)
    lo, hi = xp[idx - 1], xp[idx]
    frac = (x - lo) / (hi - lo)
    return fp[idx - 1] + frac * (fp[idx] - fp[idx - 1])


# ------------------------------------------------------------------------------------------ training --
SPACE_DRAWS = 16


def space_batch(waves: torch.Tensor, sample_rate: int, draw: torch.Tensor, max_tail: float = 4.5) -> torch.Tensor:
    """
    The space of a produced vocal on the heard input of a lesson: ``waves (B, N)``, ``draw (B, 16)`` uniform in
    0..1 -> ``(B, N)``. Each clip gets one delay (40 %: none; 20 %: a slapback of 50-150 ms; 20 %: a tempo delay at
    70-180 bpm on a note value from a sixteenth to a half, half of them a ping-pong summed to mono with a second
    time; 20 %: throws on the clip's own phrase ends) with feedback 0.2-0.6 and repeats cut at 1.5-8 kHz and
    100-800 Hz, and one reverb (50 %: none; 25 % a plate of 1.5-3 s, bright; 25 % a hall of 2-4.5 s, darker, with
    early reflections) with a pre-delay of 0-60 ms at 0 to 12 dB direct-to-reverberant. All of it is one product
    in the frequency domain (throws: a gated copy through the delay), so a card does a batch at once.
    """
    with torch.no_grad():
        x = waves.float()
        b, n = x.shape
        device = x.device
        d = draw.to(device).float()
        tail = int(max_tail * sample_rate)
        size = _size(n + tail)
        freqs = torch.fft.rfftfreq(size, 1 / sample_rate).to(device).clamp(min=1.0)
        omega = 2 * math.pi * freqs / sample_rate
        # --- the delay
        which = d[:, 0]
        slap, tempo, thrown = (which >= 0.4) & (which < 0.6), (which >= 0.6) & (which < 0.8), which >= 0.8
        bpm = 70.0 + 110.0 * d[:, 1]
        values = torch.tensor([0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.5, 2.0], device=device)
        weights = torch.tensor([0.5, 0.5, 2.0, 1.0, 2.0, 2.0, 1.0, 0.5], device=device)
        cumulative = (weights / weights.sum()).cumsum(0)
        pick = torch.searchsorted(cumulative, d[:, 2].contiguous().clamp(max=0.9999))
        delay = 60.0 / bpm * values[pick]
        delay = torch.where(slap, 0.05 + 0.10 * d[:, 7], delay).clamp(max=max_tail / 2)
        feedback = torch.where(slap, 0.15 * d[:, 3], 0.2 + 0.4 * d[:, 3])
        level_db = torch.where(thrown, -10.0 + 10.0 * d[:, 4], -16.0 + 10.0 * d[:, 4])
        level = 10 ** (level_db / 20) * (slap | tempo | thrown).float()
        high_cut = 1500.0 * (8000.0 / 1500.0) ** d[:, 5:6]
        low_cut = 100.0 * 8.0 ** d[:, 6:7]
        shape = tone(freqs[None], high_cut, low_cut)  # (B, M)
        z1 = torch.polar(torch.ones_like(shape), -omega[None] * (delay * sample_rate)[:, None])
        ping = tempo & (d[:, 8] < 0.5)  # a ping-pong whose second side runs at another note value
        second = 60.0 / bpm * values[(pick + 1 + (d[:, 8] * 8).long()) % values.numel()]
        z2 = torch.polar(torch.ones_like(shape), -omega[None] * (second * sample_rate)[:, None])
        fb = feedback[:, None]
        single = shape * z1 / (1 - fb * shape * z1)
        pong = shape * z1 * (1 + fb * shape * z2) / (1 - fb * fb * shape * shape * z1 * z2)
        response = level[:, None] * torch.where(ping[:, None], 0.5 * pong, single)  # ping-pong: half in the middle
        # --- the reverb
        room = d[:, 9]
        plate, hall = (room >= 0.5) & (room < 0.75), room >= 0.75
        t60 = torch.where(plate, 1.5 + 1.5 * d[:, 10], 2.0 + 2.5 * d[:, 10])
        bright = torch.where(plate, 0.7 + 0.25 * d[:, 13], 0.4 + 0.25 * d[:, 13])  # the top's T60 over the low's
        t = torch.arange(tail, device=device) / sample_rate
        noise_low = torch.randn(b, tail, device=device) * torch.exp(-6.908 * t[None] / t60[:, None])
        noise_high = torch.randn(b, tail, device=device) * torch.exp(-6.908 * t[None] / (t60 * bright)[:, None])
        split = 1.0 / (1.0 + (freqs / 2500.0) ** 4)  # a crossover at 2.5 kHz, in power
        spec_tail = (torch.fft.rfft(noise_low, size) * split.sqrt()
                     + torch.fft.rfft(noise_high, size) * (1 - split).sqrt())  # fmt: skip
        spec_tail = spec_tail * tone(freqs, None, 200.0)[None]  # the usual low cut on a reverb return
        # Parseval over a one-sided spectrum: every bin but the first and the last stands for two (summed once,
        # as until 2.9.2, the tail came out 3 dB wetter than drawn and the driest plates were never taught)
        power = spec_tail.abs().pow(2)
        energy = ((2 * power.sum(-1) - power[:, 0] - power[:, -1]) / size).clamp(min=1e-12)
        drr_db = 12.0 * d[:, 12]
        pre = 0.06 * d[:, 11]
        late = torch.polar(torch.ones_like(shape), -omega[None] * (pre * sample_rate + 1)[:, None])
        early = torch.zeros_like(late)
        for at, gain in ((0.011, 0.5), (0.019, -0.4), (0.027, 0.35), (0.041, -0.3), (0.053, 0.25)):
            turn = -omega[None] * (pre + at)[:, None] * sample_rate
            early = early + gain * torch.polar(torch.ones_like(shape), turn)
        early = early * hall[:, None]  # five reflections, 0.3 of the tail's level each on average
        scale = 10 ** (-drr_db / 20) / (1.0 + 0.09 * 0.685 * hall.float()).sqrt()
        reverb = (spec_tail * late / energy.sqrt()[:, None] + 0.3 * early) * scale[:, None]
        reverb = reverb * (plate | hall)[:, None]
        # --- one product: (dry + constant delay + throws) through (direct + reverb)
        spectrum = torch.fft.rfft(x, size)
        constant = (slap | tempo)[:, None]
        wet = spectrum * (1 + response * constant)
        if bool(thrown.any()):
            send = throw_send(x, sample_rate, 0.2 + 0.4 * d[:, 14]) * thrown[:, None]
            wet = wet + torch.fft.rfft(x * send, size) * response * thrown[:, None]
        out = torch.fft.irfft(wet * (1 + reverb), size)[:, :n]
        peak = out.abs().amax(-1, keepdim=True)
        return torch.where(peak > 0.95, out / peak.clamp(min=1e-9) * 0.95, out)
