# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The ear: detectors for the ways a synthetic singing voice gives itself away.

Each function measures one thing a listener hears and returns a number with a pass/fail against a threshold,
so the generation loop (:mod:`failsafe`) can act on it instead of hoping:

* :func:`frame_rate_buzz` -- a codec's frame rate leaking into the amplitude envelope (a 25 Hz flutter);
* :func:`harmonic_coherence` -- harmonics-to-noise along the F0 track and how much it flickers on held notes
  (metallic, phasey voices flicker; real ones do not);
* :func:`hf_character` -- whether the band above 6 kHz is noise-like as in a real voice or tonal and peaky
  (metallic) compared with a reference;
* :func:`consonant_sharpness` -- how much of the reference's onset energy survives at its onsets (smearing);
* :func:`robotic_score` -- the F0 tells: no micro-variation, machine-perfect vibrato, instantaneous jumps;
* :func:`sync_lag` -- the lag between the control curve and what the audio does (stream desynchronization);
* :func:`artifact_report` -- all of them, plus the click / dropout / clipping report, with a list of failures.

Thresholds are starting points from the literature on jitter, vibrato and modulation perception; they are
meant to be re-tuned on listening tests and are exposed as arguments.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .effects import detect_glitches


def _stft(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x.reshape(-1, x.shape[-1]), n_fft, hop, window=window, return_complex=True).abs()[0]


def amplitude_envelope(wave: torch.Tensor, sample_rate: int, hop_ms: float = 1.0) -> torch.Tensor:
    hop = max(1, int(sample_rate * hop_ms / 1000))
    n = wave.shape[-1] // hop * hop
    return wave[..., :n].reshape(-1, hop).pow(2).mean(-1).sqrt()


#: how far each frame is slid against the one before it (in frames) for the measure of "no pattern": numbers in
#: no simple ratio to one, so that a pattern which sits at the same place in every frame is spread over all places
_SLIPS = (0.6180339887, 0.3819660113, 0.7548776662, 0.2360679775)


def _folded_depth(signal: torch.Tensor, period: float, keep: torch.Tensor, slip: float = 0.0, bins: int = 32) -> float:
    """How uneven ``signal`` is inside a period, on average over all periods: the spread of its mean at ``bins``
    places inside the period, over its mean. Samples where ``keep`` is 0 are left out. With ``slip``, period
    ``i`` is slid by ``i * slip`` of its length first, which leaves each period as it is and takes away what
    they have in common."""
    at = torch.arange(signal.numel(), device=signal.device, dtype=torch.float64) / period
    place = (((at + at.floor() * slip) % 1.0) * bins).long().clamp(max=bins - 1)
    empty = torch.zeros(bins, dtype=torch.float64, device=signal.device)
    total = empty.clone().index_add_(0, place, (signal * keep).double())
    count = empty.clone().index_add_(0, place, keep.double())
    pattern = total / count.clamp(min=1)
    return float(pattern.std() / pattern.mean().clamp(min=1e-12))


def frame_rate_buzz(
    wave: torch.Tensor,
    sample_rate: int,
    frame_rate: float = 25.0,
    limit_db: float = 8.0,
    f0_hz: torch.Tensor | None = None,
) -> dict:
    """How much the sound repeats a pattern inside every frame, in dB over what the same frames show when
    each is slid by a different amount.

    A model that works in frames can leave the same mark in each of them: a dip of the level at the frame's
    edge, a step where two frames meet. Laid on top of each other, the frames then show that mark; slid
    against each other first, they show only what any stretch of the sound shows. The measure is the larger
    of two: the level inside the frame (the sound squared) and its roughness (the jump from one sample to the
    next).

    Until 2.8 this was the peak of the envelope's spectrum at the frame rate. At 93.75 frames a second that
    is a baritone's pitch, and the envelope was sampled so coarsely that the pitch of any voice folded onto it:
    a faithful copy of 6 of 47 real takes (trills, a messa di voce, a straight tone) read as buzz, and 14
    takes of men could not be measured at all. A sung pitch at a whole multiple of the frame rate does put a
    pulse at the same place in every frame, so with ``f0_hz`` given the frames where it sits within a tenth
    of a whole multiple or a twentieth of a half one are left out; with less than a second left, nothing is
    measured. (In 2.8.0 the margin was 6 % of the multiple, which grows with the pitch: every frame above
    500 Hz was left out, and a buzzing output on a woman's take was never measured.) A sound that is not a
    number fails."""
    wave = wave.flatten().float()
    hop = sample_rate / frame_rate
    n = wave.numel()
    if not bool(torch.isfinite(wave).all()):
        return {"buzz_db": float("inf"), "ok": False, "measured": False}
    if n < 0.4 * sample_rate:
        return {"buzz_db": 0.0, "ok": True, "measured": False}
    keep = torch.ones(n, device=wave.device)
    if f0_hz is not None and f0_hz.numel():
        ratio = f0_hz.flatten().float() / frame_rate
        whole = (ratio - ratio.round()).abs() < 0.1                        # within a tenth of a whole multiple
        half = (2 * ratio - (2 * ratio).round()).abs() < 0.1               # or a twentieth of a half one
        locked = (ratio > 0) & (whole | half)
        index = (torch.arange(n, device=wave.device) / hop).long().clamp(max=locked.numel() - 1)
        keep = (~locked[index]).float()
        if float(keep.sum()) < sample_rate:
            return {"buzz_db": 0.0, "ok": True, "measured": False}
    worst = -120.0
    for signal in (wave.pow(2), F.pad((wave[1:] - wave[:-1]).abs(), (0, 1))):
        own = _folded_depth(signal, hop, keep)
        slid = sorted(_folded_depth(signal, hop, keep, slip) for slip in _SLIPS)
        floor = 0.5 * (slid[1] + slid[2])
        worst = max(worst, 20 * math.log10((own + 1e-9) / (floor + 1e-9)))
    return {"buzz_db": worst, "ok": worst < limit_db}


def harmonic_coherence(
    wave: torch.Tensor,
    f0_hz: torch.Tensor,
    sample_rate: int,
    frame_rate: float = 25.0,
    min_hnr_db: float = 8.0,
    max_flicker_db: float = 3.0,
) -> dict:
    """
    Harmonics-to-noise ratio per voiced frame along ``f0_hz`` (energy at the first 20 harmonics against the
    energy half-way between them), its mean, and its frame-to-frame flicker on held notes. Phasey or metallic
    output has a low or flickering HNR where the pitch is steady.

    A held note is one whose pitch stays within a quarter tone for as long as the analysis window reaches
    (85 ms). Until 2.8 only the two neighbouring frames were looked at, which at 93.75 frames a second is a
    fifth of the window: inside a fast run or a trill the pitch moves under the window, the harmonics smear,
    and that read as flicker.
    """
    n_fft = 2048
    hop = int(sample_rate / frame_rate)
    f0_hz = f0_hz.flatten()
    if wave.numel() <= n_fft // 2:  # shorter than half a window: nothing to measure
        return {"hnr_db": 0.0, "flicker_db": 0.0, "ok": True, "voiced_frames": 0}
    mag = _stft(wave, n_fft, hop)  # (bins, frames)
    frames = min(mag.shape[-1], f0_hz.shape[-1])
    mag, f0 = mag[:, :frames], f0_hz[:frames]
    voiced = f0 > 0
    if voiced.sum() < 4:
        return {"hnr_db": 0.0, "flicker_db": 0.0, "ok": True, "voiced_frames": int(voiced.sum())}
    bin_hz = sample_rate / n_fft
    k = torch.arange(1, 21, device=wave.device).float()
    harm_bins = (f0[:, None] * k / bin_hz).round().long()  # (frames, 20)
    between = ((f0[:, None] * (k + 0.5)) / bin_hz).round().long()
    valid = (harm_bins < mag.shape[0] - 1) & (between < mag.shape[0] - 1) & (f0[:, None] * k < 8000)
    harm_bins, between = harm_bins.clamp(max=mag.shape[0] - 1), between.clamp(max=mag.shape[0] - 1)
    idx = torch.arange(frames, device=wave.device)[:, None].expand_as(harm_bins)
    h = (mag[harm_bins, idx] ** 2 * valid).sum(-1)
    b = (mag[between, idx] ** 2 * valid).sum(-1)
    hnr = 10 * torch.log10((h + 1e-9) / (b + 1e-9))
    hnr_v = hnr[voiced]
    log_f0 = torch.log2(f0.clamp(min=1.0)) * 12
    reach = max(1, math.ceil(n_fft / (2 * hop)))
    held = torch.where(voiced, log_f0, torch.full_like(log_f0, float("nan")))
    around = F.pad(held[None], (reach, reach), mode="replicate")[0].unfold(-1, 2 * reach + 1, 1)
    off = (around - log_f0[:, None]).abs()
    steady = voiced & ~around.isnan().any(-1) & (off.nan_to_num(0.0).amax(-1) < 0.5)
    pair = steady[1:] & steady[:-1]                                     # two held frames side by side
    flicker = float((hnr[1:] - hnr[:-1]).abs()[pair].mean()) if pair.sum() >= 3 else 0.0
    mean = float(hnr_v.mean())
    # a very clean harmonic signal (HNR far above the floor) is not phasey whatever its flicker in dB
    return {
        "hnr_db": mean,
        "flicker_db": flicker,
        "ok": mean >= min_hnr_db and (flicker <= max_flicker_db or mean >= 25.0),
        "voiced_frames": int(voiced.sum()),
    }


def spectral_flatness(mag: torch.Tensor) -> torch.Tensor:
    power = mag.pow(2) + 1e-10
    return torch.exp(power.log().mean(0)) / power.mean(0)


def hf_character(
    pred: torch.Tensor, ref: torch.Tensor, sample_rate: int, cutoff: float = 6000.0, limit_db: float = 6.0
) -> dict:
    """Flatness of the band above ``cutoff`` in the output against the reference: tonal where it should be noisy
    reads as metallic; noisy where it should be tonal reads as hiss. Both are reported as a dB difference."""
    n_fft = 1024
    start = int(cutoff / (sample_rate / 2) * (n_fft // 2))
    fp = spectral_flatness(_stft(pred, n_fft, n_fft // 4)[start:]).mean()
    fr = spectral_flatness(_stft(ref, n_fft, n_fft // 4)[start:]).mean()
    diff = float(10 * torch.log10((fr + 1e-6) / (fp + 1e-6)))  # > 0: output more tonal (metallic) than the reference
    return {"flatness_pred": float(fp), "flatness_ref": float(fr), "metallic_db": diff, "ok": abs(diff) < limit_db}


def onsets(flux: torch.Tensor, min_gap: int = 10) -> torch.Tensor:
    """Indices of flux peaks above mean + 2 std, at least ``min_gap`` frames apart."""
    threshold = flux.mean() + 2 * flux.std()
    peaks = (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > threshold)
    idx = peaks.nonzero().flatten() + 1
    kept = []
    for i in idx.tolist():
        if not kept or i - kept[-1] >= min_gap:
            kept.append(i)
    return torch.tensor(kept, dtype=torch.long, device=flux.device)


def consonant_sharpness(pred: torch.Tensor, ref: torch.Tensor, sample_rate: int, min_ratio: float = 0.6) -> dict:
    """How much of the reference's onset energy the output keeps at the reference's onsets (5 ms flux)."""
    from ..audio.refiner import flux_curve

    fp, fr = flux_curve(pred[None], sample_rate)[0], flux_curve(ref[None], sample_rate)[0]
    frames = min(fp.numel(), fr.numel())
    fp, fr = fp[:frames], fr[:frames]
    where = onsets(fr)
    if where.numel() == 0:
        return {"ratio": 1.0, "onsets": 0, "ok": True}

    def around(curve, idx):
        lo, hi = (idx - 1).clamp(min=0), (idx + 2).clamp(max=curve.numel())
        return torch.stack([curve[a:b].max() for a, b in zip(lo.tolist(), hi.tolist(), strict=True)])

    ratio = float((around(fp, where) / (around(fr, where) + 1e-6)).clamp(max=3.0).mean())
    return {"ratio": ratio, "onsets": int(where.numel()), "ok": ratio >= min_ratio}


def _lowpass_curve(x: torch.Tensor, window: int) -> torch.Tensor:
    window = max(1, window | 1)
    return F.avg_pool1d(F.pad(x[None, None], (window // 2, window // 2), mode="replicate"), window, stride=1)[0, 0]


def held_segments(
    cents: torch.Tensor, voiced: torch.Tensor, frame_rate: float, min_seconds: float = 0.3, depart_cents: float = 70.0
):
    """
    Held notes: voiced runs on one pitch. A run starts at a voicing onset or where the 50 ms-smoothed pitch
    departs more than ``depart_cents`` from the note's reference (the median of its first 150 ms), which
    catches steps and glides alike. Returns ``(start, end)`` pairs at least ``min_seconds`` long.
    """
    n = cents.numel()
    sm = _lowpass_curve(cents, max(1, int(0.05 * frame_rate)))
    settle = max(2, int(0.15 * frame_rate))
    out, start, ref = [], None, None
    for i in range(n):
        if not voiced[i]:
            if start is not None and i - start >= int(min_seconds * frame_rate):
                out.append((start, i))
            start, ref = None, None
            continue
        if start is None:
            start, ref = i, None
            continue
        if ref is None:
            if i - start >= settle:
                ref = float(sm[start:i].median())
            continue
        if abs(float(sm[i]) - ref) > depart_cents:
            if i - start >= int(min_seconds * frame_rate):
                out.append((start, i))
            start, ref = i, None
    if start is not None and n - start >= int(min_seconds * frame_rate):
        out.append((start, n))
    return out


def robotic_score(f0_hz: torch.Tensor, frame_rate: float = 100.0) -> dict:
    """
    Three tells of a machine pitch curve, each in [0, 1] (1 = robotic), and their mean:

    * ``fluctuation``: the fine fluctuation left on held notes once the trend and the 4-8 Hz vibrato band are
      removed (spectral notch). Sung voices keep a wander and jitter of 5-20 cents (Saitou 2005); a flat
      residual under 2 cents is a function, not a larynx;
    * ``vibrato_regularity``: how much of the 3-10 Hz power sits in the three bins around the vibrato peak.
      A sine from a function puts almost all of it there; a human vibrato drifts in rate and extent;
    * ``jumps``: the share of note transitions taken as one step over 100 cents instead of a glide. Singers
      glide over 40-150 ms; only measured at >= 50 Hz, where a glide spans several frames.
    """
    f0 = f0_hz.float()
    voiced = f0 > 0
    if voiced.sum() < int(frame_rate):
        return {"fluctuation_cents": 0.0, "vibrato_regularity": 0.0, "jump_fraction": 0.0, "score": 0.0, "ok": True}
    cents = torch.where(voiced, 1200 * torch.log2(f0.clamp(min=1.0) / 440.0), torch.zeros_like(f0))
    segments = held_segments(cents, voiced, frame_rate)
    residual_power, vibrato_peak, vibrato_band = [], [], []
    trim = int(0.12 * frame_rate)
    for a, z in segments:
        a = a + trim if z - a - trim >= int(0.2 * frame_rate) else a
        x = cents[a:z]
        t = torch.arange(z - a, dtype=torch.float, device=x.device)
        t = t - t.mean()
        slope = (t * (x - x.mean())).sum() / (t.pow(2).sum() + 1e-9)
        x = x - x.mean() - slope * t
        window = torch.hann_window(z - a, device=x.device)
        spec = torch.fft.rfft(x * window)
        freqs = torch.fft.rfftfreq(z - a, d=1.0 / frame_rate, device=x.device)
        power = spec.abs().pow(2)
        band = (freqs >= 3) & (freqs <= 10)
        if band.any():
            peak_bin = int((power * band).argmax())
            around = power[max(0, peak_bin - 1) : peak_bin + 2].sum()
            vibrato_peak.append(float(around))
            vibrato_band.append(float(power[band].sum()))
            notch = spec.clone()
            notch[max(0, peak_bin - 2) : peak_bin + 3] = 0
        else:
            notch = spec.clone()
        notch[freqs < 1.0] = 0
        resid = torch.fft.irfft(notch, n=z - a)
        residual_power.append(float(resid.pow(2).mean() / (window.pow(2).mean() + 1e-9)))
    fluctuation = math.sqrt(sum(residual_power) / len(residual_power)) if residual_power else 0.0
    if vibrato_band and sum(vibrato_band) > 0:
        peakiness = min(1.0, sum(vibrato_peak) / sum(vibrato_band))
        vibrato_rms = math.sqrt(sum(vibrato_band) / max(1, len(vibrato_band)) / max(1, int(frame_rate)))
    else:
        peakiness, vibrato_rms = 0.5, 0.0
    # vibrato regularity: how constant the extent is along the held notes. A sung vibrato is absent at the
    # onset, ramps in, grows towards the end and breathes; a function's is the same in every 150 ms chunk.
    chunk = max(2, int(0.15 * frame_rate))
    extents = []
    for a, z in segments:
        x = cents[a:z]
        x = x - _lowpass_curve(x, max(1, int(0.3 * frame_rate)))
        for start in range(0, z - a - chunk + 1, chunk):
            extents.append(float(x[start : start + chunk].pow(2).mean().sqrt()))
    if len(extents) >= 3 and vibrato_rms >= 3.0:
        e = torch.tensor(extents)
        extent_cv = float(e.std() / (e.mean() + 1e-6))
        regularity = max(0.0, 1.0 - extent_cv)
    else:
        regularity = 0.5  # too little vibrato to judge
    # note transitions: steps versus glides
    jump_fraction, steps, glides = 0.0, 0, 0
    if frame_rate >= 50:
        delta = (cents[1:] - cents[:-1]) * (voiced[1:] & voiced[:-1]).float()
        big = delta.abs() > 100
        window = max(2, int(0.2 * frame_rate))
        ones = torch.ones(1, 1, window, device=delta.device, dtype=delta.dtype)
        cumulative = F.conv1d(F.pad(delta[None, None], (window - 1, 0)), ones)[0, 0].abs()
        i, n = 0, delta.numel()
        while i < n:
            if big[i]:
                steps += 1
                i += window
            elif cumulative[i] > 100 and not big[max(0, i - window) : i + 1].any():
                glides += 1
                i += window
            else:
                i += 1
        jump_fraction = steps / max(1, steps + glides)
    parts = {
        "fluctuation": float(max(0.0, min(1.0, (4.0 - fluctuation) / 4.0))),
        "vibrato": float(max(0.0, min(1.0, (regularity - 0.6) / 0.3))),
        "jumps": float(max(0.0, min(1.0, jump_fraction))) if frame_rate >= 50 else 0.0,
    }
    weights = {"fluctuation": 1.0, "vibrato": 1.0, "jumps": 1.0 if frame_rate >= 50 else 0.0}
    score = sum(parts[k] * weights[k] for k in parts) / max(1e-6, sum(weights.values()))
    return {
        "fluctuation_cents": fluctuation,
        "vibrato_regularity": regularity,
        "vibrato_peakiness": peakiness,
        "vibrato_rms_cents": vibrato_rms,
        "jump_fraction": jump_fraction,
        "transitions": steps + glides,
        "held_notes": len(segments),
        "parts": parts,
        "score": float(score),
        "ok": score < 0.5,
    }


def sync_lag(
    f0_hz: torch.Tensor,
    wave: torch.Tensor,
    sample_rate: int,
    frame_rate: float = 25.0,
    max_lag_ms: float = 200.0,
    limit_ms: float = 50.0,
) -> dict:
    """
    Lag, in ms, between the control events (voicing onsets and note changes over a semitone) and the audio's
    onsets (spectral flux), from their cross-correlation at 10 ms resolution. Positive: the audio moves after
    the control. Vibrato is deliberately not an event, so a wobble cannot masquerade as a lag.
    """
    hop = int(sample_rate / 100)
    f0 = f0_hz.float()
    n = wave.shape[-1] // hop
    f0_fine = F.interpolate(f0[None, None], size=n, mode="linear", align_corners=False)[0, 0]
    voiced = (f0_fine > 0).float()
    cents = torch.log2(f0_fine.clamp(min=1.0)) * 1200 * voiced
    onset = F.relu(voiced[1:] - voiced[:-1])
    change = ((cents[1:] - cents[:-1]).abs() > 100).float() * voiced[1:] * voiced[:-1]
    control = onset * 2 + change
    kernel = torch.ones(1, 1, 3, device=control.device, dtype=control.dtype) / 3
    control = F.conv1d(F.pad(control[None, None], (1, 1)), kernel)[0, 0]
    mag = torch.log(_stft(wave, 512, hop) + 1e-4)
    flux = F.relu(mag[:, 1:] - mag[:, :-1]).sum(0)
    flux = F.conv1d(F.pad(flux[None, None], (1, 1)), kernel)[0, 0]
    m = min(control.numel(), flux.numel())
    c, o = control[:m], flux[:m]
    if c.sum() < 1e-6 or o.abs().sum() < 1e-6:
        return {"lag_ms": 0.0, "correlation": 0.0, "events": 0, "ok": True}
    c, o = c - c.mean(), o - o.mean()
    max_lag = int(max_lag_ms / 10)
    best, best_lag = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = c[: m - lag], o[lag:]
        else:
            a, b = c[-lag:], o[: m + lag]
        r = float((a * b).sum() / (a.norm() * b.norm() + 1e-9))
        if r > best + 1e-6 or (abs(r - best) <= 1e-6 and abs(lag) < abs(best_lag)):
            best, best_lag = r, lag
    lag_ms = best_lag * 10.0
    events = int((onset > 0).sum() + (change > 0).sum())
    # one sustained note has nothing to align on; a verdict needs several events and a real correlation
    reliable = events >= 4 and best >= 0.3
    return {
        "lag_ms": lag_ms,
        "correlation": best,
        "events": events,
        "reliable": reliable,
        "ok": (not reliable) or abs(lag_ms) <= limit_ms,
    }


def air_report(
    pred: torch.Tensor, ref: torch.Tensor, sample_rate: int, cutoff: float = 11000.0, limit_db: float = 8.0
) -> dict:
    """Energy above ``cutoff`` relative to the 4 kHz-``cutoff`` band, output against reference: the air a codec
    or a 24 kHz pipeline removed, in dB. Only meaningful when the sample rate carries that band."""
    if sample_rate / 2 <= cutoff + 1000:
        return {"air_deficit_db": 0.0, "ok": True, "measured": False}
    n_fft = 2048
    freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate, device=pred.device)
    hi, mid = freqs >= cutoff, (freqs >= 4000) & (freqs < cutoff)

    def share(x):
        p = _stft(x, n_fft, n_fft // 4).pow(2).mean(-1)
        return float(10 * torch.log10((p[hi].mean() + 1e-12) / (p[mid].mean() + 1e-12)))

    deficit = share(ref) - share(pred)
    return {"air_deficit_db": deficit, "ok": abs(deficit) < limit_db, "measured": True}


def pre_echo_score(pred: torch.Tensor, ref: torch.Tensor, sample_rate: int, limit_db: float = 6.0) -> dict:
    """Energy in the 20 ms before the reference's onsets against the 20 ms after, output minus reference: a
    transform codec smears a transient backwards in time (pre-echo), which is the 'mp3' sound on sibilants."""
    from ..audio.refiner import flux_curve

    fr = flux_curve(ref[None], sample_rate)[0]
    where = onsets(fr)
    if where.numel() == 0:
        return {"pre_echo_db": 0.0, "onsets": 0, "ok": True}
    hop = int(sample_rate * 0.005)
    before, after = [], []
    for x in (pred, ref):
        b_sum, a_sum = 0.0, 0.0
        for i in where.tolist():
            centre = i * hop
            b_sum += float(x[max(0, centre - 4 * hop) : centre].pow(2).mean()) if centre > 4 * hop else 0.0
            a_sum += float(x[centre : centre + 4 * hop].pow(2).mean())
        before.append(b_sum)
        after.append(a_sum)
    ratio = [10 * math.log10((b + 1e-12) / (a + 1e-12)) for b, a in zip(before, after, strict=True)]
    excess = ratio[0] - ratio[1]
    return {"pre_echo_db": excess, "onsets": int(where.numel()), "ok": excess < limit_db}


#: the detectors that judge a sound on its own, with no recording to hold it against
ON_ITS_OWN = ("glitches", "buzz", "coherence", "sync", "robotic")


def own_report(
    wave: torch.Tensor,
    sample_rate: int,
    f0_hz: torch.Tensor | None = None,
    frame_rate: float = 25.0,
    f0_fine: torch.Tensor | None = None,
    fine_rate: float = 100.0,
) -> dict:
    """The detectors that need no reference (:data:`ON_ITS_OWN`), run on ``wave``."""
    report: dict = {
        "glitches": detect_glitches(wave, sample_rate),
        "buzz": frame_rate_buzz(wave, sample_rate, frame_rate, f0_hz=f0_hz),
    }
    if f0_hz is not None:
        report["coherence"] = harmonic_coherence(wave, f0_hz, sample_rate, frame_rate)
        report["sync"] = sync_lag(f0_hz, wave, sample_rate, frame_rate)
    if f0_fine is not None or f0_hz is not None:  # the pitch the sound has; the curve asked for is the same each try
        from ..audio.singing import estimate_f0

        rate = fine_rate if f0_fine is not None else frame_rate
        sung = estimate_f0(wave.flatten().float()[None], sample_rate, frame_rate=rate)[0]
        report["robotic"] = robotic_score(sung, rate)
    return report


def as_bad(name: str, mine: dict, theirs: dict | None) -> bool:
    """True when the output is no worse than the reference recording by detector ``name``'s own measure (with
    a little room). A lip trill is not coherent, a straight tone has no vibrato, a hard consonant can read as
    a click: a real take of the same performance shows it, and an output that shows the same is that
    performance, not a fault.

    Until 2.8 this held only when the reference itself failed the detector. A detector's limit is a line, and
    a real take can sit just on the good side of it: a faithful copy 0.5 dB on the other side was then
    refused (4 of 47 real takes, by the coherence detector alone)."""
    if not theirs:
        return False
    try:
        if name == "glitches":
            count = lambda r: r["clicks"].numel() + r["dropouts"].numel()  # noqa: E731
            return (count(mine) <= 2 * count(theirs)
                    and mine["clipped_fraction"] <= max(theirs["clipped_fraction"], 1e-4)
                    and abs(mine["dc_offset"]) <= max(abs(theirs["dc_offset"]), 0.02))  # fmt: skip
        if name == "buzz":
            return theirs.get("measured", True) and mine["buzz_db"] <= theirs["buzz_db"] + 3.0
        if name == "coherence":
            return mine["hnr_db"] >= theirs["hnr_db"] - 3.0 and mine["flicker_db"] <= theirs["flicker_db"] + 1.0
        if name == "sync":
            return abs(mine["lag_ms"]) <= abs(theirs["lag_ms"]) + 10.0
        if name == "robotic":
            return mine["score"] <= theirs["score"] + 0.05
    except KeyError:
        return False
    return False


def clicks_of_its_own(glitches: dict, pred: torch.Tensor, ref: torch.Tensor, sample_rate: int) -> dict:
    """``glitches`` (:func:`detect_glitches` of ``pred``) without the clicks the reference has too: a jump of the
    output with a jump at least four fifths as steep, for its level, in ``ref`` within 2 ms is the performance's
    own transient (an inhaled note, a hard consonant), not something the output added. The detector is not told
    about the reference, and a take can sit just under its line where a faithful copy sits just over it: one of
    71 real takes did so (2.8.1)."""
    clicks = glitches.get("clicks")
    n = min(pred.numel(), ref.numel()) - 1
    if clicks is None or not clicks.numel() or n < 1:
        return glitches
    mine, theirs = pred.flatten().float(), ref.flatten().float().to(pred.device)
    jump = lambda x: (x[1 : n + 1] - x[:n]).abs() / x[: n + 1].pow(2).mean().sqrt().clamp(min=1e-6)  # noqa: E731
    reach = max(1, int(0.002 * sample_rate))
    near = F.max_pool1d(jump(theirs)[None, None], 2 * reach + 1, 1, reach)[0, 0]
    steep = jump(mine)
    inside = clicks.clamp(max=n - 1)
    kept = clicks[(clicks >= n) | (near[inside] < 0.8 * steep[inside])]
    if kept.numel() == clicks.numel():
        return glitches
    ok = (kept.numel() == 0 and glitches["dropouts"].numel() == 0 and glitches["clipped_fraction"] < 1e-4
          and abs(glitches["dc_offset"]) < 0.02)  # fmt: skip
    return {**glitches, "clicks": kept, "ok": ok, "the_takes_own": int(clicks.numel() - kept.numel())}


def artifact_report(
    pred: torch.Tensor,
    sample_rate: int,
    ref: torch.Tensor | None = None,
    f0_hz: torch.Tensor | None = None,
    frame_rate: float = 25.0,
    f0_fine: torch.Tensor | None = None,
    fine_rate: float = 100.0,
    ref_report: dict | None = None,
) -> dict:
    """Every detector that applies, a ``failed`` list and an overall ``ok``.

    With a reference recording (``ref``: in a conversion, the vocal that is being converted), a detector of
    :data:`ON_ITS_OWN` by whose measure the output is no worse than the reference is not held against the
    output (:func:`as_bad`); the names of those are in ``excused``. Measured on real VocalSet takes: the takes
    themselves failed one of these detectors in about one of eight cases (lip trills, straight tones, hard
    onsets), and so did a faithful copy of them. Until 2.7 such a take could never pass, however well it was
    sung. ``ref_report`` is ``own_report`` of the reference, for a caller that listens many times to outputs
    of one reference."""
    report = own_report(pred, sample_rate, f0_hz, frame_rate, f0_fine, fine_rate)
    excused = []
    if ref is not None:
        report["hf"] = hf_character(pred, ref, sample_rate)
        report["consonants"] = consonant_sharpness(pred, ref, sample_rate)
        report["pre_echo"] = pre_echo_score(pred, ref, sample_rate)
        if sample_rate >= 44100:
            report["air"] = air_report(pred, ref, sample_rate)
        report["glitches"] = clicks_of_its_own(report["glitches"], pred, ref, sample_rate)
        theirs = ref_report
        if theirs is None:
            theirs = own_report(ref, sample_rate, f0_hz, frame_rate, f0_fine, fine_rate)
        for name in ON_ITS_OWN:
            mine = report.get(name)
            if isinstance(mine, dict) and not mine.get("ok", True) and as_bad(name, mine, theirs.get(name)):
                report[name] = {**mine, "ok": True, "excused": True}
                excused.append(name)
    report["excused"] = excused
    failed = [name for name, value in report.items() if isinstance(value, dict) and not value.get("ok", True)]
    report["failed"] = failed
    report["ok"] = not failed
    return report


def summarize_report(report: dict) -> str:
    lines = []
    for name, value in report.items():
        if name in ("failed", "ok") or not isinstance(value, dict):
            continue
        shown = {
            k: (round(v, 2) if isinstance(v, float) else v)
            for k, v in value.items()
            if k not in ("parts", "clicks", "dropouts")
        }
        if name == "glitches":
            shown = {
                "clicks": int(value["clicks"].numel()),
                "dropouts": int(value["dropouts"].numel()),
                "ok": value["ok"],
            }
        lines.append(f"  {name:10} {'ok  ' if value.get('ok', True) else 'FAIL'} {shown}")
    lines.append(f"  overall: {'ok' if report['ok'] else 'failed ' + ', '.join(report['failed'])}")
    return "\n".join(lines)


__all__ = [
    name for name in dir() if not name.startswith("_") and name not in ("math", "torch", "F", "detect_glitches")
]
